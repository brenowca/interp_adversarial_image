#!/usr/bin/env bash
# Fase 3 — H2 cross-validation (corrected protocol; 2026-06-22, hardened 2026-06-24,
# H2-v2 extended 2026-06-29).
#
# Measures clean-vs-{fgsm, each benign, stego} the SAME way — isolated per family,
# grouped k-fold CV, standardized, converged logistic — via `evaluate_detector`,
# and emits the H2 gate (auc_on_fgsm ISOLATED). Reuses the main run's clean/+fgsm/
# (and, if present, stego/) latents encoded by SAE_PT; only the benign families are
# generated here.
#
# H2-v2 (non-saturated ε regime, e.g. ε=0.004) additions:
#   - MATCHED benigns (calibrated to the main run's FGSM L2) → families `benign_*`,
#     these ARE the H2 gate's foil (gap = AUC(fgsm) − max benign_*).
#   - CONTROL benigns (calibrated to FGSM ε=0.012 L2≈20.5) → families `ctrl_*`,
#     reported alongside but EXCLUDED from the gate (token != "benign"). Shows how
#     the gap moves with benign norm. Set CONTROL_BENIGN=0 to skip.
#   - STEGO reused from the main run's latents → family `stego`, reported, NOT in
#     the gate (not matched-L2 to anything; L2≈2.2).
#   - ASR/accuracy emitted for fgsm AND stego (compute_asr on MAIN_ATTACKS), folded
#     into metrics.json["asr"] so detector AUC can be read against attack success.
#
# Hardening (audit R-C1/R-C5/R-P5/R-C3 + group-alignment):
#   - --target-layer passed explicitly to encode_latents (no silent first-key).
#   - per-family + FGSM per-image L2 MEASURED and checked within ±L2_TOL of the
#     main run's FGSM L2 → emitted into metrics.json (R-C1/R-C5).
#   - alignment GUARD: each generated run's clean images are asserted byte-equal to
#     the main run's clean images, so the positional clean_i↔pert_i pairing the
#     grouped-CV relies on is VERIFIED, not assumed.
#
# Usage (H2-v2 @ ε=0.004):
#   SAE_PT=.../0004/sae/sae/sae.pt MAIN_LATENTS=.../0004/sae/latents \
#   MAIN_ATTACKS=.../0004/attacks/attacks TARGET_LAYER=encoder.layers.encoder_layer_10.mlp \
#   MAX_BATCHES=50 MATCHED_SUFFIX=l2_0004 RESULTS_DIR=.../h2_crossval \
#   bash scripts/cross_validation.sh
set -euo pipefail

BASE_CONFIG=${BASE_CONFIG:-config/base.yaml}
MODEL_CONFIG=${MODEL_CONFIG:-config/model/vit_b16.yaml}
SAE_PT=${SAE_PT:?set SAE_PT to the clean-only SAE state_dict}
MAIN_LATENTS=${MAIN_LATENTS:?set MAIN_LATENTS to the main run latents/ (has clean/ + fgsm/ [+ stego/])}
MAIN_ATTACKS=${MAIN_ATTACKS:?set MAIN_ATTACKS to the main run attacks/attacks/ (has clean/ + fgsm/ [+ stego/])}
TARGET_LAYER=${TARGET_LAYER:-encoder.layers.encoder_layer_10.mlp}
MAX_BATCHES=${MAX_BATCHES:-50}
N_SPLITS=${N_SPLITS:-5}
L2_TOL=${L2_TOL:-0.20}
# Positive attack family (fgsm | pgd): the gate foil is measured against it, and its
# clean/<family> latents+images are reused from the main run.
ATTACK_FAMILY=${ATTACK_FAMILY:-fgsm}
# Matched benigns: config/attack/benign_<type>_${MATCHED_SUFFIX}.yaml (calibrated to
# the main run's ATTACK_FAMILY L2). Control benigns: config/attack/benign_<type>.yaml (L2≈20.5).
MATCHED_SUFFIX=${MATCHED_SUFFIX:-l2_0004}
CONTROL_BENIGN=${CONTROL_BENIGN:-1}
# Benign foil families. Overridable: e.g. drop jpeg when the target L2 is below JPEG's
# compression floor (PGD ε=0.002 L2≈3.06 → jpeg can't be matched, floor ~5.9).
BENIGN_TYPES=(${BENIGN_TYPES:-gaussian_noise gaussian_blur jpeg_compression random_dropout})
RESULTS_DIR=${RESULTS_DIR:-outputs/cross_validation_corrected}

COMBINED="${RESULTS_DIR}/latents"
mkdir -p "${COMBINED}"

[[ -f "${SAE_PT}" ]] || { echo "ERROR: ${SAE_PT} não existe."; exit 1; }
for d in clean "${ATTACK_FAMILY}"; do
  [[ -d "${MAIN_LATENTS}/${d}" ]] || { echo "ERROR: ${MAIN_LATENTS}/${d} não existe."; exit 1; }
  [[ -d "${MAIN_ATTACKS}/${d}" ]] || { echo "ERROR: ${MAIN_ATTACKS}/${d} não existe."; exit 1; }
done

echo "=== Fase 3 cross-validation (corrected + hardened + H2-v2) ==="
echo "  SAE=${SAE_PT}"
echo "  MAIN_LATENTS=${MAIN_LATENTS}  MAIN_ATTACKS=${MAIN_ATTACKS}"
echo "  TARGET_LAYER=${TARGET_LAYER}  N_SPLITS=${N_SPLITS}  L2_TOL=±${L2_TOL}"
echo "  ATTACK_FAMILY=${ATTACK_FAMILY}  MATCHED_SUFFIX=${MATCHED_SUFFIX}  CONTROL_BENIGN=${CONTROL_BENIGN}"

# Reuse clean + <attack> (+ stego if present) latents from the main run (same SAE).
ln -sfn "$(readlink -f "${MAIN_LATENTS}/clean")" "${COMBINED}/clean"
ln -sfn "$(readlink -f "${MAIN_LATENTS}/${ATTACK_FAMILY}")"  "${COMBINED}/${ATTACK_FAMILY}"
HAVE_STEGO=0
if [[ -d "${MAIN_LATENTS}/stego" ]]; then
  ln -sfn "$(readlink -f "${MAIN_LATENTS}/stego")" "${COMBINED}/stego"
  HAVE_STEGO=1
  echo "  + reusing stego latents (reported, outside H2 gate)"
fi

# generate one benign family: $1=type $2=attack-config $3=combined-family-label $4=run-subdir
gen_benign() {
  local bt="$1" acfg="$2" label="$3" sub="$4"
  local RUN="${RESULTS_DIR}/${sub}/${bt}"
  echo "--- benign(${sub}): ${bt}  cfg=${acfg}  -> family ${label} ---"
  [[ -f "${acfg}" ]] || { echo "ERROR: attack config ${acfg} não existe."; exit 1; }
  mkdir -p "${RUN}"
  python -m adv_interp.cli.generate_attacks \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attack-config "${acfg}" \
    --output "${RUN}/attacks" --max-batches "${MAX_BATCHES}"
  # Keep clean (L2 + alignment guard); drop the redundant per-run stego.
  rm -rf "${RUN}/attacks/attacks/stego"
  python -m adv_interp.cli.collect_activations \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN}/attacks/attacks" --output "${RUN}/activations"
  python -m adv_interp.cli.encode_latents \
    --activations-dir "${RUN}/activations/activations" \
    --sae "${SAE_PT}" --target-layer "${TARGET_LAYER}" --output "${RUN}/latents_dir"
  ln -sfn "$(readlink -f "${RUN}/latents_dir/latents/benign_${bt}")" "${COMBINED}/${label}"
}

for bt in "${BENIGN_TYPES[@]}"; do
  gen_benign "${bt}" "config/attack/benign_${bt}_${MATCHED_SUFFIX}.yaml" "benign_${bt}" "matched"
done
if [[ "${CONTROL_BENIGN}" == "1" ]]; then
  for bt in "${BENIGN_TYPES[@]}"; do
    gen_benign "${bt}" "config/attack/benign_${bt}.yaml" "ctrl_${bt}" "control"
  done
fi

# One isolated, grouped-CV eval over clean + fgsm + benign_* (+ ctrl_* + stego).
# Gate uses only fgsm vs benign_* (ctrl_*/stego carry non-"benign" tokens).
python -m adv_interp.cli.evaluate_detector \
  --latents-dir "${COMBINED}" --output "${RESULTS_DIR}" --n-splits "${N_SPLITS}"

# --- ASR/accuracy for the attack family and stego (context for the detector AUCs) ---
echo "--- ASR/accuracy: ${ATTACK_FAMILY}, stego ---"
python -m adv_interp.cli.compute_asr \
  --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
  --attacks-dir "${MAIN_ATTACKS}" --attack-name "${ATTACK_FAMILY}" --clean-name clean \
  --output "${RESULTS_DIR}/asr_${ATTACK_FAMILY}.json" > /dev/null
if [[ "${HAVE_STEGO}" == "1" ]] || [[ -d "${MAIN_ATTACKS}/stego" ]]; then
  python -m adv_interp.cli.compute_asr \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${MAIN_ATTACKS}" --attack-name stego --clean-name clean \
    --output "${RESULTS_DIR}/asr_stego.json" > /dev/null
fi

# --- matched-L2 control (R-C1/R-C5) + alignment guard + ASR, into metrics.json ---
RESULTS_DIR="${RESULTS_DIR}" MAIN_ATTACKS="${MAIN_ATTACKS}" L2_TOL="${L2_TOL}" \
BENIGN_TYPES="${BENIGN_TYPES[*]}" CONTROL_BENIGN="${CONTROL_BENIGN}" \
ATTACK_FAMILY="${ATTACK_FAMILY}" python - <<'PY'
import glob, json, os
from pathlib import Path
import torch

results = Path(os.environ["RESULTS_DIR"]); main = Path(os.environ["MAIN_ATTACKS"])
tol = float(os.environ["L2_TOL"]); benigns = os.environ["BENIGN_TYPES"].split()
control = os.environ["CONTROL_BENIGN"] == "1"
af = os.environ["ATTACK_FAMILY"]           # positive family: fgsm | pgd

def load_imgs(d):
    fs = sorted(glob.glob(str(Path(d) / "batch_*.pt")))
    return [torch.load(f, weights_only=False, map_location="cpu")["images"].float() for f in fs]

def per_image_l2(a_batches, b_batches):
    l2 = []
    for a, b in zip(a_batches, b_batches):
        l2 += (a - b).flatten(1).norm(dim=1).tolist()
    return l2

ref_clean = load_imgs(main / "clean")                         # main-run clean (eval baseline)
atk_l2 = per_image_l2(load_imgs(main / af), ref_clean)        # positive family (fgsm|pgd)
atk_mean = sum(atk_l2) / len(atk_l2)
report = {af: {"l2_mean": atk_mean, "n": len(atk_l2)}}
if (main / "stego").is_dir():
    st = per_image_l2(load_imgs(main / "stego"), ref_clean)
    report["stego"] = {"l2_mean": sum(st) / len(st), "n": len(st),
                       "ratio_to_attack": (sum(st) / len(st)) / atk_mean, "in_gate": False}

alignment_ok = True
# (combined family label, run subdir, in H2 gate)
specs = [(f"benign_{bt}", "matched", True) for bt in benigns]
if control:
    specs += [(f"ctrl_{bt}", "control", False) for bt in benigns]
for label, sub, in_gate in specs:
    bt = label.split("_", 1)[1]
    run = results / sub / bt / "attacks" / "attacks"
    run_clean = load_imgs(run / "clean")
    aligned = all(torch.allclose(c, r, atol=1e-5) for c, r in zip(run_clean, ref_clean))
    alignment_ok = alignment_ok and aligned
    l2 = per_image_l2(load_imgs(run / f"benign_{bt}"), run_clean)
    mean = sum(l2) / len(l2)
    report[label] = {
        "l2_mean": mean, "n": len(l2), "ratio_to_attack": mean / atk_mean,
        "within_tol": abs(mean / atk_mean - 1.0) <= tol,
        "clean_aligned_to_main": aligned, "in_gate": in_gate,
    }

matched = all(v["within_tol"] for k, v in report.items() if k.startswith("benign_"))
mpath = results / "metrics.json"
m = json.load(open(mpath))
m["l2_report"] = report
m["matched_l2_ok"] = bool(matched)          # gate-eligible (benign_*) families only
m["clean_alignment_ok"] = bool(alignment_ok)
asr = {}
for k in (af, "stego"):
    p = results / f"asr_{k}.json"
    if p.exists():
        a = json.load(open(p))
        asr[k] = {kk: a[kk] for kk in ("clean_accuracy", "attack_accuracy", "attack_success_rate")}
m["asr"] = asr
json.dump(m, open(mpath, "w"), indent=2)

print("L2: %s=%.2f" % (af, atk_mean))
for label, sub, in_gate in specs:
    r = report[label]
    print("   %-22s L2=%.2f ratio=%.2f within±%d%%=%s gate=%s aligned=%s"
          % (label, r["l2_mean"], r["ratio_to_attack"], int(tol*100),
             r["within_tol"], r["in_gate"], r["clean_aligned_to_main"]))
if "stego" in report:
    print("   %-22s L2=%.2f ratio=%.2f (reported, outside gate)"
          % ("stego", report["stego"]["l2_mean"], report["stego"]["ratio_to_attack"]))
print("matched_l2_ok(benign_*)=%s  clean_alignment_ok=%s" % (matched, alignment_ok))
for k, v in asr.items():
    print("   ASR[%s]: clean_acc=%.3f attack_acc=%.3f ASR=%.3f"
          % (k, v["clean_accuracy"], v["attack_accuracy"], v["attack_success_rate"]))
if not alignment_ok:
    raise SystemExit("GUARD FAIL: a generated-run clean != main-run clean — grouped-CV pairing INVALID.")
PY

echo "=== done. H2-v2 report (gate + L2 control + ASR): ${RESULTS_DIR}/metrics.json ==="
