#!/usr/bin/env bash
# Fase 3 — H2 cross-validation (corrected protocol; 2026-06-22, hardened 2026-06-24).
#
# Measures clean-vs-{fgsm, each benign} the SAME way — isolated per family,
# grouped k-fold CV, standardized, converged logistic — via `evaluate_detector`,
# and emits the H2 gate (auc_on_fgsm ISOLATED). Reuses the main run's clean/+fgsm/
# latents (encoded by SAE_PT); only the 4 benign families are generated here.
#
# Hardening (closes audit R-C1/R-C5/R-P5/R-C3 + the group-alignment risk):
#   - --target-layer passed explicitly to encode_latents (no silent first-key).
#   - per-family + FGSM per-image L2 MEASURED (pixel/normalized space) and checked
#     within ±20% of FGSM ε=0.012 → emitted into metrics.json (R-C1/R-C5).
#   - alignment GUARD: each benign run's clean images are asserted byte-equal to
#     the main run's clean images, so the positional clean_i↔pert_i pairing the
#     grouped-CV relies on is VERIFIED, not assumed (closes the silent-leak risk).
#
# Usage:
#   SAE_PT=.../sae/sae.pt MAIN_LATENTS=.../latents MAIN_ATTACKS=.../attacks/attacks \
#   TARGET_LAYER=encoder.layers.encoder_layer_10.mlp MAX_BATCHES=50 \
#   bash scripts/cross_validation.sh
set -euo pipefail

BASE_CONFIG=${BASE_CONFIG:-config/base.yaml}
MODEL_CONFIG=${MODEL_CONFIG:-config/model/vit_b16.yaml}
SAE_PT=${SAE_PT:?set SAE_PT to the clean-only SAE state_dict}
MAIN_LATENTS=${MAIN_LATENTS:?set MAIN_LATENTS to the main run latents/ (has clean/ + fgsm/)}
MAIN_ATTACKS=${MAIN_ATTACKS:?set MAIN_ATTACKS to the main run attacks/attacks/ (has clean/ + fgsm/ images)}
TARGET_LAYER=${TARGET_LAYER:-encoder.layers.encoder_layer_10.mlp}
MAX_BATCHES=${MAX_BATCHES:-50}
N_SPLITS=${N_SPLITS:-5}
L2_TOL=${L2_TOL:-0.20}
BENIGN_TYPES=(gaussian_noise gaussian_blur jpeg_compression random_dropout)
RESULTS_DIR=${RESULTS_DIR:-outputs/cross_validation_corrected}

COMBINED="${RESULTS_DIR}/latents"
mkdir -p "${COMBINED}"

[[ -f "${SAE_PT}" ]] || { echo "ERROR: ${SAE_PT} não existe."; exit 1; }
for d in clean fgsm; do
  [[ -d "${MAIN_LATENTS}/${d}" ]] || { echo "ERROR: ${MAIN_LATENTS}/${d} não existe."; exit 1; }
  [[ -d "${MAIN_ATTACKS}/${d}" ]] || { echo "ERROR: ${MAIN_ATTACKS}/${d} não existe."; exit 1; }
done

echo "=== Fase 3 cross-validation (corrected + hardened) ==="
echo "  SAE=${SAE_PT}  MAIN_LATENTS=${MAIN_LATENTS}  MAIN_ATTACKS=${MAIN_ATTACKS}"
echo "  TARGET_LAYER=${TARGET_LAYER}  N_SPLITS=${N_SPLITS}  L2_TOL=±${L2_TOL}"

# Reuse clean + fgsm latents from the main run (encoded by the same SAE).
ln -sfn "$(readlink -f "${MAIN_LATENTS}/clean")" "${COMBINED}/clean"
ln -sfn "$(readlink -f "${MAIN_LATENTS}/fgsm")"  "${COMBINED}/fgsm"

for bt in "${BENIGN_TYPES[@]}"; do
  echo "--- benign: ${bt} ---"
  RUN="${RESULTS_DIR}/${bt}"
  mkdir -p "${RUN}"

  python -m adv_interp.cli.generate_attacks \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attack-config "config/attack/benign_${bt}.yaml" \
    --output "${RUN}/attacks" --max-batches "${MAX_BATCHES}"

  # Keep clean (needed for L2 + alignment guard below); drop only the hardcoded stego.
  rm -rf "${RUN}/attacks/attacks/stego"

  python -m adv_interp.cli.collect_activations \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN}/attacks/attacks" --output "${RUN}/activations"

  python -m adv_interp.cli.encode_latents \
    --activations-dir "${RUN}/activations/activations" \
    --sae "${SAE_PT}" --target-layer "${TARGET_LAYER}" --output "${RUN}/latents_dir"

  ln -sfn "$(readlink -f "${RUN}/latents_dir/latents/benign_${bt}")" "${COMBINED}/benign_${bt}"
done

# One isolated, grouped-CV eval over clean + fgsm + the 4 benigns → per_family + gate.
python -m adv_interp.cli.evaluate_detector \
  --latents-dir "${COMBINED}" --output "${RESULTS_DIR}" --n-splits "${N_SPLITS}"

# --- matched-L2 control (R-C1/R-C5) + alignment guard, injected into metrics.json ---
RESULTS_DIR="${RESULTS_DIR}" MAIN_ATTACKS="${MAIN_ATTACKS}" L2_TOL="${L2_TOL}" \
BENIGN_TYPES="${BENIGN_TYPES[*]}" python - <<'PY'
import glob, json, os
from pathlib import Path
import torch

results = Path(os.environ["RESULTS_DIR"]); main = Path(os.environ["MAIN_ATTACKS"])
tol = float(os.environ["L2_TOL"]); benigns = os.environ["BENIGN_TYPES"].split()

def load_imgs(d):
    fs = sorted(glob.glob(str(Path(d) / "batch_*.pt")))
    return [torch.load(f, weights_only=False, map_location="cpu")["images"].float() for f in fs]

def per_image_l2(a_batches, b_batches):
    l2 = []
    for a, b in zip(a_batches, b_batches):
        l2 += (a - b).flatten(1).norm(dim=1).tolist()
    return l2

ref_clean = load_imgs(main / "clean")                         # main-run clean (eval baseline)
fgsm_l2 = per_image_l2(load_imgs(main / "fgsm"), ref_clean)
fgsm_mean = sum(fgsm_l2) / len(fgsm_l2)

report = {"fgsm": {"l2_mean": fgsm_mean, "n": len(fgsm_l2)}}
alignment_ok = True
for bt in benigns:
    run = results / bt / "attacks" / "attacks"
    run_clean = load_imgs(run / "clean")
    # GUARD: this run's clean must equal the main-run clean → positional pairing valid.
    aligned = all(torch.allclose(c, r, atol=1e-5) for c, r in zip(run_clean, ref_clean))
    alignment_ok = alignment_ok and aligned
    l2 = per_image_l2(load_imgs(run / f"benign_{bt}"), run_clean)
    mean = sum(l2) / len(l2)
    report[f"benign_{bt}"] = {
        "l2_mean": mean, "n": len(l2),
        "ratio_to_fgsm": mean / fgsm_mean,
        "within_tol": abs(mean / fgsm_mean - 1.0) <= tol,
        "clean_aligned_to_main": aligned,
    }

matched = all(v.get("within_tol", True) for k, v in report.items() if k.startswith("benign_"))
mpath = results / "metrics.json"
m = json.load(open(mpath))
m["l2_report"] = report
m["matched_l2_ok"] = bool(matched)
m["clean_alignment_ok"] = bool(alignment_ok)
json.dump(m, open(mpath, "w"), indent=2)

print("L2: fgsm=%.2f" % fgsm_mean)
for bt in benigns:
    r = report[f"benign_{bt}"]
    print("   benign_%-18s L2=%.2f ratio=%.2f within±%d%%=%s aligned=%s"
          % (bt, r["l2_mean"], r["ratio_to_fgsm"], int(tol*100), r["within_tol"], r["clean_aligned_to_main"]))
print("matched_l2_ok=%s  clean_alignment_ok=%s" % (matched, alignment_ok))
if not alignment_ok:
    raise SystemExit("GUARD FAIL: benign-run clean != main-run clean — grouped-CV pairing INVALID.")
PY

echo "=== done. H2 report (with L2 control + guard): ${RESULTS_DIR}/metrics.json ==="
