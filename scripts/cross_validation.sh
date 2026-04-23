#!/usr/bin/env bash
# Fase 3 — H2 cross-validation (PLAN.md §3).
# Evaluates the FGSM-trained detector against L2-matched benign perturbations.
# Reuses Fase 1 v2 artifacts: SAE (trained on clean-only) and detector (trained
# on FGSM ε=0.012 latents).
#
# Usage:
#   MAX_BATCHES=50 bash scripts/cross_validation.sh
#
# Expected runtime: ~30 min on GTX 1060 (4 benign types × ~7 min each).
set -euo pipefail

BASE_CONFIG="config/base.yaml"
MODEL_CONFIG="config/model/vit_b16.yaml"
SAE_PT="outputs/runs/sae_fase1_v2/sae/sae.pt"
DETECTOR_PT="outputs/runs/detector_fase1_v2/detector.pt"
MAX_BATCHES=${MAX_BATCHES:-50}

BENIGN_TYPES=(gaussian_noise gaussian_blur jpeg_compression random_dropout)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR=${RESULTS_DIR:-"outputs/cross_validation_${TIMESTAMP}"}
mkdir -p "${RESULTS_DIR}"

SUMMARY_JSON="${RESULTS_DIR}/cross_eval_report.json"
L2_JSON="${RESULTS_DIR}/perturbation_l2_report.json"

# Sanity: artifacts must exist.
for pt in "${SAE_PT}" "${DETECTOR_PT}"; do
  [[ -f "${pt}" ]] || { echo "ERROR: ${pt} não existe. Rode Fase 1 v2 primeiro."; exit 1; }
done

echo "=========================================="
echo "  Fase 3 cross-validation"
echo "=========================================="
echo "  BENIGN_TYPES = ${BENIGN_TYPES[*]}"
echo "  MAX_BATCHES  = ${MAX_BATCHES}"
echo "  RESULTS_DIR  = ${RESULTS_DIR}"
echo "  SAE          = ${SAE_PT}"
echo "  DETECTOR     = ${DETECTOR_PT}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

for bt in "${BENIGN_TYPES[@]}"; do
  echo ""
  echo "=========================================="
  echo "  benign: ${bt}"
  echo "=========================================="
  RUN="${RESULTS_DIR}/${bt}"
  mkdir -p "${RUN}"

  python -m adv_interp.cli.generate_attacks \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attack-config "config/attack/benign_${bt}.yaml" \
    --output "${RUN}/attacks" \
    --max-batches "${MAX_BATCHES}"

  # generate_attacks always emits a "stego" variant (hardcoded), but for H2 we
  # want ONLY (clean, benign_${bt}) in the evaluation so AUC is not contaminated
  # by (clean vs benign+stego combined). Drop stego before downstream stages.
  rm -rf "${RUN}/attacks/attacks/stego"

  python -m adv_interp.cli.collect_activations \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN}/attacks/attacks" \
    --output "${RUN}/activations"

  python -m adv_interp.cli.encode_latents \
    --activations-dir "${RUN}/activations/activations" \
    --sae "${SAE_PT}" \
    --output "${RUN}/latents_dir"

  python -m adv_interp.cli.evaluate_detector \
    --config "${BASE_CONFIG}" \
    --latents "${RUN}/latents_dir/latents" \
    --detector "${DETECTOR_PT}" \
    --detector-type logistic \
    --output "${RUN}/eval" \
    --clean-substrings clean

  # L2 of this benign perturbation vs clean, measured on the saved attacks.
  python - <<PY
import torch, glob, json, statistics
from pathlib import Path

clean_files = sorted(glob.glob("${RUN}/attacks/attacks/clean/batch_*.pt"))
bf = sorted(glob.glob("${RUN}/attacks/attacks/benign_${bt}/batch_*.pt"))
l2s = []
for cf, ff in zip(clean_files, bf):
    cb = torch.load(cf, weights_only=False, map_location="cpu")
    fb = torch.load(ff, weights_only=False, map_location="cpu")
    d = (fb["images"] - cb["images"]).view(fb["images"].shape[0], -1)
    l2s.extend(d.norm(dim=1).tolist())
rec = {
    "name": "benign_${bt}",
    "n_images": len(l2s),
    "l2_mean": statistics.mean(l2s),
    "l2_std": statistics.pstdev(l2s),
}
print(rec)
with (Path("${RUN}") / "l2_report.json").open("w") as f:
    json.dump(rec, f, indent=2)
PY
  echo "  ✓ ${bt} done"
done

# Aggregate into cross_eval_report.json, including fgsm baseline from Fase 1 v2 eval.
echo ""
echo "=========================================="
echo "  Aggregating cross-eval report"
echo "=========================================="
python - <<PY
import json, glob, statistics
from pathlib import Path

results_dir = Path("${RESULTS_DIR}")
benign_types = ["${BENIGN_TYPES[0]}", "${BENIGN_TYPES[1]}", "${BENIGN_TYPES[2]}", "${BENIGN_TYPES[3]}"]

report = {}
# FGSM baseline = detector evaluated on its own training/eval distribution (Fase 1 v2).
fgsm_metrics = json.load(open("outputs/runs/eval_fase1_v2/metrics.json"))
report["auc_on_fgsm"] = fgsm_metrics["roc_auc"]
report["pr_auc_on_fgsm"] = fgsm_metrics["pr_auc"]

# FGSM L2 target (re-measure on Fase 1 v2 attacks).
import torch
clean_files = sorted(glob.glob("outputs/runs/attacks_fase1_v2/attacks/clean/batch_*.pt"))
fgsm_files  = sorted(glob.glob("outputs/runs/attacks_fase1_v2/attacks/fgsm/batch_*.pt"))
fgsm_l2s = []
for cf, ff in zip(clean_files, fgsm_files):
    cb = torch.load(cf, weights_only=False, map_location="cpu")
    fb = torch.load(ff, weights_only=False, map_location="cpu")
    d = (fb["images"] - cb["images"]).view(fb["images"].shape[0], -1)
    fgsm_l2s.extend(d.norm(dim=1).tolist())
report["fgsm_l2_per_image"] = statistics.mean(fgsm_l2s)

benign_section = {}
l2_section = {"fgsm": report["fgsm_l2_per_image"]}
for bt in benign_types:
    eval_json = results_dir / bt / "eval" / "metrics.json"
    l2_json = results_dir / bt / "l2_report.json"
    if not eval_json.exists():
        print(f"Warning: missing {eval_json}")
        continue
    em = json.load(eval_json.open())
    l2m = json.load(l2_json.open())
    benign_section[f"auc_on_benign_{bt}"] = em["roc_auc"]
    benign_section[f"pr_auc_on_benign_{bt}"] = em["pr_auc"]
    l2_section[f"benign_{bt}"] = l2m["l2_mean"]

report.update(benign_section)
report["perturbation_l2_per_image"] = l2_section

# H2 gate: fgsm_auc - max_benign_auc > 0.3 AND max_benign_auc < 0.7.
benign_aucs = [v for k, v in benign_section.items() if k.startswith("auc_on_benign_")]
if benign_aucs:
    max_benign = max(benign_aucs)
    min_benign = min(benign_aucs)
    gap = report["auc_on_fgsm"] - max_benign
    report["gate"] = {
        "auc_on_fgsm": report["auc_on_fgsm"],
        "max_auc_on_benign": max_benign,
        "min_auc_on_benign": min_benign,
        "gap": gap,
        "gap_threshold": 0.3,
        "gap_pass": gap > 0.3,
        "max_benign_threshold": 0.7,
        "max_benign_pass": max_benign < 0.7,
        "H2_pass": (gap > 0.3) and (max_benign < 0.7),
    }

with Path("${SUMMARY_JSON}").open("w") as f:
    json.dump(report, f, indent=2)
with Path("${L2_JSON}").open("w") as f:
    json.dump(l2_section, f, indent=2)

print(json.dumps(report, indent=2))
PY

echo ""
echo "=========================================="
echo "  Cross-validation done"
echo "=========================================="
echo "report: ${SUMMARY_JSON}"
echo "l2:     ${L2_JSON}"
