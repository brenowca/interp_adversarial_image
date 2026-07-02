#!/usr/bin/env bash
# Fase 2 — magnitude sweep across small FGSM epsilons (PLAN.md §2).
# Runs the full pipeline per ε and appends a row (ε, ASR, detector AUC, SAE health)
# to a CSV. The SAE is trained on clean activations only by default (Fase 1).
#
# Usage:
#   MAX_BATCHES=50 bash scripts/magnitude_sweep.sh
#   EPSILONS_ONLY="0012 0024" MAX_BATCHES=20 bash scripts/magnitude_sweep.sh  # subset
#
# Runtime estimate on GTX 1060 6GB, MAX_BATCHES=50: ~5 min per ε, ~40 min total.
set -euo pipefail

# Core grid is the small-ε region where H1 is non-trivial. Ceiling values
# (0100 0200 0300) are kept in config/ as sanity controls; add to EPSILONS_ONLY
# to include them.
DEFAULT_EPSILONS=(0001 0002 0004 0008 0012 0016 0024 0032)
EPSILONS=(${EPSILONS_ONLY:-${DEFAULT_EPSILONS[@]}})

MAX_BATCHES=${MAX_BATCHES:-50}
N_SPLITS=${N_SPLITS:-5}
TARGET_LAYER=${TARGET_LAYER:-encoder.layers.encoder_layer_10.mlp}
# Attack family for the sweep: fgsm (default) or pgd. Selects the per-ε config
# config/attack/${ATTACK_FAMILY}_eps_<label>.yaml and the family dir/AUC/ASR names.
ATTACK_FAMILY=${ATTACK_FAMILY:-fgsm}
BASE_CONFIG="config/base.yaml"
MODEL_CONFIG="config/model/vit_b16.yaml"
SAE_CONFIG="config/sae/default.yaml"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR=${RESULTS_DIR:-"outputs/magnitude_sweep_${TIMESTAMP}"}
mkdir -p "${RESULTS_DIR}"

METRICS_FILE="${RESULTS_DIR}/magnitude_sweep_metrics.csv"
echo "epsilon,epsilon_label,attack_success_rate,clean_accuracy,attack_accuracy,detector_roc_auc,detector_roc_auc_std,detector_pr_auc,sae_recon_mse,sae_fve,sae_L0_mean,sae_dead_fraction" > "${METRICS_FILE}"

echo "Magnitude sweep starting"
echo "  EPSILONS      = ${EPSILONS[*]}"
echo "  MAX_BATCHES   = ${MAX_BATCHES}"
echo "  RESULTS_DIR   = ${RESULTS_DIR}"
echo "  METRICS_FILE  = ${METRICS_FILE}"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

for eps_label in "${EPSILONS[@]}"; do
  # Label convention: 4-digit label = epsilon * 1000 (e.g. "0012" -> 0.012).
  # This matches the epsilon value written in config/attack/fgsm_eps_${label}.yaml.
  EPS_FLOAT=$(python -c "print(int('${eps_label}')/1000.0)")
  echo ""
  echo "=========================================="
  echo "  ε label=${eps_label}  (epsilon=${EPS_FLOAT})"
  echo "=========================================="

  ATTACK_CONFIG="config/attack/${ATTACK_FAMILY}_eps_${eps_label}.yaml"
  if [[ ! -f ${ATTACK_CONFIG} ]]; then
    echo "SKIP — missing ${ATTACK_CONFIG}"
    continue
  fi

  RUN_BASE="${RESULTS_DIR}/${eps_label}"
  mkdir -p "${RUN_BASE}"

  python -m adv_interp.cli.generate_attacks \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attack-config "${ATTACK_CONFIG}" \
    --output "${RUN_BASE}/attacks" \
    --max-batches "${MAX_BATCHES}"

  python -m adv_interp.cli.collect_activations \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN_BASE}/attacks/attacks" \
    --output "${RUN_BASE}/activations"

  python -m adv_interp.cli.train_sae \
    --config "${BASE_CONFIG}" --sae-config "${SAE_CONFIG}" \
    --activations-dir "${RUN_BASE}/activations/activations" \
    --output "${RUN_BASE}/sae" \
    --target-layer "${TARGET_LAYER}" \
    --save-latents

  python -m adv_interp.cli.evaluate_detector \
    --latents-dir "${RUN_BASE}/sae/latents" \
    --output "${RUN_BASE}/eval" \
    --n-splits "${N_SPLITS}" \
    --clean-substrings clean

  python -m adv_interp.cli.compute_asr \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN_BASE}/attacks/attacks" \
    --attack-name "${ATTACK_FAMILY}" \
    --output "${RUN_BASE}/asr.json" > /dev/null

  # Append a CSV row. The sae_health.json lives under sae/sae/sae_health.json
  # because train_sae writes its artifacts into a "sae" subdir of --output.
  python - <<PY
import json
label = "${eps_label}"
eps = int(label) / 1000.0
det = json.load(open("${RUN_BASE}/eval/metrics.json"))
asr = json.load(open("${RUN_BASE}/asr.json"))
hp  = json.load(open("${RUN_BASE}/sae/sae/sae_health.json"))
# Grouped-CV eval: pick the attack family (clean-vs-${ATTACK_FAMILY} AUC) from per_family.
fams = det["per_family"]
fkeys = [k for k in fams if "${ATTACK_FAMILY}" in k.lower()] or list(fams)
fam = fams[fkeys[0]]
row = (
    f"{eps},{label},"
    f"{asr['attack_success_rate']:.4f},{asr['clean_accuracy']:.4f},{asr['attack_accuracy']:.4f},"
    f"{fam['roc_auc_mean']:.4f},{fam['roc_auc_std']:.4f},{fam['pr_auc_mean']:.4f},"
    f"{hp['reconstruction_mse']:.5f},{hp['reconstruction_fve']:.4f},{hp['L0_mean']:.1f},{hp['dead_feature_fraction']:.4f}"
)
with open("${METRICS_FILE}", "a") as f:
    f.write(row + "\n")
print(row)
PY

  echo "  ✓ ${eps_label} done"
done

echo ""
echo "=========================================="
echo "  Sweep complete"
echo "=========================================="
echo "CSV: ${METRICS_FILE}"
column -t -s, "${METRICS_FILE}" | head -20
