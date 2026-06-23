#!/usr/bin/env bash
# Fase 3 — H2 cross-validation (corrected protocol, 2026-06-22).
#
# Measures clean-vs-{fgsm, each benign} the SAME way — isolated per family,
# grouped k-fold CV, standardized, converged logistic — via the canonical
# `evaluate_detector`, and emits the H2 gate from
# adv_interp.detection.evaluation.h2_gate (auc_on_fgsm is ISOLATED clean-vs-fgsm).
#
# Replaces the old flow (a pre-trained detector evaluated in-sample; auc_on_fgsm
# read from a pooled clean+{fgsm,stego} eval — mislabeled; gate assembled in a
# shell heredoc). Old version recoverable via git history.
#
# Reuses the main run's clean/ and fgsm/ latents (already encoded by SAE_PT);
# only the 4 benign families are generated + encoded here through the SAME SAE.
#
# Usage:
#   SAE_PT=outputs/runs/sae_<suffix>/sae/sae.pt \
#   MAIN_LATENTS=outputs/runs/sae_<suffix>/latents \
#   MAX_BATCHES=50 bash scripts/cross_validation.sh
set -euo pipefail

BASE_CONFIG=${BASE_CONFIG:-config/base.yaml}
MODEL_CONFIG=${MODEL_CONFIG:-config/model/vit_b16.yaml}
SAE_PT=${SAE_PT:?set SAE_PT to the clean-only SAE state_dict}
MAIN_LATENTS=${MAIN_LATENTS:?set MAIN_LATENTS to the main run latents/ (has clean/ + fgsm/)}
MAX_BATCHES=${MAX_BATCHES:-50}
N_SPLITS=${N_SPLITS:-5}
BENIGN_TYPES=(gaussian_noise gaussian_blur jpeg_compression random_dropout)
RESULTS_DIR=${RESULTS_DIR:-outputs/cross_validation_corrected}

COMBINED="${RESULTS_DIR}/latents"
mkdir -p "${COMBINED}"

for pt in "${SAE_PT}"; do
  [[ -f "${pt}" ]] || { echo "ERROR: ${pt} não existe."; exit 1; }
done
for d in clean fgsm; do
  [[ -d "${MAIN_LATENTS}/${d}" ]] || { echo "ERROR: ${MAIN_LATENTS}/${d} não existe."; exit 1; }
done

echo "=== Fase 3 cross-validation (corrected) ==="
echo "  SAE          = ${SAE_PT}"
echo "  MAIN_LATENTS = ${MAIN_LATENTS}"
echo "  BENIGN_TYPES = ${BENIGN_TYPES[*]}"
echo "  N_SPLITS     = ${N_SPLITS}"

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

  # Keep ONLY the benign family (clean comes from MAIN_LATENTS; stego is hardcoded
  # by generate_attacks and irrelevant to H2).
  rm -rf "${RUN}/attacks/attacks/stego" "${RUN}/attacks/attacks/clean"

  python -m adv_interp.cli.collect_activations \
    --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attacks-dir "${RUN}/attacks/attacks" --output "${RUN}/activations"

  python -m adv_interp.cli.encode_latents \
    --activations-dir "${RUN}/activations/activations" \
    --sae "${SAE_PT}" --output "${RUN}/latents_dir"

  ln -sfn "$(readlink -f "${RUN}/latents_dir/latents/benign_${bt}")" "${COMBINED}/benign_${bt}"
done

# One isolated, grouped-CV eval over clean + fgsm + the 4 benigns. The H2 gate
# (fgsm vs max-benign) is emitted automatically because fgsm + benign_* are present.
python -m adv_interp.cli.evaluate_detector \
  --latents-dir "${COMBINED}" \
  --output "${RESULTS_DIR}" \
  --n-splits "${N_SPLITS}"

echo "=== done. H2 report: ${RESULTS_DIR}/metrics.json ==="
