#!/usr/bin/env bash
set -euo pipefail

SUFFIX=${SUFFIX:-debug}
# Override max-batches via MAX_BATCHES env var; 50 × batch_size=32 = 1600 images/variant,
# which gives the downstream grouped-CV detector enough samples to produce a meaningful AUC.
# Set MAX_BATCHES=2 for a smoke run (~5s per stage).
MAX_BATCHES=${MAX_BATCHES:-50}
TARGET_LAYER=${TARGET_LAYER:-encoder.layers.encoder_layer_10.mlp}

# 1) Generate attacks
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attack-config config/attack/fgsm.yaml \
  --output outputs/runs/attacks_${SUFFIX} \
  --max-batches ${MAX_BATCHES}
  
# 2) Collect activations (labels included)
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attacks-dir outputs/runs/attacks_${SUFFIX}/attacks \
  --output outputs/runs/activations_${SUFFIX}

# 3) Train SAE and save latents+labels
python -m adv_interp.cli.train_sae \
  --config config/base.yaml \
  --sae-config config/sae/default.yaml \
  --activations-dir outputs/runs/activations_${SUFFIX}/activations \
  --output outputs/runs/sae_${SUFFIX} \
  --target-layer "${TARGET_LAYER}" \
  --save-latents

# 4) Evaluate detection — grouped-CV, per-family, on the SAE latents
python -m adv_interp.cli.evaluate_detector \
  --latents-dir outputs/runs/sae_${SUFFIX}/latents \
  --output outputs/runs/eval_${SUFFIX} \
  --clean-substrings clean