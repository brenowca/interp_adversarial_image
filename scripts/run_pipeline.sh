#!/usr/bin/env bash
set -euo pipefail

SUFFIX=${SUFFIX:-debug}
# Override max-batches via MAX_BATCHES env var; 50 × batch_size=32 = 1600 images/variant,
# which gives the downstream logistic detector enough samples to produce a meaningful AUC.
# Set MAX_BATCHES=2 for a smoke run (~5s per stage).
MAX_BATCHES=${MAX_BATCHES:-50}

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
  --save-latents

# 4) Train detector on saved latents
python -m adv_interp.cli.train_detector \
  --config config/base.yaml \
  --latents-dir outputs/runs/sae_${SUFFIX}/latents \
  --output outputs/runs/detector_${SUFFIX} \
  --clean-substrings clean

# 5) Evaluate detector
python -m adv_interp.cli.evaluate_detector \
  --config config/base.yaml \
  --latents outputs/runs/sae_${SUFFIX}/latents \
  --detector outputs/runs/detector_${SUFFIX}/detector.pt \
  --detector-type logistic \
  --output outputs/runs/eval_${SUFFIX} \
  --clean-substrings clean