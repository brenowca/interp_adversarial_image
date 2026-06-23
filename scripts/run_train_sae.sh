#!/usr/bin/env bash
set -euo pipefail

TARGET_LAYER=${TARGET_LAYER:-encoder.layers.encoder_layer_10.mlp}

python -m adv_interp.cli.train_sae   --config config/base.yaml   --sae-config config/sae/default.yaml   --activations-dir outputs/runs/example_run/activations   --target-layer "${TARGET_LAYER}"
