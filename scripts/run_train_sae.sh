#!/usr/bin/env bash
set -euo pipefail

python -m adv_interp.cli.train_sae   --config config/base.yaml   --sae-config config/sae/default.yaml   --activations-dir outputs/runs/example_run/activations
