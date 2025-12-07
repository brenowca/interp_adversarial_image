#!/usr/bin/env bash
set -euo pipefail

python -m adv_interp.cli.train_detector   --config config/base.yaml   --latents-dir outputs/runs/example_run/sae_latents
