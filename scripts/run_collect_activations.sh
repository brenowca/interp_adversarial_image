#!/usr/bin/env bash
set -euo pipefail

python -m adv_interp.cli.collect_activations   --config config/base.yaml   --model-config config/model/vit_b16.yaml   --attacks-dir outputs/runs/example_run/attacks
