#!/usr/bin/env bash
set -euo pipefail

python -m adv_interp.cli.generate_attacks   --config config/base.yaml   --model-config config/model/vit_b16.yaml   --attack-config config/attack/fgsm.yaml
