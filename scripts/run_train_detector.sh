#!/usr/bin/env bash
set -euo pipefail

# Standalone detection eval: grouped-CV, per-family, on SAE latents.
# The old train_detector wrapper is gone — detection is now a single
# evaluate_detector call (no pre-trained detector). Old version in git history.
python -m adv_interp.cli.evaluate_detector   --latents-dir outputs/runs/example_run/sae_latents   --output outputs/runs/example_run/eval   --clean-substrings clean
