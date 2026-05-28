#!/bin/bash
#SBATCH --partition=tupi,cidia
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=fgsm-layersweep
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep/logs/layer-%a-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep/logs/layer-%a-%A_%a.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Per-task layer selection (input override, not code) ---
LAYER_INDICES=(0 3 6 9 11)
LAYER_IDX=${LAYER_INDICES[$SLURM_ARRAY_TASK_ID]}
LAYER_NAME="encoder.layers.encoder_layer_${LAYER_IDX}.mlp"
SUFFIX="mlp${LAYER_IDX}"

# --- Convention paths ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=d3c0ade8ffef5c68d853b407a7437b5c90c0d7de
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}

hb "node=$(hostname) array=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID layer=$LAYER_NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize code at recorded SHA in isolated worktree ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"

# Cleanup worktree on exit (even on failure)
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- Per-task input override: replace target_layers in the MODEL config ---
# (target_layers is a YAML list — sed is fragile, use Python+PyYAML).
hb "rewriting $WORKTREE/config/model/vit_b16.yaml target_layers → [$LAYER_NAME]"
"$SOURCE_REPO/.venv/bin/python" <<PY
import yaml
from pathlib import Path
p = Path("$WORKTREE/config/model/vit_b16.yaml")
cfg = yaml.safe_load(p.read_text())
cfg["target_layers"] = ["$LAYER_NAME"]
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("  new target_layers =", cfg["target_layers"])
PY
grep -A1 "^target_layers:" "$WORKTREE/config/model/vit_b16.yaml" | head -3

# Also override base.yaml (loaded before model.yaml; merge_dicts puts model on top
# but keep base consistent for any code path that reads it independently).
"$SOURCE_REPO/.venv/bin/python" <<PY
import yaml
from pathlib import Path
p = Path("$WORKTREE/config/base.yaml")
cfg = yaml.safe_load(p.read_text())
cfg["model"]["target_layers"] = ["$LAYER_NAME"]
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

# --- Symlink pre-existing artifacts into worktree ---
hb "symlinking data + head ckpt"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"

# --- Activate venv ---
hb "activate venv: $SOURCE_REPO/.venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print('  CUDA OK:', torch.cuda.get_device_name(0), 'torch', torch.__version__)"

# --- Run pipeline, outputs go to experiment dir ---
cd "$WORKTREE"
mkdir -p "$EXPDIR/outputs/runs"
MAX_BATCHES=50

hb "stage 1/5: generate_attacks"
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml --model-config config/model/vit_b16.yaml \
  --attack-config config/attack/fgsm.yaml \
  --output "$EXPDIR/outputs/runs/attacks_${SUFFIX}" \
  --max-batches $MAX_BATCHES

hb "stage 2/5: collect_activations"
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml --model-config config/model/vit_b16.yaml \
  --attacks-dir "$EXPDIR/outputs/runs/attacks_${SUFFIX}/attacks" \
  --output "$EXPDIR/outputs/runs/activations_${SUFFIX}"

hb "stage 3/5: train_sae"
python -m adv_interp.cli.train_sae \
  --config config/base.yaml --sae-config config/sae/default.yaml \
  --activations-dir "$EXPDIR/outputs/runs/activations_${SUFFIX}/activations" \
  --output "$EXPDIR/outputs/runs/sae_${SUFFIX}" \
  --save-latents

hb "stage 4/5: train_detector"
python -m adv_interp.cli.train_detector \
  --config config/base.yaml \
  --latents-dir "$EXPDIR/outputs/runs/sae_${SUFFIX}/latents" \
  --output "$EXPDIR/outputs/runs/detector_${SUFFIX}" \
  --clean-substrings clean

hb "stage 5/5: evaluate_detector"
python -m adv_interp.cli.evaluate_detector \
  --config config/base.yaml \
  --latents "$EXPDIR/outputs/runs/sae_${SUFFIX}/latents" \
  --detector "$EXPDIR/outputs/runs/detector_${SUFFIX}/detector.pt" \
  --detector-type logistic \
  --output "$EXPDIR/outputs/runs/eval_${SUFFIX}" \
  --clean-substrings clean

hb "metrics for layer=$LAYER_NAME:"
cat "$EXPDIR/outputs/runs/eval_${SUFFIX}/metrics.json"
echo
hb "DONE layer=$LAYER_NAME"
