#!/bin/bash
#SBATCH --partition=tupi
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=vit-l16-smoke
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-31_vit-l16-smoke/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-31_vit-l16-smoke/logs/job-%j.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Convention paths ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=8b6dcb3a6b4317da33ddcb074631f074a74afbdb
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-31_vit-l16-smoke
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize code at recorded SHA in isolated worktree ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- Override batch_size in worktree base.yaml (safety margin for ViT-L) ---
hb "override batch_size in $WORKTREE/config/base.yaml: 32 → 8"
sed -i "s/^  batch_size:.*/  batch_size: 8/" "$WORKTREE/config/base.yaml"
grep "batch_size:" "$WORKTREE/config/base.yaml"

# --- Symlink data into worktree (CIFAR-10 already downloaded) ---
hb "symlinking data from source_repo into worktree"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"

# --- Activate venv ---
hb "activate venv: $SOURCE_REPO/.venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print('  CUDA OK:', torch.cuda.get_device_name(0))"

# --- Pre-flight: verify the vit_l16 branch loads (cheaper than running stage 1) ---
hb "pre-flight: load_model(vit_l16) with pretrained weights"
cd "$WORKTREE"
python -c "
from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model
cfg = load_config('config/base.yaml', model='config/model/vit_l16.yaml')
m = load_model(cfg.model)
print('  model:', type(m.model).__name__)
print('  head out:', m.model.heads.head.out_features)
print('  target_layers:', cfg.model.target_layers)
"

# --- Run pipeline (5 stages, MAX_BATCHES=2) ---
MAX_BATCHES=2
SUFFIX=smoke
mkdir -p "$EXPDIR/outputs/runs"

hb "stage 1/5: generate_attacks (ViT-L, batch_size=8, MAX_BATCHES=$MAX_BATCHES)"
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml \
  --model-config config/model/vit_l16.yaml \
  --attack-config config/attack/fgsm.yaml \
  --output "$EXPDIR/outputs/runs/attacks_${SUFFIX}" \
  --max-batches $MAX_BATCHES

hb "stage 2/5: collect_activations"
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml \
  --model-config config/model/vit_l16.yaml \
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

hb "metrics (sem significado — head random):"
cat "$EXPDIR/outputs/runs/eval_${SUFFIX}/metrics.json"
echo
hb "DONE — plumbing OK"
