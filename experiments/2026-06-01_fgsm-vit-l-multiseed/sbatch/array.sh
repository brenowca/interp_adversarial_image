#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=fgsm-vit-l-ms
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_fgsm-vit-l-multiseed/logs/seed-%a-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_fgsm-vit-l-multiseed/logs/seed-%a-%A_%a.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Per-task seed selection (input override, not code) ---
SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
SUFFIX=seed${SEED}

# --- Convention paths ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=71283f6e0d8b1c2df7a85ba6483b7c77ae1c76d2
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_fgsm-vit-l-multiseed
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}

hb "node=$(hostname) array=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID seed=$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize code at recorded SHA in isolated worktree ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- Per-task overrides in worktree base.yaml ---
#  1. seed (per-task variable)
#  2. batch_size 32 → 8 (ViT-L safety margin; smoke-validated)
hb "overriding seed=$SEED and batch_size=8 in $WORKTREE/config/base.yaml"
sed -i "s/^seed:.*/seed: $SEED/" "$WORKTREE/config/base.yaml"
sed -i "s/^  batch_size:.*/  batch_size: 8/" "$WORKTREE/config/base.yaml"
grep -E "^seed:|^  batch_size:" "$WORKTREE/config/base.yaml"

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
# MAX_BATCHES=200 compensates for batch_size=8 override: 200 × 8 = 1600 imgs/type,
# matching ViT-B/16 baseline (50 × 32). Initial v1 ran MAX_BATCHES=50 → only
# 400 imgs/type → not comparable. See README "Notas" for the v1 vs v2 history.
MAX_BATCHES=200

hb "stage 1/5: generate_attacks (ViT-L, batch=8, MAX_BATCHES=$MAX_BATCHES)"
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml --model-config config/model/vit_l16.yaml \
  --attack-config config/attack/fgsm.yaml \
  --output "$EXPDIR/outputs/runs/attacks_${SUFFIX}" \
  --max-batches $MAX_BATCHES

hb "stage 2/5: collect_activations"
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml --model-config config/model/vit_l16.yaml \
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

hb "metrics for seed=$SEED:"
cat "$EXPDIR/outputs/runs/eval_${SUFFIX}/metrics.json"
echo
hb "DONE seed=$SEED"
