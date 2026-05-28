#!/bin/bash
#SBATCH --partition=tupi,cidia
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=fgsm-ms-mlp11
#SBATCH --output=/home/users/bwsrdcarvalho/experiments/2026-05-28_fgsm-multiseed-mlp11/logs/seed-%a-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/experiments/2026-05-28_fgsm-multiseed-mlp11/logs/seed-%a-%A_%a.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Per-task seed selection (input override, not code) ---
SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
SUFFIX=seed${SEED}

# --- Convention paths (SHA = exactly what runs, see .experiment-meta.json) ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=ea79f361b247856d1cb7c65d3d0e38981f31cde8
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-multiseed-mlp11
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}

hb "node=$(hostname) array=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID seed=$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize code at recorded SHA in isolated worktree ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"

# Cleanup on exit (even if pipeline fails). Use temp marker so trap doesn't
# fire before the worktree exists.
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- Per-task input override: seed only ---
hb "override seed in $WORKTREE/config/base.yaml: $SEED"
sed -i "s/^seed:.*/seed: $SEED/" "$WORKTREE/config/base.yaml"
grep "^seed:" "$WORKTREE/config/base.yaml"

# --- Symlink pre-existing artifacts into worktree ---
# (data + linear-probe head are shared across seeds — produced by smoke 788975)
hb "symlinking data + head ckpt from source_repo into worktree"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"

# --- Activate venv (lives in source_repo, shared across all jobs) ---
hb "activate venv: $SOURCE_REPO/.venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print('  CUDA OK:', torch.cuda.get_device_name(0), 'torch', torch.__version__)"

# --- Run pipeline (5 stages, outputs to EXPDIR not source_repo) ---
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

# --- Summary ---
hb "metrics for seed=$SEED:"
cat "$EXPDIR/outputs/runs/eval_${SUFFIX}/metrics.json"
echo
hb "DONE seed=$SEED"
