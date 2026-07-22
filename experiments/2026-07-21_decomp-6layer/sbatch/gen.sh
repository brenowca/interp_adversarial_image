#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=decomp6-gen
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_decomp-6layer/logs/gen-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_decomp-6layer/logs/gen-%j.err

# E2 stage GEN (GPU): generate fgsm@0004 + 4 matched benigns, collect 6-layer
# activations in one forward, train 6 clean-only SAEs, write decomp_params.yaml.
# GPU held only for this short phase; the long decomposition runs GPU-free (decomp.sh).
#
# STAGE defaults to gen (full run); the smoke submits with --export STAGE=all,MAX_BATCHES=3
# to validate the whole 6-layer collect+SAE+decomp chain end-to-end in one quick job.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=643dd6c1c368dfde7309555e9971564bcdd2c0c5
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_decomp-6layer
MODEL_CONFIG_REL=config/model/vit_b16_6layer.yaml
SEED=42
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} STAGE=${STAGE:-gen} MAX_BATCHES=${MAX_BATCHES:-50}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# The 6-layer model config is a NEW input (not yet committed at $SOURCE_SHA); drop it
# into the worktree, same as the seed override — code is @ SHA, config is the input.
cp "$SOURCE_REPO/$MODEL_CONFIG_REL" "$WORKTREE/$MODEL_CONFIG_REL"
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

STAGE="${STAGE:-gen}" MAX_BATCHES="${MAX_BATCHES:-50}" \
  MODEL_CONFIG="$MODEL_CONFIG_REL" DRIVER="$EXPDIR/residual_decomposition.py" \
  OUT="$EXPDIR/outputs" \
  bash "$EXPDIR/run_pipeline.sh"

hb "DONE gen.sh (STAGE=${STAGE:-gen})"
