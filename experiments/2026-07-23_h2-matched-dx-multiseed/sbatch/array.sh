#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-4
#SBATCH --job-name=h2mdx-ms
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-23_h2-matched-dx-multiseed/logs/job-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-23_h2-matched-dx-multiseed/logs/job-%A_%a.err

# Multi-seed replication of E1 (h2-matched-dx): one array task = one seed (42+id).
# Calibrated benign _dx.yaml are REUSED from E1 (no per-seed recalibration); each
# seed verifies realized ‖Δx‖ @ mlp_10 within ±20% of the E1 target instead.
# SMOKE: sbatch --array=0 --export=ALL,MAX_BATCHES=3 experiments/2026-07-23_h2-matched-dx-multiseed/sbatch/array.sh
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=affb8183f2cc6d15d7dcaf5cc743df43bbd9c9fd
EXPDIR=$SOURCE_REPO/experiments/2026-07-23_h2-matched-dx-multiseed
E1DIR=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx
MODEL_CONFIG=config/model/vit_b16_6layer.yaml   # committed at $SOURCE_SHA
SEED=$((42 + ${SLURM_ARRAY_TASK_ID:-0}))
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} array_task=${SLURM_ARRAY_TASK_ID:-0} SEED=${SEED} MAX_BATCHES=${MAX_BATCHES:-50}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# Pre-flight: reused E1 calibration artifacts + frozen driver present.
for p in "$E1DIR/outputs/calib/dx_calibration.json" "$E1DIR/decomp_driver.py" \
         "$E1DIR/outputs/calib/benign_gaussian_noise_dx.yaml" \
         "$E1DIR/outputs/calib/benign_gaussian_blur_dx.yaml" \
         "$E1DIR/outputs/calib/benign_jpeg_compression_dx.yaml" \
         "$E1DIR/outputs/calib/benign_random_dropout_dx.yaml"; do
  [ -e "$p" ] || { echo "FAIL: missing reuse artifact $p"; exit 1; }
done

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# Per-seed override (D3.b convention) + reused calibrated benign configs as inputs.
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"
cp "$E1DIR"/outputs/calib/benign_*_dx.yaml "$WORKTREE/config/attack/"

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

SEED="$SEED" EXPDIR="$EXPDIR" MODEL_CONFIG="$MODEL_CONFIG" \
  DECOMP_DRIVER="$E1DIR/decomp_driver.py" \
  CALIB_TARGET_JSON="$E1DIR/outputs/calib/dx_calibration.json" \
  MAX_BATCHES="${MAX_BATCHES:-50}" \
  bash "$EXPDIR/run_seed.sh"

hb "DONE array task seed=${SEED}"
