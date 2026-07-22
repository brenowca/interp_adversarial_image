#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=04:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=h2-matched-dx
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-22_h2-matched-dx/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-22_h2-matched-dx/logs/job-%j.err

# E1 — H2 @ ε=0.004, MATCHED-‖Δx‖ benigns, 6 layers, + per-example ‖Δx‖ & scores.
# Code runs from a SHA-pinned worktree; the 6-layer model config and the runtime-
# generated benign_*_dx.yaml are inputs dropped into the worktree config dir.
# SMOKE: sbatch --export=ALL,MAX_BATCHES=3,CALIB_BATCHES=3 experiments/2026-07-22_h2-matched-dx/sbatch/job.sh
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=188924bb6c4b8b29601b62ceef84309f70ebe278
EXPDIR=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx
MODEL_CONFIG_REL=config/model/vit_b16_6layer.yaml
SEED=42
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

# Reused clean+fgsm@0.004 attack images (paired), only for measuring the FGSM ‖Δx‖
# calibration target. FGSM/benigns/clean for the run itself are regenerated fresh.
REUSE_ATT=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/attacks/attacks

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} MAX_BATCHES=${MAX_BATCHES:-50} CALIB_BATCHES=${CALIB_BATCHES:-12}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# 6-layer model config is a NEW input (not committed at $SOURCE_SHA); drop it in.
cp "$SOURCE_REPO/$MODEL_CONFIG_REL" "$WORKTREE/$MODEL_CONFIG_REL"
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

# Pre-flight: reuse artifacts present.
for p in "$REUSE_ATT/clean" "$REUSE_ATT/fgsm"; do
  [ -e "$p" ] || { echo "FAIL: missing reuse artifact $p"; exit 1; }
done

MAX_BATCHES="${MAX_BATCHES:-50}" CALIB_BATCHES="${CALIB_BATCHES:-12}" \
  MODEL_CONFIG="$MODEL_CONFIG_REL" EXPDIR="$EXPDIR" \
  CALIB_SCRIPT="$EXPDIR/calibrate_dx.py" DECOMP_DRIVER="$EXPDIR/decomp_driver.py" \
  REUSE_ATT="$REUSE_ATT" \
  bash "$EXPDIR/run_pipeline.sh"

hb "DONE job.sh"
