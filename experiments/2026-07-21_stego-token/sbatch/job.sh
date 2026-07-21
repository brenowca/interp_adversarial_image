#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --job-name=stego-token
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_stego-token/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_stego-token/logs/job-%j.err

# E9 — token-resolved probe on stego (defends L4). CPU-only, read-only over FROZEN
# stego + clean activations (mlp_10, eps=0.004). No model, no GPU, no re-attack.
# SHA-pinned worktree so the canonical numbers come from a clean tree.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=643dd6c1c368dfde7309555e9971564bcdd2c0c5
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_stego-token
ACTS=$SOURCE_REPO/experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} sha=$SOURCE_SHA"

cleanup() { git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true; }
trap cleanup EXIT

hb "materialize code at SHA via git worktree -> $WORKTREE"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"

# venv lives in the source repo (not versioned into the worktree); activate it.
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"

# One BLAS thread per process: the per-token scan parallelizes over positions with
# joblib (N_JOBS workers); letting each sklearn/BLAS call also spawn threads would
# oversubscribe the cores. Parallelism = across tokens, not within a fit.
N_JOBS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Resolve the frozen activation dirs (symlink or real dir both fine).
CLEAN_DIR="$ACTS/clean"
STEGO_DIR="$ACTS/stego"
hb "clean dir: $CLEAN_DIR ($(ls "$CLEAN_DIR"/batch_*.pt 2>/dev/null | wc -l) batches)"
hb "stego dir: $STEGO_DIR ($(ls "$STEGO_DIR"/batch_*.pt 2>/dev/null | wc -l) batches)"
[ "$(ls "$CLEAN_DIR"/batch_*.pt 2>/dev/null | wc -l)" -ge 1 ] || { echo "FAIL: empty clean"; exit 1; }
[ "$(ls "$STEGO_DIR"/batch_*.pt 2>/dev/null | wc -l)" -ge 1 ] || { echo "FAIL: empty stego"; exit 1; }

hb "run token_probe_driver.py (meanpool/cls/maxpool + per-token scan)"
python "$EXPDIR/token_probe_driver.py" \
  --clean-dir "$CLEAN_DIR" \
  --stego-dir "$STEGO_DIR" \
  --layer mlp_10 \
  --n-splits 5 \
  --n-jobs "$N_JOBS" \
  --out "$EXPDIR/outputs/token_probe_metrics.json"

hb "DONE — E9 token-resolved stego probe (see summary above + metrics.json)"
