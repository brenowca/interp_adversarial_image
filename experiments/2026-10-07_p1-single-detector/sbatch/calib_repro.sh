#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --job-name=p1-calib
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%j.err

# JOURNAL_V3 P1 step 2 — does the generalized collapse_driver.py reproduce the calibration
# cell (mlp_10, z, seed 42, fixed [1.8, 2.2]) exactly? CPU-only, read-only over E1
# latents + displacement.csv. Same resources as the original E5 job (806642, tupi1, 8 CPU).
# Pin the node with `sbatch --nodelist=<node>`; output goes to outputs/calib_repro_<node>.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-07_p1-single-detector
E1=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs   # heavy inputs: source repo, not worktree
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}
NODE=$(hostname -s)

hb "node=$NODE job=${SLURM_JOB_ID:-local} sha=$SOURCE_SHA cpu=$(lscpu | sed -n 's/^Model name: *//p')"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"

hb "collapse_driver.py --layer mlp_10 --rep z --seed 42 --band fixed"
python "$WORKTREE/experiments/2026-07-22_collapse-e5/collapse_driver.py" \
  --layer mlp_10 --rep z --seed 42 --band fixed \
  --latents-dir "$E1/runs/lat_mlp_10/latents" \
  --displacement-csv "$E1/displacement.csv" \
  --sae-health "$E1/runs/sae_mlp_10/sae/sae_health.json" \
  --journal "$WORKTREE/JOURNAL_V3.md" \
  --out "$EXPDIR/outputs/calib_repro_${NODE}"
hb "DONE"
