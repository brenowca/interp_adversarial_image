#!/bin/bash
#SBATCH --partition=poti
#SBATCH --nodelist=poti3
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p7-detect
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.err

# JOURNAL_V3 P7 — CPU stage: per-family grouped-CV AUCs (gate layer mlp_10 first, then
# exploratory layers) + aggregation (gaps, verdicts, branch). Detector fits pinned to
# poti3 (Breno 2026-10-07). Resumable: rows already in p7_auc.csv are skipped.
# SMOKE: sbatch --time=00:20:00 --export=ALL,SOURCE_SHA=<sha>,RUNS=smoke .../detect.sh
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] p7-detect: $*"; }
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-19_apgd-p7
RUNS=${RUNS:-runs}                       # runs | smoke
SEEDS=${SEEDS:-"42 43 44 45 46"}
OUT=$EXPDIR/outputs; [ "$RUNS" = runs ] || OUT=$EXPDIR/outputs/smoke
WORKTREE=${SCRATCH:-/tmp}/worktree-p7d-${SLURM_JOB_ID:-local}
hb "node=$(hostname) sha=$SOURCE_SHA runs=$RUNS seeds=$SEEDS"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:$WORKTREE/experiments/2026-10-19_apgd-p7:${PYTHONPATH:-}"
cd "$WORKTREE"
python experiments/2026-10-19_apgd-p7/p7_detect.py --runs-dir "$EXPDIR/outputs/$RUNS" \
  --out "$OUT/detect" --seeds $SEEDS
hb "aggregate"
python experiments/2026-10-19_apgd-p7/p7_aggregate.py --runs-dir "$EXPDIR/outputs/$RUNS" \
  --auc-csv "$OUT/detect/p7_auc.csv" --calib "$EXPDIR/outputs/calib/dx_calibration.json" --out "$OUT"
hb "DONE"
