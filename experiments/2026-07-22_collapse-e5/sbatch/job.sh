#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=collapse-e5
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-22_collapse-e5/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-22_collapse-e5/logs/job-%j.err

# E5 — the title figure: score↔‖Δx‖ COLLAPSE test (EXPERIMENT_PLAN_ATTACKS.md §E5).
# CPU-only, read-only over FROZEN E1 artifacts (SAE latents + displacement.csv). No
# model, no GPU, no re-attack, no SAE retrain. Estimators imported UNMODIFIED from src
# (adv_interp.detection.scores.grouped_cv_scores, adv_interp.analysis.collapse_test).
# Code is pinned at SOURCE_SHA via a git worktree whose src/ is prepended to PYTHONPATH
# (the venv editable-install points at the working tree; the prepend makes imports come
# from the pinned SHA regardless of working-tree state). The driver is the untracked
# experiment file experiments/2026-07-22_collapse-e5/collapse_driver.py.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=a48b3fbba98532dc57a1ced25644428b9131af08
EXPDIR=$SOURCE_REPO/experiments/2026-07-22_collapse-e5
E1=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs
LATENTS_DIR=$E1/runs/lat_mlp_10/latents
DISP_CSV=$E1/displacement.csv
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} sha=$SOURCE_SHA"

# --- pre-flight: frozen E1 inputs must resolve ---
hb "pre-flight: check frozen E1 inputs"
[ -f "$DISP_CSV" ] || { echo "FAIL: missing $DISP_CSV"; exit 1; }
for s in clean fgsm benign_gaussian_noise benign_gaussian_blur benign_jpeg_compression benign_random_dropout; do
  [ -f "$LATENTS_DIR/$s/latents_all.pt" ] || { echo "FAIL: missing $LATENTS_DIR/$s/latents_all.pt"; exit 1; }
done
echo "  inputs OK"

# --- SHA-pinned code (CLAUDE.md §3) ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"   # imports resolve from the pinned SHA
hb "collapse_test.py at pinned SHA: $(git -C "$SOURCE_REPO" rev-parse --short "$SOURCE_SHA")"

hb "run collapse_driver.py (single clean-vs-fgsm detector, score all families, collapse test)"
python "$EXPDIR/collapse_driver.py" \
  --latents-dir "$LATENTS_DIR" \
  --displacement-csv "$DISP_CSV" \
  --layer mlp_10 --n-splits 5 \
  --out "$EXPDIR/outputs"

hb "DONE — E5 collapse test: outputs/metrics.json, collapse_table.csv, collapse_e5_mlp_10.png"
