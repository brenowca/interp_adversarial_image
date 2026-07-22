#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=maha-e8
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_mahalanobis/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_mahalanobis/logs/job-%j.err

# E8 — Mahalanobis-on-raw-activations baseline (Lee et al. 2018). CPU-only, read-only
# over FROZEN activations (no model, no GPU, no re-attack, no SAE). Estimator imported
# unmodified from adv_interp.detection.signals.grouped_cv_mahalanobis. Runs from the
# source repo working tree (HEAD SHA recorded in .experiment-meta.json); the driver is
# the untracked experiment file experiments/2026-07-21_mahalanobis/maha_baseline.py.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_mahalanobis

hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
cd "$SOURCE_REPO"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

# --- pre-flight: frozen activation sources must resolve ---
hb "pre-flight: check frozen activation sources"
DECOMP=$EXPDIR/../2026-06-30_decomp-eps0004/outputs/acts_mlp10
[ -d "$DECOMP/clean" ] || { echo "FAIL: missing $DECOMP/clean"; exit 1; }
for eps in 0002 0004; do for s in 42 43 44 45 46; do
  d="$EXPDIR/../2026-07-02_gap-robustness/outputs/runs/cell_${eps}_seed${s}/acts/activations/clean"
  [ "$(ls "$d"/batch_*.pt 2>/dev/null | wc -l)" -ge 1 ] || { echo "FAIL: empty $d"; exit 1; }
done; done
echo "  sources OK"

hb "run maha_baseline.py (Mahalanobis on mean-pooled x)"
python "$EXPDIR/maha_baseline.py" --out "$EXPDIR/outputs"

hb "maha_vs_logit.csv:"
column -t -s, "$EXPDIR/outputs/maha_vs_logit.csv" || true
hb "DONE — E8 Mahalanobis baseline (maha_auc vs logit_auc_ref per layer/family)"
