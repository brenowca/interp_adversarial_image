#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=stat-package
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_stat-package/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_stat-package/logs/job-%j.err

# E4 — statistical-rigor package (nulls + gap CI). CPU-only; loads the full mlp_10
# z-latents (>login-node ~2GB budget, CLAUDE.md §6) so it runs on a compute node.
# Reporting-only over FROZEN artifacts: no re-attack, no SAE retrain, frozen
# evaluation.py/signals.py untouched. src is the editable install at SOURCE_SHA
# (tracked tree clean at HEAD; only CLUSTER_NOTES.md + untracked docs differ).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SRC=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=643dd6c1c368dfde7309555e9971564bcdd2c0c5
EXPDIR=$SRC/experiments/2026-07-21_stat-package
OUT=$EXPDIR/outputs

LAT0004=$SRC/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/latents
H2=$SRC/experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval
GAPCSV=$SRC/experiments/2026-07-02_gap-robustness/outputs/gap_robustness_summary.csv

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} source_sha=$SOURCE_SHA"
cd "$SRC"; source "$SRC/.venv/bin/activate"
git -C "$SRC" rev-parse HEAD
free -h | head -2

hb "run stat_package driver (b clean-vs-clean | c permutation | a gap CI)"
python "$EXPDIR/stat_package.py" \
  --clean-dir  "$LAT0004/clean" \
  --fgsm-dir   "$LAT0004/fgsm" \
  --benign-dir "$H2/latents/benign_gaussian_blur" \
  --benign-name benign_gaussian_blur \
  --gap-robustness-csv "$GAPCSV" \
  --h2-metrics "$H2/metrics.json" \
  --output "$OUT" \
  --n-splits 5 --n-boot 500 --n-perm 100 --n-repeats-cvc 10 --seed 0

hb "DONE — artifact: $OUT/stat_package.json"
