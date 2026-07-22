#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=decomp6-cpu
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_decomp-6layer/logs/decomp-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_decomp-6layer/logs/decomp-%j.err

# E2 stage DECOMP (CPU-only, NO gpu): x,z,x̂,r + scalar controls across 6 layers ×
# 5 families, grouped-CV. Reads the frozen artifacts gen.sh produced ($OUT/runs +
# $OUT/decomp_params.yaml); driver flushes decomposition_metrics.csv after every
# family task, so a walltime cut keeps completed tasks (gap-critical fgsm+benigns
# ordered first). ~3.2h expected (6.4 min/family-task × 30); 5h walltime.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_decomp-6layer
OUT=$EXPDIR/outputs
PARAMS=$OUT/decomp_params.yaml

hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
[ -f "$PARAMS" ] || { echo "FAIL: $PARAMS missing — run gen.sh (STAGE=gen) first"; exit 1; }
# pre-flight: every family under the assembled acts dir resolves to >=1 batch
ACTS=$OUT/runs/acts/activations
for d in "$ACTS"/*/; do
  [ "$(ls "$d"/batch_*.pt 2>/dev/null | wc -l)" -ge 1 ] || { echo "FAIL: empty $d"; exit 1; }
done
echo "  families:"; for d in "$ACTS"/*/; do
  echo "    $(basename "$d"): $(ls "$d"/batch_*.pt 2>/dev/null | wc -l) batches"; done

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

STAGE=decomp DRIVER="$EXPDIR/residual_decomposition.py" OUT="$OUT" \
  bash "$EXPDIR/run_pipeline.sh"

hb "DONE decomp.sh"
