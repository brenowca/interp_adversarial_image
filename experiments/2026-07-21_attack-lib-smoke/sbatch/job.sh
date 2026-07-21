#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=attack-lib-smoke
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_attack-lib-smoke/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_attack-lib-smoke/logs/job-%j.err

# End-to-end validation of the attack-plan library (units A-F) on a compute node with
# real memory (the login node is ~2GB, CLAUDE.md §6). CPU-only. Runs: full unit suite,
# the compute_displacement + emit_scores CLIs on frozen artifacts, and the keystone smoke.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SRC=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
EXPDIR=$SRC/experiments/2026-07-21_attack-lib-smoke
ACTS=$SRC/experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10
LAT=$SRC/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/latents
OUT=$EXPDIR/outputs
hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
cd "$SRC"; source "$SRC/.venv/bin/activate"
free -h | head -2

hb "1/4 full unit suite on the compute node"
python -m pytest tests/ -q --no-header 2>&1 | tail -4

hb "2/4 CLI: compute_displacement (clean vs fgsm @ mlp_10)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$ACTS/clean" --pert-dir "$ACTS/fgsm" --layer mlp_10 \
  --family fgsm --eps 0.004 --output "$OUT/displacement_fgsm.csv"
head -3 "$OUT/displacement_fgsm.csv"; echo "  rows: $(wc -l < "$OUT/displacement_fgsm.csv")"

hb "3/4 CLI: emit_scores (0004 z-latents clean/fgsm)"
python -m adv_interp.cli.emit_scores \
  --latents-dir "$LAT" --layer mlp_10 --rep z --eps 0.004 --output "$OUT/scores_z.csv"
head -3 "$OUT/scores_z.csv"; echo "  rows: $(wc -l < "$OUT/scores_z.csv")"

hb "4/4 keystone smoke (displacement + scores + collapse on real mlp_10 activations)"
python "$EXPDIR/smoke.py" "$ACTS" "$OUT"

hb "DONE — attack-lib smoke; results: $OUT/smoke_results.json"
