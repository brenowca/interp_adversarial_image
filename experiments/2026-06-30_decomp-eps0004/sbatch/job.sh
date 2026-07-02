#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=decomp-eps0004
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-30_decomp-eps0004/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-30_decomp-eps0004/logs/job-%j.err

# x-vs-z decomposition at FGSM ε=0.004, layer mlp_10. CPU-only, read-only over FROZEN
# activations (no model, no GPU, no re-attack, no SAE re-train). Runs from the source
# repo working tree (clean HEAD recorded in .experiment-meta.json).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
EXPDIR=$SOURCE_REPO/experiments/2026-06-30_decomp-eps0004
B004=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/activations/activations
V2=$SOURCE_REPO/experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval
ACTS=$EXPDIR/outputs/acts_mlp10

hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
cd "$SOURCE_REPO"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

# --- Assemble the activations dir: clean + fgsm + stego (ε=0.004 run) + matched
#     benigns (benign_*, IN the gap) + control benigns (ctrl_*, reported). ---
hb "assemble activations dir (symlinks to frozen activations)"
rm -rf "$ACTS"; mkdir -p "$ACTS"
ln -sfn "$B004/clean" "$ACTS/clean"
ln -sfn "$B004/fgsm"  "$ACTS/fgsm"
ln -sfn "$B004/stego" "$ACTS/stego"
for t in gaussian_noise gaussian_blur jpeg_compression random_dropout; do
  ln -sfn "$V2/matched/$t/activations/activations/benign_$t" "$ACTS/benign_$t"
  ln -sfn "$V2/control/$t/activations/activations/benign_$t" "$ACTS/ctrl_$t"
done
echo "  families:"; for d in "$ACTS"/*/; do
  echo "    $(basename "$d"): $(ls "$d"/batch_*.pt 2>/dev/null | wc -l) batches"; done

# --- pre-flight: every family must resolve to ≥1 batch ---
for d in "$ACTS"/*/; do
  [ "$(ls "$d"/batch_*.pt 2>/dev/null | wc -l)" -ge 1 ] || { echo "FAIL: empty $d"; exit 1; }
done

hb "run residual_decomposition.py (mlp_10, ε=0.004)"
python "$EXPDIR/residual_decomposition.py" \
  --params "$EXPDIR/params.yaml" --out "$EXPDIR/outputs"

hb "decomposition_metrics.csv (x vs z and the rest):"
column -t -s, "$EXPDIR/outputs/decomposition_metrics.csv" || true
hb "DONE — x-vs-z decomposition @ε=0.004 (gap per representation in the log above)"
