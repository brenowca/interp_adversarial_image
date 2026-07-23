#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=jpeg-dx
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-23_jpeg-matched-l2-dx/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-23_jpeg-matched-l2-dx/logs/job-%j.err

# jpeg-matched-l2-dx: per-image ‖Δx‖ for benign_jpeg_compression (matched-L2, ε=0.004)
# + stego (perturbation control) @ mlp_10 (canonical) and mlp_11 (secondary), from
# FROZEN activations — nothing regenerated. CPU-only (tensor loading; like the
# 2026-07-21 attack-lib smoke). Closes the paper's fig_amplification jpeg caveat.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=dbd9072d1a55112bb9fbca3bc21235935c719c9f
EXPDIR=$SOURCE_REPO/experiments/2026-07-23_jpeg-matched-l2-dx
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}
OUT=$EXPDIR/outputs

# Frozen reuse artifacts (gitignored heavy → absolute paths; see params.yaml reuse:)
ACTS10=$SOURCE_REPO/experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10
JPEG29=$SOURCE_REPO/experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/matched/jpeg_compression
BASE23=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004

export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp   # canonical layer (explicit)
export MAX_BATCHES=50                                      # 1600 imgs/family

hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
free -h | head -2

# --- Materialize the code at the recorded SHA ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

hb "activate venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
cd "$WORKTREE"

hb "pre-flight: frozen reuse artifacts"
for p in "$ACTS10/clean" "$ACTS10/benign_jpeg_compression" "$ACTS10/stego" \
         "$JPEG29/activations/activations/clean" \
         "$JPEG29/activations/activations/benign_jpeg_compression" \
         "$JPEG29/attacks/attacks/clean" "$JPEG29/attacks/attacks/benign_jpeg_compression" \
         "$BASE23/activations/activations/clean" "$BASE23/activations/activations/stego" \
         "$BASE23/attacks/attacks/clean" "$BASE23/attacks/attacks/stego" \
         "$BASE23/attacks/attacks/fgsm"; do
  [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
done
echo "  all reuse artifacts present"
mkdir -p "$OUT"

hb "1/5 dx: benign_jpeg_compression @ mlp_10 (canonical — same base as smoke refs)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$ACTS10/clean" --pert-dir "$ACTS10/benign_jpeg_compression" \
  --layer mlp_10 --family benign_jpeg_compression --eps 0.004 \
  --output "$OUT/displacement_jpeg_mlp_10.csv"

hb "2/5 dx: stego @ mlp_10 (perturbation control, NOT matched-L2)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$ACTS10/clean" --pert-dir "$ACTS10/stego" \
  --layer mlp_10 --family stego \
  --output "$OUT/displacement_stego_mlp_10.csv"

hb "3/5 dx: benign_jpeg_compression @ mlp_11 (secondary; 06-29 run, co-located clean)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$JPEG29/activations/activations/clean" \
  --pert-dir "$JPEG29/activations/activations/benign_jpeg_compression" \
  --layer mlp_11 --family benign_jpeg_compression --eps 0.004 \
  --output "$OUT/displacement_jpeg_mlp_11.csv"

hb "4/5 dx: stego @ mlp_11 (secondary; 06-23 run, co-located clean)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$BASE23/activations/activations/clean" \
  --pert-dir "$BASE23/activations/activations/stego" \
  --layer mlp_11 --family stego \
  --output "$OUT/displacement_stego_mlp_11.csv"

hb "5/5 sanity checks (input-L2 vs l2_report, clean alignment, labels) + summary"
python "$EXPDIR/summarize.py" "$EXPDIR" "$ACTS10" "$JPEG29" "$BASE23"

hb "DONE — outputs: $OUT/displacement_summary.json"
