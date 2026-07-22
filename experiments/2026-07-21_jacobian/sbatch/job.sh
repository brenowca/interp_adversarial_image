#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=e12-jacobian
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_jacobian/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_jacobian/logs/job-%j.err

# E12 — j-space Jacobian decomposition. FIRST real-data run of compute_jacobian.py.
# Stage layout (E12b isolated so its failure cannot kill E12a's metrics.json):
#   1. smoke_e12a  (32 pairs,  E12b off)  — CLI path sanity
#   2. e12a_full   (1600 pairs, E12b off) — canonical projection-ablation, J = W exact
#   3. e12b_tiny   (8 images)             — fragile differentiable forward; NON-FATAL
#   4. e12b_64     (64 images)            — only if stage 3 exits 0
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=8740fea3a5deacef99fed70a7db40ffdc4eb5b65
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_jacobian
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

# Reused attack images (ε=0.004; paired clean/fgsm, same source order).
ATT004=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/attacks/attacks

TARGET_LAYER=encoder.layers.encoder_layer_10.mlp

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize the code at the recorded SHA ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

hb "activate venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

# NFS-only assets visible from the ephemeral worktree (gitignored).
mkdir -p "$WORKTREE/outputs/checkpoints"
ln -sfn "$SOURCE_REPO/outputs/checkpoints/vit_b16_cifar10.pt" "$WORKTREE/outputs/checkpoints/vit_b16_cifar10.pt"
ln -sfn "$SOURCE_REPO/data" "$WORKTREE/data"
cd "$WORKTREE"

hb "pre-flight: reused attack images"
for p in "$ATT004/clean" "$ATT004/fgsm"; do
  [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
done
echo "  clean batches: $(ls "$ATT004/clean" | wc -l)  fgsm batches: $(ls "$ATT004/fgsm" | wc -l)"

run_e12() {  # run_e12 <outdir> <max_batches> <e12b_max_images>
  python -m adv_interp.cli.compute_jacobian \
    --config config/base.yaml \
    --model-config config/model/vit_b16.yaml \
    --attacks-dir "$ATT004" \
    --variant fgsm \
    --target-layer "$TARGET_LAYER" \
    --max-batches "$2" \
    --e12b-max-images "$3" \
    --output "$EXPDIR/outputs/$1"
}

# ===== Stage 1: E12a smoke (32 pairs) =====
hb "stage 1/4: smoke_e12a (max_batches=1, E12b off)"
run_e12 smoke_e12a 1 0
hb "smoke_e12a metrics:"
python -c "import json; print(json.dumps(json.load(open('$EXPDIR/outputs/smoke_e12a/jacobian_metrics.json')), indent=2))"

# ===== Stage 2: E12a full (1600 pairs — canonical n) =====
hb "stage 2/4: e12a_full (max_batches=50, E12b off)"
run_e12 e12a_full 50 0
hb "e12a_full metrics:"
python -c "import json; print(json.dumps(json.load(open('$EXPDIR/outputs/e12a_full/jacobian_metrics.json')), indent=2))"

# ===== Stage 3: E12b tiny — fragile, NON-FATAL =====
hb "stage 3/4: e12b_tiny (8 images, differentiable forward @ $TARGET_LAYER)"
set +e
run_e12 e12b_tiny 1 8
E12B_RC=$?
set -e
echo "e12b_tiny exit code: $E12B_RC"

# ===== Stage 4: E12b at 64 images — only if tiny validated =====
if [ "$E12B_RC" -eq 0 ]; then
  hb "stage 4/4: e12b_64 (64 images)"
  set +e
  run_e12 e12b_64 2 64
  E12B64_RC=$?
  set -e
  echo "e12b_64 exit code: $E12B64_RC"
  [ "$E12B64_RC" -eq 0 ] && python -c "import json; print(json.dumps(json.load(open('$EXPDIR/outputs/e12b_64/jacobian_metrics.json')), indent=2))"
else
  hb "stage 4/4 SKIPPED — e12b_tiny failed (rc=$E12B_RC); traceback is in job-$SLURM_JOB_ID.err / e12b_tiny log"
fi

hb "DONE — E12 (E12b rc=$E12B_RC)"
