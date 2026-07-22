#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=e3-success-cond
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_success-conditioned/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_success-conditioned/logs/job-%j.err

# E3 (EXPERIMENT_PLAN_ATTACKS.md): attack success rates + success-conditioned
# detection AUC per FGSM ε. Reuses images + z-latents from the 2026-06-23
# corrected-rerun H1 sweep; one model-forward pass for per-example flips.
# Smoke (4 batches/side) runs first in the same job; set -e stops before the
# full pass if the smoke fails.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=8740fea3a5deacef99fed70a7db40ffdc4eb5b65
EXPDIR=$SOURCE_REPO/experiments/2026-07-21_success-conditioned
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

SWEEP_ROOT=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep
EPS_LIST="0002 0004 0008 0012"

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
export PYTHONPATH="$WORKTREE/src"

# Pre-flight: reuse artifacts present for every ε.
hb "pre-flight: sweep reuse artifacts"
for eps in $EPS_LIST; do
  for p in "$SWEEP_ROOT/$eps/attacks/attacks/clean" \
           "$SWEEP_ROOT/$eps/attacks/attacks/fgsm" \
           "$SWEEP_ROOT/$eps/sae/latents/clean" \
           "$SWEEP_ROOT/$eps/sae/latents/fgsm"; do
    [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
  done
done
echo "  all reuse artifacts present"

# ============================ Smoke (tiny) ============================
hb "SMOKE: eps=0004, 4 batches/side (128 imgs)"
python "$EXPDIR/driver.py" \
  --config config/base.yaml --model-config config/model/vit_b16.yaml \
  --sweep-root "$SWEEP_ROOT" --eps 0004 --max-batches 4 --min-n 5 \
  --out-dir "$EXPDIR/outputs/smoke"
hb "SMOKE passed"

# ============================ Full run ============================
hb "FULL: eps=$EPS_LIST, 50 batches/side (1600 imgs each)"
python "$EXPDIR/driver.py" \
  --config config/base.yaml --model-config config/model/vit_b16.yaml \
  --sweep-root "$SWEEP_ROOT" --eps $EPS_LIST --min-n 30 \
  --out-dir "$EXPDIR/outputs"

hb "Results:"
column -s, -t "$EXPDIR/outputs/success_conditioned.csv" || cat "$EXPDIR/outputs/success_conditioned.csv"
hb "DONE — E3 success-conditioned AUC"
