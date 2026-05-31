#!/bin/bash
#SBATCH --partition=tupi,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --job-name=mlp-det-mlp11
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_mlp-detector-mlp11/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_mlp-detector-mlp11/logs/job-%j.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Convention paths ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=19190fa4570fc984502b4e18ac0c1a9e4edec135
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_mlp-detector-mlp11
UPSTREAM_LATENTS=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep/outputs/runs/sae_mlp11/latents
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize code at recorded SHA in isolated worktree ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- Activate venv ---
hb "activate venv: $SOURCE_REPO/.venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
python -c "import torch; print('  CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"

# --- Sanity: upstream latents exist ---
hb "upstream latents: $UPSTREAM_LATENTS"
ls -d "$UPSTREAM_LATENTS"/{clean,fgsm,stego} || { echo "FAIL: upstream latents missing"; exit 1; }

cd "$WORKTREE"
mkdir -p "$EXPDIR/outputs/runs"

# --- Stage 4: train MLP detector ---
hb "stage 4: train_detector --detector-type mlp (hidden_dim=256)"
python -m adv_interp.cli.train_detector \
  --config config/base.yaml \
  --latents-dir "$UPSTREAM_LATENTS" \
  --output "$EXPDIR/outputs/runs/detector_mlp" \
  --detector-type mlp \
  --clean-substrings clean

# --- Stage 5: evaluate MLP detector ---
hb "stage 5: evaluate_detector --detector-type mlp"
python -m adv_interp.cli.evaluate_detector \
  --config config/base.yaml \
  --latents "$UPSTREAM_LATENTS" \
  --detector "$EXPDIR/outputs/runs/detector_mlp/detector.pt" \
  --detector-type mlp \
  --output "$EXPDIR/outputs/runs/eval_mlp" \
  --clean-substrings clean

# --- Summary ---
hb "metrics:"
cat "$EXPDIR/outputs/runs/eval_mlp/metrics.json"
echo
hb "compare with linear baseline (AUC=0.5468 in 2026-05-28_fgsm-layersweep/outputs/runs/eval_mlp11/metrics.json)"

hb "DONE"
