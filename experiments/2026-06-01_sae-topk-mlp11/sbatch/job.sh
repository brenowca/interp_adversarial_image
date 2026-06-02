#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --job-name=sae-topk-mlp11
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_sae-topk-mlp11/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_sae-topk-mlp11/logs/job-%j.err

set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

# --- Convention paths ---
SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=301af409a630f04d5525110dbf06a432c6578973
EXPDIR=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-01_sae-topk-mlp11
UPSTREAM_ACTIVATIONS=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-05-28_fgsm-layersweep/outputs/runs/activations_mlp11/activations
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

# --- Sanity: upstream activations exist ---
hb "upstream activations: $UPSTREAM_ACTIVATIONS"
ls -d "$UPSTREAM_ACTIVATIONS"/{clean,fgsm,stego} || { echo "FAIL: upstream activations missing"; exit 1; }

# --- Sanity: verify the TopK SAE class is callable at the recorded SHA ---
hb "pre-flight: TopK SAE callable from worktree code"
cd "$WORKTREE"
python -c "
from adv_interp.sae.autoencoder import TopKSparseAutoencoder
m = TopKSparseAutoencoder(input_dim=768, latent_dim=1024, k=128)
print('  TopKSparseAutoencoder OK; k=', m.k, '; params=', sum(p.numel() for p in m.parameters()))
"

mkdir -p "$EXPDIR/outputs/runs"

# --- Stage 3: train TopK SAE on upstream mlp_11 activations ---
hb "stage 3: train_sae (TopK k=128) on mlp_11 activations"
python -m adv_interp.cli.train_sae \
  --config config/base.yaml \
  --sae-config config/sae/topk.yaml \
  --activations-dir "$UPSTREAM_ACTIVATIONS" \
  --output "$EXPDIR/outputs/runs/sae_topk" \
  --save-latents

# --- Stage 4: train logistic detector on TopK latents ---
hb "stage 4: train_detector (logistic) on TopK latents"
python -m adv_interp.cli.train_detector \
  --config config/base.yaml \
  --latents-dir "$EXPDIR/outputs/runs/sae_topk/latents" \
  --output "$EXPDIR/outputs/runs/detector_topk" \
  --detector-type logistic \
  --clean-substrings clean

# --- Stage 5: evaluate ---
hb "stage 5: evaluate_detector"
python -m adv_interp.cli.evaluate_detector \
  --config config/base.yaml \
  --latents "$EXPDIR/outputs/runs/sae_topk/latents" \
  --detector "$EXPDIR/outputs/runs/detector_topk/detector.pt" \
  --detector-type logistic \
  --output "$EXPDIR/outputs/runs/eval_topk" \
  --clean-substrings clean

# --- Summary ---
hb "metrics:"
cat "$EXPDIR/outputs/runs/eval_topk/metrics.json"
echo
hb "vanilla baseline (mlp_11, same upstream activations): AUC=0.5468 (from fgsm-layersweep/eval_mlp11/metrics.json)"
hb "DONE"
