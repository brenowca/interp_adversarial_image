#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=corrected-rerun
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-23_corrected-rerun/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-23_corrected-rerun/logs/job-%j.err

# H1 (ε-sweep) + H2 (matched-L2 cross-validation) re-derived under the CORRECTED
# detection protocol (grouped-CV per-family, standardized, converged logistic,
# isolated H2 gate; honest --target-layer), on the canonical MAY head.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=6323d1db55bdbb419c18ad67c9c581d6c0410e29
EXPDIR=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

# Corrected-protocol knobs (consumed by the rewired scripts)
export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp   # de-facto canonical layer
export MAX_BATCHES=50                                      # 1600 imgs/variant (safe floor)
export N_SPLITS=5                                          # grouped k-fold

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize the CORRECTED code at the recorded SHA ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# --- venv ---
hb "activate venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

# --- Make NFS-only assets visible from the ephemeral worktree (gitignored, so
#     absent in the checkout): the May head ckpt and the CIFAR-10 data. ---
mkdir -p "$WORKTREE/outputs/checkpoints"
ln -sfn "$SOURCE_REPO/outputs/checkpoints/vit_b16_cifar10.pt" "$WORKTREE/outputs/checkpoints/vit_b16_cifar10.pt"
ln -sfn "$SOURCE_REPO/data" "$WORKTREE/data"

cd "$WORKTREE"

# --- Pre-flight: confirm the MAY head loads (val_acc 0.952) and the layer hooks ---
hb "pre-flight: load_model + head"
python -c "
from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model
cfg = load_config('config/base.yaml', model='config/model/vit_b16.yaml')
m = load_model(cfg.model)
print('  head loaded OK; target_layers =', cfg.model.target_layers)
"

# ============================ H1 — ε sweep ============================
# magnitude_sweep.sh: per-ε FGSM -> collect -> clean-only SAE (--target-layer)
# -> grouped-CV per-family eval. Writes the ε curve CSV.
hb "H1: magnitude_sweep (8 ε) on MAY head"
RESULTS_DIR="$EXPDIR/outputs/h1_sweep" bash scripts/magnitude_sweep.sh

# ============================ H2 — matched-L2 ========================
# Reuse the ε=0.012 run's clean-only SAE + clean/fgsm latents; generate the 4
# benign families, encode through the SAME SAE, isolated grouped-CV + H2 gate.
SAE012="$EXPDIR/outputs/h1_sweep/0012/sae/sae/sae.pt"
LAT012="$EXPDIR/outputs/h1_sweep/0012/sae/latents"
ATT012="$EXPDIR/outputs/h1_sweep/0012/attacks/attacks"   # clean/ + fgsm/ images (for L2 + guard)
hb "H2: cross_validation (4 benigns) reusing ε=0.012 SAE"
ls -d "$LAT012/clean" "$LAT012/fgsm" "$ATT012/clean" "$ATT012/fgsm" >/dev/null \
  || { echo "FAIL: ε=0.012 latents/attacks missing"; exit 1; }
SAE_PT="$SAE012" MAIN_LATENTS="$LAT012" MAIN_ATTACKS="$ATT012" \
  RESULTS_DIR="$EXPDIR/outputs/h2_crossval" \
  bash scripts/cross_validation.sh

# ============================ Summary ================================
hb "H1 ε-curve:"
column -t -s, "$EXPDIR/outputs/h1_sweep/magnitude_sweep_metrics.csv" || true
echo
hb "H2 gate:"
python -c "import json;print(json.dumps(json.load(open('$EXPDIR/outputs/h2_crossval/metrics.json'))['gate'], indent=2))" || true
hb "DONE — corrected H1/H2 on the May head"
