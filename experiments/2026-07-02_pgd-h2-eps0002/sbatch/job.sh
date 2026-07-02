#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=pgd-h2-0002
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_pgd-h2-eps0002/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_pgd-h2-eps0002/logs/job-%j.err

# Fase 5.1a — PGD H2 matched-L2 in the NON-SATURATED regime (PGD ε=0.002, AUC(z)≈0.83).
# Reuses the ε=0.002 clean-only SAE + clean/pgd/stego latents from the PGD H1 sweep
# (job 798796). Matched benigns @L2≈3.06 (noise/blur/dropout; jpeg excluded — its
# compression floor can't reach L2 3.06). Control benigns @20.5 (ctrl_*) reported.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=04ca944cbde2979c1871ff176674ac28b2015da3
EXPDIR=$SOURCE_REPO/experiments/2026-07-02_pgd-h2-eps0002
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

# ε=0.002 PGD artifacts reused from the H1 sweep (gitignored heavy → absolute path).
BASE002=$SOURCE_REPO/experiments/2026-07-02_pgd-h1h2/outputs/h1_sweep/0002
SAE002=$BASE002/sae/sae/sae.pt
LAT002=$BASE002/sae/latents          # clean/ pgd/ stego/
ATT002=$BASE002/attacks/attacks      # clean/ pgd/ stego/ images

export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp
export MAX_BATCHES=50
export N_SPLITS=5

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
mkdir -p "$WORKTREE/outputs/checkpoints"
ln -sfn "$SOURCE_REPO/outputs/checkpoints/vit_b16_cifar10.pt" "$WORKTREE/outputs/checkpoints/vit_b16_cifar10.pt"
ln -sfn "$SOURCE_REPO/data" "$WORKTREE/data"
cd "$WORKTREE"

hb "pre-flight: 0002 PGD reuse artifacts"
for p in "$SAE002" "$LAT002/clean" "$LAT002/pgd" "$LAT002/stego" \
         "$ATT002/clean" "$ATT002/pgd" "$ATT002/stego"; do
  [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
done
echo "  all 0002 PGD reuse artifacts present"

# ============================ PGD H2 matched-L2 ============================
hb "PGD H2: matched (L2≈3.06, 3 benigns) + control (L2≈20.5) + stego + ASR"
SAE_PT="$SAE002" MAIN_LATENTS="$LAT002" MAIN_ATTACKS="$ATT002" \
  ATTACK_FAMILY=pgd MATCHED_SUFFIX=l2_pgd0002 CONTROL_BENIGN=1 \
  BENIGN_TYPES="gaussian_noise gaussian_blur random_dropout" \
  RESULTS_DIR="$EXPDIR/outputs/h2_crossval" \
  bash scripts/cross_validation.sh

hb "PGD H2 gate + L2 + ASR:"
python -c "
import json
m = json.load(open('$EXPDIR/outputs/h2_crossval/metrics.json'))
print('gate:', json.dumps(m.get('gate', {}), indent=2))
print('matched_l2_ok:', m.get('matched_l2_ok'), ' clean_alignment_ok:', m.get('clean_alignment_ok'))
print('asr:', json.dumps(m.get('asr', {}), indent=2))
" || true
hb "DONE — PGD H2 (ε=0.002) on the May head"
