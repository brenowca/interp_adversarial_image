#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=h2-v2-eps0004
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-29_h2-v2-eps0004/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-06-29_h2-v2-eps0004/logs/job-%j.err

# H2-v2: matched-L2 cross-validation in the NON-SATURATED regime (FGSM ε=0.004).
# Reuses the ε=0.004 clean-only SAE + clean/fgsm/stego latents from the corrected
# rerun (job 797211). Generates MATCHED benigns (L2≈6.85 → H2 gate) AND CONTROL
# benigns (L2≈20.5 → reported, ctrl_*), reuses stego (reported), and emits
# ASR/accuracy for fgsm and stego. Single isolated grouped-CV + H2 gate.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=c136251fd12b756e6ddbaf4fb569b324e93cb576
EXPDIR=$SOURCE_REPO/experiments/2026-06-29_h2-v2-eps0004
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

# ε=0.004 artifacts reused from the corrected rerun (gitignored heavy → live under
# the source repo, absent from the SHA checkout; referenced by absolute path).
BASE004=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004
SAE004=$BASE004/sae/sae/sae.pt
LAT004=$BASE004/sae/latents          # clean/ fgsm/ stego/
ATT004=$BASE004/attacks/attacks      # clean/ fgsm/ stego/ images (L2 + ASR + guard)

export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp   # same layer as the 0004 SAE
export MAX_BATCHES=50                                      # 1600 imgs/variant (safe floor)
export N_SPLITS=5

hb "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --- Materialize the code at the recorded SHA ---
hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

hb "activate venv"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

# Make NFS-only assets visible from the ephemeral worktree (gitignored).
mkdir -p "$WORKTREE/outputs/checkpoints"
ln -sfn "$SOURCE_REPO/outputs/checkpoints/vit_b16_cifar10.pt" "$WORKTREE/outputs/checkpoints/vit_b16_cifar10.pt"
ln -sfn "$SOURCE_REPO/data" "$WORKTREE/data"
cd "$WORKTREE"

# Pre-flight: 0004 artifacts present.
hb "pre-flight: 0004 reuse artifacts"
for p in "$SAE004" "$LAT004/clean" "$LAT004/fgsm" "$LAT004/stego" \
         "$ATT004/clean" "$ATT004/fgsm" "$ATT004/stego"; do
  [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
done
echo "  all 0004 reuse artifacts present"

# ============================ H2-v2 cross-validation ============================
hb "H2-v2: matched (L2≈6.85) + control (L2≈20.5) benigns + stego + ASR"
SAE_PT="$SAE004" MAIN_LATENTS="$LAT004" MAIN_ATTACKS="$ATT004" \
  MATCHED_SUFFIX=l2_0004 CONTROL_BENIGN=1 \
  RESULTS_DIR="$EXPDIR/outputs/h2_crossval" \
  bash scripts/cross_validation.sh

# ============================ Summary ============================
hb "H2-v2 gate + L2 control + ASR:"
python -c "
import json
m = json.load(open('$EXPDIR/outputs/h2_crossval/metrics.json'))
print('gate:', json.dumps(m.get('gate', {}), indent=2))
print('matched_l2_ok:', m.get('matched_l2_ok'), ' clean_alignment_ok:', m.get('clean_alignment_ok'))
print('asr:', json.dumps(m.get('asr', {}), indent=2))
" || true
hb "DONE — H2-v2 (ε=0.004) on the May head"
