#!/bin/bash
#SBATCH --partition=poti
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p8-seed
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-27_p8-adaptive/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-27_p8-adaptive/logs/job-%j.err

# JOURNAL_V3 P8 (frozen 2026-10-27 + amendment) — one seed: fold probes from the P7 reps
# (CPU), then the adaptive APGD for cell x and cell z at ε = $EPS (GPU), then — for the
# pilot — sanity only. RTX 4070 (poti) = the GPU model of every P7 seed, so the clean
# features recomputed in the attack reproduce the P7 reps.
# Env: SOURCE_SHA (required), SEED (42), EPS (0.004), MAX_BATCHES (50), STAGE (pilot|runs|smoke)
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] p8 seed=${SEED:-?}: $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-27_p8-adaptive
P7=$SOURCE_REPO/experiments/2026-10-19_apgd-p7
SEED=${SEED:-42}
EPS=${EPS:-0.004}
MAX_BATCHES=${MAX_BATCHES:-50}
STAGE=${STAGE:-pilot}
[ "$MAX_BATCHES" = 50 ] || STAGE=smoke
OUT=$EXPDIR/outputs/$STAGE/seed$SEED
MODEL_CONFIG=config/model/vit_b16_6layer.yaml
REPS=$P7/outputs/runs/seed$SEED/arm_L2/reps_mlp_10.pt
SAE=$SOURCE_REPO/experiments/2026-07-23_h2-matched-dx-multiseed/outputs/runs/seed$SEED/work/sae_mlp_10/sae/sae.pt
[ "$SEED" = 42 ] && SAE=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs/runs/sae_mlp_10/sae/sae.pt
WORKTREE=${SCRATCH:-/tmp}/worktree-p8-${SLURM_JOB_ID:-local}

hb "node=$(hostname) sha=$SOURCE_SHA eps=$EPS max_batches=$MAX_BATCHES out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for p in "$REPS" "$SAE" "$P7/outputs/detect/p7_auc.csv"; do [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }; done
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs" "$OUT"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"
E=experiments/2026-10-27_p8-adaptive

hb "STAGE 1: fold probes from P7 reps (CPU)"
python $E/p8_probes.py --seed "$SEED" --reps "$REPS" --p7-auc "$P7/outputs/detect/p7_auc.csv" --out "$OUT/probes"

for CELL in x z; do
  hb "STAGE 2[$CELL]: adaptive APGD ε=$EPS, λ 0.1→1→10 sequential"
  python $E/p8_attack.py --config config/base.yaml --model-config "$MODEL_CONFIG" --seed "$SEED" \
    --cell "$CELL" --eps "$EPS" --probes-dir "$OUT/probes" --sae "$SAE" \
    --max-batches "$MAX_BATCHES" --out "$OUT/cell_${CELL}_eps${EPS}"
done

if [ "$STAGE" != runs ]; then
  hb "STAGE 3: sanity only (no outcome column read)"
  python $E/p8_pilot_summary.py --run-dir "$OUT" --reps "$REPS" --eps "$EPS"
fi
hb "DONE"
