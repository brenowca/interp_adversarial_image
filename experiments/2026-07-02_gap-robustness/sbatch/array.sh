#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=gap-robust
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_gap-robustness/logs/cell-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_gap-robustness/logs/cell-%A_%a.err

# Fase 5.3 — gap-robustness grid. Array over (ε × seed): 2 ε {0.002,0.004} × 5 seeds
# {42..46} = 10 cells. Each cell (run_cell.sh) measures the x-vs-z gap at mlp_0/6/10.
# Generous walltime (3h/cell) + per-cell CSV so a cell dying never loses the others.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

# --- cell = (ε, seed) from the array index ---
EPS_LABELS=(0002 0004)
SEEDS=(42 43 44 45 46)
EI=$(( SLURM_ARRAY_TASK_ID / 5 )); SI=$(( SLURM_ARRAY_TASK_ID % 5 ))
EPS_LABEL=${EPS_LABELS[$EI]}; SEED=${SEEDS[$SI]}
if [[ "${EPS_LABEL}" == "0002" ]]; then
  MATCHED_SUFFIX=l2_fgsm0002
  BENIGN_TYPES="gaussian_noise gaussian_blur random_dropout"   # jpeg excluded: L2 floor > 3.43
else
  MATCHED_SUFFIX=l2_0004
  BENIGN_TYPES="gaussian_noise gaussian_blur jpeg_compression random_dropout"
fi

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=b6d8aca4e72eb6e0a870d29792e8e59188a2934a
EXPDIR=$SOURCE_REPO/experiments/2026-07-02_gap-robustness
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}

hb "node=$(hostname) task=$SLURM_ARRAY_TASK_ID ε=${EPS_LABEL} seed=${SEED} benigns=[${BENIGN_TYPES}]"
nvidia-smi --query-gpu=name,memory.total --format=csv

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# per-cell seed override (input, not code) — mirrors the D3.b multiseed convention.
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"
grep "^seed:" "$WORKTREE/config/base.yaml"

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

EPS_LABEL="${EPS_LABEL}" SEED="${SEED}" MATCHED_SUFFIX="${MATCHED_SUFFIX}" \
  BENIGN_TYPES="${BENIGN_TYPES}" MODEL_CONFIG="config/model/vit_b16_l0_6_10.yaml" \
  MAX_BATCHES="${MAX_BATCHES:-50}" DRIVER="$EXPDIR/residual_decomposition.py" \
  CELLS_DIR="$EXPDIR/outputs/cells" \
  CELL_OUT="$EXPDIR/outputs/runs/cell_${EPS_LABEL}_seed${SEED}" \
  bash "$EXPDIR/run_cell.sh"

hb "DONE cell ε=${EPS_LABEL} seed=${SEED}"
