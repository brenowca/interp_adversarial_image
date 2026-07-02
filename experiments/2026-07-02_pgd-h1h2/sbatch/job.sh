#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=pgd-h1
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_pgd-h1h2/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_pgd-h1h2/logs/job-%j.err

# Fase 5.1a — PGD H1 (ε-sweep) under the corrected protocol, on the May head.
# Mirrors the FGSM corrected-rerun H1 sweep with ATTACK_FAMILY=pgd. ALSO measures
# PGD's per-image L2 at ε=0.004 (unknown vs FGSM 6.85) → decides whether H2 benigns
# need recalibration for PGD. H2 is a follow-up once the L2 is known.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=320b4f92d24b9024c05e5fd08e50e808b38b003d
export EXPDIR=$SOURCE_REPO/experiments/2026-07-02_pgd-h1h2
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp
export MAX_BATCHES=50
export N_SPLITS=5
export ATTACK_FAMILY=pgd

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

# ============================ H1 — PGD ε sweep ============================
hb "H1: magnitude_sweep (8 ε) ATTACK_FAMILY=pgd on MAY head"
RESULTS_DIR="$EXPDIR/outputs/h1_sweep" bash scripts/magnitude_sweep.sh

# ===================== PGD L2 at ε=0.004 (matched-L2 decision) =====================
hb "measure PGD per-image L2 at ε=0.004 (vs FGSM 6.85)"
python - <<'PY'
import glob, json, os
from pathlib import Path
import torch
base = Path(os.environ["EXPDIR"]) / "outputs/h1_sweep/0004/attacks/attacks"
def load(d):
    return [torch.load(f, weights_only=False, map_location="cpu")["images"].float()
            for f in sorted(glob.glob(str(Path(d)/"batch_*.pt")))]
clean, pgd = load(base/"clean"), load(base/"pgd")
l2=[]
for a,b in zip(pgd,clean): l2 += (a-b).flatten(1).norm(dim=1).tolist()
mean=sum(l2)/len(l2)
rep={"pgd_eps_0004_l2_mean": mean, "n": len(l2), "fgsm_ref_l2": 6.85,
     "ratio_to_fgsm": mean/6.85, "matched_to_fgsm_0004": abs(mean/6.85-1)<=0.20}
json.dump(rep, open(Path(os.environ["EXPDIR"])/"outputs/pgd_l2.json","w"), indent=2)
print(json.dumps(rep, indent=2))
PY

hb "H1 PGD ε-curve:"
column -t -s, "$EXPDIR/outputs/h1_sweep/magnitude_sweep_metrics.csv" || true
hb "DONE — PGD H1 sweep + L2 @ε=0.004"
