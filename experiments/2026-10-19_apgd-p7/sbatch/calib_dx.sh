#!/bin/bash
#SBATCH --partition=poti
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p7-calib
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.err

# JOURNAL_V3 P7 stage 2 (outcome-blind) — calibrate the 4 benign families to APGD-CE's
# mean ‖Δx‖ @ mlp_10 (arm Δx). Blur bounds widened a priori (kernel 21, σ ≤ 16); rules in
# README "Stage 2". Also reports classifier accuracy on each calibrated family. No detector.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] p7-calib: $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-19_apgd-p7
MODEL_CONFIG=config/model/vit_b16_6layer.yaml
CALIB_BATCHES=12
JOB=${SLURM_JOB_ID:-local}
WORKTREE=${SCRATCH:-/tmp}/worktree-p7c-$JOB
WORK=${SCRATCH:-/tmp}/p7-calib-$JOB
OUT=$EXPDIR/outputs/calib

hb "node=$(hostname) job=$JOB sha=$SOURCE_SHA"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap 'rm -rf "$WORK"; [ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
grep "^seed:" "$WORKTREE/config/base.yaml"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs" "$OUT"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

hb "STAGE 1: generate APGD-CE ε=0.004, seed 42, $CALIB_BATCHES batches"
python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attack-config config/attack/apgd_eps_0004.yaml --output "$WORK/atk_apgd" --max-batches "$CALIB_BATCHES" &
GEN=$!
while kill -0 $GEN 2>/dev/null; do sleep 60; hb "hb: generating, $(ls "$WORK/atk_apgd/attacks/apgd" 2>/dev/null | wc -l)/$CALIB_BATCHES"; done
wait $GEN

hb "STAGE 2: calibrate_dx (target = APGD; blur kernel 21, σ ≤ 16)"
python experiments/2026-07-22_h2-matched-dx/calibrate_dx.py \
  --clean-dir "$WORK/atk_apgd/attacks/clean" --fgsm-dir "$WORK/atk_apgd/attacks/apgd" \
  --target-label "APGD-CE ε=0.004" --max-batches "$CALIB_BATCHES" \
  --blur-kernel-size 21 --blur-sigma-max 16 \
  --out-dir "$OUT" --suffix dx_apgd --report "$OUT/dx_calibration.json" &
CAL=$!
while kill -0 $CAL 2>/dev/null; do sleep 120; hb "hb: calibrating"; done
wait $CAL

hb "STAGE 3: classifier accuracy on each calibrated family (384 calib images; no detector)"
python - "$WORK/atk_apgd/attacks/clean" "$OUT" "$MODEL_CONFIG" <<'PY'
import glob, json, sys
from pathlib import Path
import torch, yaml
from adv_interp.attacks.benign_perturbations import apply_benign_perturbation
from adv_interp.cli.generate_attacks import _renormalize, _unnormalize
from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model
clean_dir, out, mcfg = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
model = load_model(load_config("config/base.yaml", model=mcfg).model).eval()
dev = next(model.parameters()).device
files = [clean_dir / f"batch_{i}.pt" for i in range(12)]
rep = json.loads((out / "dx_calibration.json").read_text())
acc = {}
torch.manual_seed(42)
for fam in ["clean"] + list(rep["families"]):
    ok = n = 0
    cfg = None if fam == "clean" else yaml.safe_load(open(out / f"benign_{fam}_dx_apgd.yaml"))["perturbation_cfg"]
    for f in files:
        b = torch.load(f, map_location="cpu", weights_only=False)
        x = b["images"].float()
        if cfg is not None:
            x = _renormalize(apply_benign_perturbation(_unnormalize(x), fam, cfg))
        with torch.no_grad():
            ok += (model(x.to(dev)).argmax(1).cpu() == b["labels"]).sum().item()
        n += len(x)
    acc[fam] = ok / n
rep["classifier_acc_on_calib"] = acc
(out / "dx_calibration.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(acc, indent=2))
PY
hb "DONE"
