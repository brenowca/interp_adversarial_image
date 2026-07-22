#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=cw-attack
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_cw-attack/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_cw-attack/logs/job-%j.err

# E7 — Carlini-Wagner L2 minimal-norm attack (EXPERIMENT_PLAN_ATTACKS.md §E7).
# CW is the *successful* low-input-norm adversarial anchor that replaces stego in
# the design matrix. On the same 1600 CIFAR source images (MAX_BATCHES=50) at the
# canonical layer mlp_10, this job:
#   1. generates CW attack images (NORMALIZED, like fgsm/pgd)  [SLOW — 50 iters]
#   2. collects mlp_10/mlp_11 activations for clean/cw/stego
#   3. compute_asr for cw  (success rate + accuracy)
#   4. encode latents through the REUSED clean-only ε=0.004 SAE (no retrain)
#   5. evaluate_detector grouped-CV clean-vs-cw (and clean-vs-stego) → detection AUC
#   6. compute_displacement clean-vs-cw ‖Δx‖ at mlp_10  (the thesis variable)
#   7. measure realized per-image input-L2 (normalized + pixel space)
#
# Controlled by env: MAX_BATCHES (smoke=3 / full=50), RUN_TAG (smoke / full).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }
hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=643dd6c1c368dfde7309555e9971564bcdd2c0c5
export EXPDIR=$SOURCE_REPO/experiments/2026-07-21_cw-attack
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}

export TARGET_LAYER=encoder.layers.encoder_layer_10.mlp   # canonical layer (SAE was trained here)
export MAX_BATCHES=${MAX_BATCHES:-50}                      # 50 → 1600 imgs/variant (safe floor)
export N_SPLITS=${N_SPLITS:-5}
RUN_TAG=${RUN_TAG:-full}
export OUT="$EXPDIR/outputs/$RUN_TAG"

BASE_CONFIG=config/base.yaml
MODEL_CONFIG=config/model/vit_b16.yaml                     # hooks mlp_10 + mlp_11 (SAE uses mlp_10)
ATTACK_CONFIG=config/attack/cw.yaml

# Reused clean-only ε=0.004 SAE (trained on mlp_10 clean activations; encode-only here).
SAE004=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt

hb "node=$(hostname) job=$SLURM_JOB_ID  RUN_TAG=$RUN_TAG  MAX_BATCHES=$MAX_BATCHES"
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

mkdir -p "$OUT"
[ -f "$SAE004" ] || { echo "FAIL: missing reused SAE $SAE004"; exit 1; }

# ============================ 1. Generate CW attacks ============================
hb "1. generate_attacks: CW-L2 (steps=50) — the slow stage (~20-40 min @ full)"
python -m adv_interp.cli.generate_attacks \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attack-config "$ATTACK_CONFIG" \
  --output "$OUT/gen" --max-batches "$MAX_BATCHES"

# ============================ 2. Collect activations ============================
hb "2. collect_activations: clean/cw/stego at mlp_10 + mlp_11"
python -m adv_interp.cli.collect_activations \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --output "$OUT/act"

# ============================ 3. ASR (success rate) ============================
hb "3. compute_asr: cw (expect attack_accuracy to drop hard; ASR high)"
python -m adv_interp.cli.compute_asr \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --attack-name cw --clean-name clean \
  --output "$OUT/asr_cw.json"

# ============================ 4. Encode latents (reused SAE) ============================
hb "4. encode_latents: clean/cw/stego through reused clean-only ε=0.004 SAE"
python -m adv_interp.cli.encode_latents \
  --activations-dir "$OUT/act/activations" \
  --sae "$SAE004" --target-layer "$TARGET_LAYER" \
  --output "$OUT/lat"

# ============================ 5. Detection AUC (grouped-CV) ============================
hb "5. evaluate_detector: grouped-CV clean-vs-cw (+ clean-vs-stego)"
python -m adv_interp.cli.evaluate_detector \
  --latents-dir "$OUT/lat/latents" --output "$OUT/eval" --n-splits "$N_SPLITS"

# ============================ 6. Activation displacement ‖Δx‖ ============================
hb "6. compute_displacement: clean-vs-cw ‖Δx‖ at mlp_10 (the thesis variable)"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$OUT/act/activations/clean" \
  --pert-dir "$OUT/act/activations/cw" \
  --layer mlp_10 --family cw \
  --output "$OUT/displacement_cw_mlp10.csv"

# ============================ 7. Realized input-L2 + summaries ============================
hb "7. realized input-L2 (normalized + pixel space) and displacement summary"
python - <<'PY'
import glob, json, os, csv, statistics
from pathlib import Path
import torch

OUT = Path(os.environ["OUT"])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)

def load(d):
    return [torch.load(f, weights_only=False, map_location="cpu")["images"].float()
            for f in sorted(glob.glob(str(Path(d) / "batch_*.pt")))]

clean = load(OUT / "gen/attacks/clean")
cw    = load(OUT / "gen/attacks/cw")

norm_l2, pix_l2 = [], []
for c, a in zip(clean, cw):
    norm_l2 += (a - c).flatten(1).norm(dim=1).tolist()
    c01 = (c * STD + MEAN).clamp(0, 1)
    a01 = (a * STD + MEAN).clamp(0, 1)
    pix_l2 += (a01 - c01).flatten(1).norm(dim=1).tolist()

rep = {
    "n": len(norm_l2),
    "input_l2_normalized_space": {  # comparable to FGSM/PGD pgd_l2.json (FGSM ε=0.004 ≈ 6.85)
        "mean": statistics.mean(norm_l2), "std": statistics.pstdev(norm_l2),
        "min": min(norm_l2), "max": max(norm_l2),
    },
    "input_l2_pixel_space": {       # CW's own objective space ([0,1] pixels)
        "mean": statistics.mean(pix_l2), "std": statistics.pstdev(pix_l2),
        "min": min(pix_l2), "max": max(pix_l2),
    },
    "fgsm_ref_normalized_l2_eps0004": 6.85,
    "ratio_norm_to_fgsm_0004": statistics.mean(norm_l2) / 6.85,
}
json.dump(rep, open(OUT / "cw_input_l2.json", "w"), indent=2)
print("input-L2:", json.dumps(rep, indent=2))

# Displacement summary from the CSV compute_displacement wrote.
rows = list(csv.DictReader(open(OUT / "displacement_cw_mlp10.csv")))
dx = [float(r["dx_norm"]) for r in rows]
xc = [float(r["x_clean_norm"]) for r in rows]
dsum = {
    "layer": "mlp_10", "family": "cw", "n": len(dx),
    "dx_norm_mean": statistics.mean(dx), "dx_norm_std": statistics.pstdev(dx),
    "dx_norm_min": min(dx), "dx_norm_max": max(dx),
    "x_clean_norm_mean": statistics.mean(xc),
    "fgsm_eps0004_dx_ref": 2.0,   # measured earlier (per task brief) — for design-matrix placement
    "benign_dx_range_ref": [0.19, 0.59],
}
json.dump(dsum, open(OUT / "displacement_summary.json", "w"), indent=2)
print("displacement:", json.dumps(dsum, indent=2))
PY

# ============================ Summary ============================
hb "SUMMARY (all numbers from files under $OUT)"
python - <<'PY'
import json, os
from pathlib import Path
OUT = Path(os.environ["OUT"])
asr  = json.load(open(OUT / "asr_cw.json"))
ev   = json.load(open(OUT / "eval/metrics.json"))
l2   = json.load(open(OUT / "cw_input_l2.json"))
dsp  = json.load(open(OUT / "displacement_summary.json"))
cw   = ev["per_family"].get("cw", {})
print("CW ASR        : clean_acc=%.3f attack_acc=%.3f ASR=%.3f (n_attack=%d)"
      % (asr["clean_accuracy"], asr["attack_accuracy"], asr["attack_success_rate"], asr["n_attack"]))
print("CW detect AUC : roc_auc=%.4f±%.4f pr_auc=%.4f (SAE-z, mlp_10, grouped-CV)"
      % (cw.get("roc_auc_mean", float('nan')), cw.get("roc_auc_std", float('nan')),
         cw.get("pr_auc_mean", float('nan'))))
if "stego" in ev["per_family"]:
    st = ev["per_family"]["stego"]
    print("stego AUC(ref): roc_auc=%.4f±%.4f" % (st["roc_auc_mean"], st["roc_auc_std"]))
print("CW input-L2   : normalized mean=%.3f (FGSM@0004 ref 6.85, ratio=%.3f) | pixel mean=%.4f"
      % (l2["input_l2_normalized_space"]["mean"], l2["ratio_norm_to_fgsm_0004"],
         l2["input_l2_pixel_space"]["mean"]))
print("CW ‖Δx‖ mlp_10: mean=%.4f±%.4f  (FGSM@0004 ref ~2.0 | benign ~0.19-0.59)"
      % (dsp["dx_norm_mean"], dsp["dx_norm_std"]))
PY
hb "DONE — CW-L2 E7 ($RUN_TAG)"
