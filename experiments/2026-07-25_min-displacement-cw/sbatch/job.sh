#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --job-name=min-disp-cw
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-25_min-displacement-cw/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-25_min-displacement-cw/logs/job-%j.err

# 2026-07-25_min-displacement-cw — the minimal-DISPLACEMENT attack (design matrix §0
# empty cell: adversarial meaning at benign displacement scale).
#
# Per image: minimize ‖h_mlp10(x') − h_mlp10(x)‖² + c·max(margin,−κ) in pixel [0,1]
# space (tanh reparam), Adam inside, binary search on c outside → the smallest
# activation displacement we can FIND that still flips top-1 (an UPPER BOUND on the
# true minimum). Then: what does the detector do on that floor set?
#
# Stages: tests → attack → activations → ASR → ‖Δx‖(mlp_10,mlp_11) → latents(2 SAEs)
#         → j-space ⊥/∥ on the floor set → analyze (floor CSV/summary/AUC/sanity).
#
# SMOKE: sbatch --time=01:00:00 --export=ALL,RUN_TAG=smoke,MAX_BATCHES=3,STEPS=50,BSS=4,E12B_MAX=32 \
#          experiments/2026-07-25_min-displacement-cw/sbatch/job.sh
# FULL : sbatch experiments/2026-07-25_min-displacement-cw/sbatch/job.sh
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=65c4be146cce1f4697ffbb464d517d1d4bf6e04f
EXPDIR=$SOURCE_REPO/experiments/2026-07-25_min-displacement-cw
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

RUN_TAG=${RUN_TAG:-full}
MAX_BATCHES=${MAX_BATCHES:-50}          # 50 → the same 1600 source images as E7
# Full-run search budget, set from the smoke's MEASURED throughput (job 807618:
# 9.78 s per image per 1000 fwd+bwd steps on an RTX 4070) so 1600 images × 896 steps
# lands at ~3.9 GPU-h, inside the 4 GPU-h guardrail. The smoke also showed the search
# never fails (ASR 1.0 at every c) and ‖Δx‖ was still falling at c=0.125, so budget
# goes to MORE outer steps from a LOWER starting c rather than to longer inner solves.
STEPS=${STEPS:-112}                     # inner Adam steps
BSS=${BSS:-8}                           # outer binary-search steps on c
LR=${LR:-0.01}
C_INIT=${C_INIT:-0.1}
KAPPA=${KAPPA:-0.0}
CHUNK=${CHUNK:-32}                      # images optimized at once (GPU knob only)
E12B_MAX=${E12B_MAX:-256}
export OUT="$EXPDIR/outputs/$RUN_TAG"

TARGET_LAYER=encoder.layers.encoder_layer_10.mlp     # canonical mlp_10 (explicit; never inferred)
BASE_CONFIG=config/base.yaml
MODEL_CONFIG=config/model/vit_b16.yaml               # hooks mlp_10 + mlp_11

# ---- reused artifacts (never regenerated) ----
CLEAN_DIR=$SOURCE_REPO/experiments/2026-07-21_cw-attack/outputs/full/gen/attacks/clean
SAE10=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt
SAE11=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs/runs/sae_mlp_11/sae/sae.pt

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} RUN_TAG=$RUN_TAG MAX_BATCHES=$MAX_BATCHES STEPS=$STEPS BSS=$BSS"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT

# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
# The venv installs adv_interp editable from $SOURCE_REPO/src; PYTHONPATH makes the
# SHA-pinned worktree win, so the code that runs is the code that was pinned.
export PYTHONPATH="$WORKTREE/src"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"
hb "adv_interp resolves to: $(python -c 'import adv_interp,os;print(os.path.dirname(adv_interp.__file__))')"

mkdir -p "$OUT"
for p in "$CLEAN_DIR" "$SAE10" "$SAE11"; do
  [ -e "$p" ] || { echo "FAIL: missing reuse artifact $p"; exit 1; }
done
hb "reuse OK: clean=$(ls "$CLEAN_DIR" | wc -l) batch files; SAE mlp_10 + mlp_11 present"

# ======================= 0. contract tests (cheap, on-node) =======================
hb "0. pytest: attacker contract + jspace + displacement"
python -m pytest -q \
  "$WORKTREE/tests/test_cw_min_displacement.py" \
  "$WORKTREE/tests/test_jspace.py" \
  "$WORKTREE/tests/test_displacement.py"

# ======================= 1. the attack (the slow stage) =======================
hb "1. run_attack.py — min-displacement CW ($((STEPS*BSS)) fwd+bwd per image)"
python "$EXPDIR/run_attack.py" \
  --clean-dir "$CLEAN_DIR" \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --target-layer "$TARGET_LAYER" \
  --max-batches "$MAX_BATCHES" \
  --steps "$STEPS" --binary-search-steps "$BSS" --lr "$LR" \
  --c-init "$C_INIT" --kappa "$KAPPA" --chunk-size "$CHUNK" \
  --out "$OUT"

# ======================= 2. activations (mlp_10 + mlp_11) =======================
hb "2. collect_activations: clean + cw_mindisp"
python -m adv_interp.cli.collect_activations \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --output "$OUT/act"

# ======================= 3. ASR =======================
hb "3. compute_asr: cw_mindisp"
python -m adv_interp.cli.compute_asr \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --attack-name cw_mindisp --clean-name clean \
  --output "$OUT/asr_cw_mindisp.json"

# ======================= 4. canonical ‖Δx‖ (the citable floor) =======================
for L in mlp_10 mlp_11; do
  hb "4. compute_displacement clean-vs-cw_mindisp @ $L"
  python -m adv_interp.cli.compute_displacement \
    --clean-dir "$OUT/act/activations/clean" \
    --pert-dir "$OUT/act/activations/cw_mindisp" \
    --layer "$L" --family cw_mindisp \
    --output "$OUT/displacement_cw_mindisp_$L.csv"
done

# ======================= 5. SAE latents (reused, encode-only) =======================
hb "5a. encode_latents @ mlp_10 (reused clean-only ε=0.004 SAE)"
python -m adv_interp.cli.encode_latents \
  --activations-dir "$OUT/act/activations" --sae "$SAE10" \
  --target-layer encoder_layer_10 --output "$OUT/lat_mlp10"
hb "5b. encode_latents @ mlp_11 (reused clean-only SAE from 2026-07-22 E1)"
python -m adv_interp.cli.encode_latents \
  --activations-dir "$OUT/act/activations" --sae "$SAE11" \
  --target-layer encoder_layer_11 --output "$OUT/lat_mlp11"

# ======================= 6. j-space ⊥/∥ on the floor set =======================
hb "6. jspace_floor.py (E12a exact @ head rep + E12b local @ mlp_10)"
python "$EXPDIR/jspace_floor.py" \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --variant cw_mindisp \
  --records "$OUT/attack_records.csv" \
  --target-layer "$TARGET_LAYER" --e12b-max-images "$E12B_MAX" \
  --output "$OUT/perp_parallel.json"

# ======================= 7. assemble the citable artifacts =======================
hb "7. analyze.py → min_displacement_floor.csv / floor_summary.json / detection_auc.json / sanity.json"
python "$EXPDIR/analyze.py" \
  --out "$OUT" \
  --records "$OUT/attack_records.csv" \
  --dx-mlp10 "$OUT/displacement_cw_mindisp_mlp_10.csv" \
  --dx-mlp11 "$OUT/displacement_cw_mindisp_mlp_11.csv" \
  --activations "$OUT/act/activations" \
  --lat-mlp10 "$OUT/lat_mlp10/latents" --lat-mlp11 "$OUT/lat_mlp11/latents" \
  --sae-mlp10-health "$(dirname "$SAE10")/sae_health.json" \
  --sae-mlp11-health "$(dirname "$SAE11")/sae_health.json" \
  --asr "$OUT/asr_cw_mindisp.json" \
  --attack-meta "$OUT/attack_meta.json"

hb "SUMMARY ($RUN_TAG) — every number below is read back from $OUT"
python - <<'PY'
import json, os
from pathlib import Path
OUT = Path(os.environ["OUT"])
s = json.load(open(OUT / "floor_summary.json"))
d = json.load(open(OUT / "detection_auc.json"))
v = json.load(open(OUT / "verdict.json"))
f = s["floor_dx_mlp10_success_only"]
print("n=%d  floor set=%d  ASR(internal)=%.3f  ASR(compute_asr)=%.3f"
      % (s["n_images"], s["n_floor"], s["asr_attack_internal"], s["asr_compute_asr"]))
print("floor ‖Δx‖ mlp_10 : median=%.4f IQR=[%.4f,%.4f] mean=%.4f±%.4f  frac≤0.30=%.3f"
      % (f["median"], f["q1"], f["q3"], f["mean"], f["std"], f["frac_le_0.30"]))
g = s["floor_dx_mlp11_success_only"]
print("floor ‖Δx‖ mlp_11 : median=%.4f  frac≤0.30=%.3f" % (g["median"], g["frac_le_0.30"]))
print("anchors           : jpeg 0.284 | stego 0.090 | CW(input-L2) 1.811 | FGSM@0.004 2.001")
for k, c in d["cells"].items():
    print("AUC %-10s floor=%.4f±%.4f  all=%.4f" % (k, c["floor_set"]["roc_auc_mean"],
          c["floor_set"]["roc_auc_std"], c["all_images"]["roc_auc_mean"]))
print("VERDICT branch:", v["branch"])
PY

hb "DONE — $RUN_TAG"
