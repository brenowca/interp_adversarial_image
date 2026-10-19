#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-4
#SBATCH --job-name=p7-seeds
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%A_%a.err

# JOURNAL_V3 P7 (frozen 2026-10-19) — GPU stage, one array task = one seed (42 + id).
# Generates APGD-CE ε=0.004 + 4 arm-L2 benigns (H2-v2 benign_*_l2_0004.yaml) + 4 arm-Δx
# benigns (P7 calib benign_*_dx_apgd.yaml); checks clean alignment across runs; input
# sanity per family (L2, L∞, flips, accuracy); then, per arm, collects 6-layer
# activations and reduces them to labelled x / z reps (z via that seed's EXISTING
# clean-only SAEs) + per-example ‖Δx‖. NO detector here (CPU stage: p7_detect.py).
# Two passes (one per arm) keep $SCRATCH at ≤ 6 families of activations (~35 GB).
# SMOKE: sbatch --array=0 --time=00:30:00 --export=ALL,SOURCE_SHA=<sha>,MAX_BATCHES=3 .../seeds.sh
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] seed=${SEED:-?}: $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-19_apgd-p7
E1DIR=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx
MSDIR=$SOURCE_REPO/experiments/2026-07-23_h2-matched-dx-multiseed
MODEL_CONFIG=config/model/vit_b16_6layer.yaml
MAX_BATCHES=${MAX_BATCHES:-50}
SEED=$((42 + ${SLURM_ARRAY_TASK_ID:-0}))
JOB=${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
WORKTREE=${SCRATCH:-/tmp}/worktree-p7s-$JOB
WORK=${SCRATCH:-/tmp}/p7-seed-$JOB
OUT=$EXPDIR/outputs/runs/seed${SEED}
[ "$MAX_BATCHES" = 50 ] || OUT=$EXPDIR/outputs/smoke/seed${SEED}
BENIGN_TYPES="gaussian_noise gaussian_blur jpeg_compression random_dropout"
SAE_TMPL=$MSDIR/outputs/runs/seed${SEED}/work/sae_{layer}/sae/sae.pt
[ "$SEED" = 42 ] && SAE_TMPL=$E1DIR/outputs/runs/sae_{layer}/sae/sae.pt

hb "node=$(hostname) job=$JOB sha=$SOURCE_SHA MAX_BATCHES=$MAX_BATCHES out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for t in $BENIGN_TYPES; do
  for p in "$SOURCE_REPO/config/attack/benign_${t}_l2_0004.yaml" "$EXPDIR/outputs/calib/benign_${t}_dx_apgd.yaml"; do
    [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
  done
done
for L in mlp_0 mlp_3 mlp_6 mlp_9 mlp_10 mlp_11; do
  p=${SAE_TMPL/\{layer\}/$L}; [ -e "$p" ] || { echo "FAIL: missing SAE $p"; exit 1; }
done

git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap 'rm -rf "$WORK"; [ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"
cp "$EXPDIR"/outputs/calib/benign_*_dx_apgd.yaml "$WORKTREE/config/attack/"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs" "$WORK" "$OUT"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"
nvidia-smi --query-gpu=name --format=csv,noheader > "$OUT/gpu.txt" || true

gen() {  # gen <run-name> <attack-config>
  python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config "$MODEL_CONFIG" \
    --attack-config "$2" --output "$WORK/$1" --max-batches "$MAX_BATCHES"
}

hb "STAGE 1: generate APGD-CE ε=0.004"
t0=$(date +%s)
gen atk_apgd config/attack/apgd_eps_0004.yaml &
GEN=$!
while kill -0 $GEN 2>/dev/null; do sleep 60; hb "hb: apgd $(ls "$WORK/atk_apgd/attacks/apgd" 2>/dev/null | wc -l)/$MAX_BATCHES"; done
wait $GEN
T_APGD=$(( $(date +%s) - t0 ))
for t in $BENIGN_TYPES; do
  hb "generate benign_$t (arm L2: l2_0004; arm Δx: dx_apgd)"
  gen "atk_L2_$t" "config/attack/benign_${t}_l2_0004.yaml"
  gen "atk_dx_$t" "config/attack/benign_${t}_dx_apgd.yaml"
done
T_GEN=$(( $(date +%s) - t0 ))

hb "STAGE 2: clean alignment across the 9 generation runs (§5.2)"
python - "$WORK" "$OUT/alignment.json" <<'PY'
import json, sys
from pathlib import Path
import torch
work, out = Path(sys.argv[1]), Path(sys.argv[2])
ref = work / "atk_apgd/attacks/clean"
n = len(list(ref.glob("batch_*.pt")))
rep = {}
for run in sorted(work.glob("atk_*")):
    ok_img = ok_lab = True
    for i in range(n):
        a = torch.load(ref / f"batch_{i}.pt", weights_only=False)
        b = torch.load(run / f"attacks/clean/batch_{i}.pt", weights_only=False)
        ok_img &= torch.equal(a["images"], b["images"]); ok_lab &= torch.equal(a["labels"], b["labels"])
    rep[run.name] = {"clean_images_equal": ok_img, "labels_equal": ok_lab}
rep["clean_alignment_ok"] = all(v["clean_images_equal"] and v["labels_equal"] for v in rep.values())
out.write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
if not rep["clean_alignment_ok"]:
    raise SystemExit("FAIL: clean alignment")
PY

hb "STAGE 3: input sanity per family (L2 normalized, L∞ pixel, flips, accuracy)"
inputs() {  # inputs <run> <family-subdir> <tag> <eps>
  python "$EXPDIR/pilot_inputs.py" --config config/base.yaml --model-config "$MODEL_CONFIG" \
    --attacks-dir "$WORK/$1/attacks" --attack-name "$2" --eps "$4" --out "$OUT/inputs/$3"
}
inputs atk_apgd apgd apgd 0.004
for t in $BENIGN_TYPES; do
  inputs "atk_L2_$t" "benign_$t" "L2_benign_$t" 1
  inputs "atk_dx_$t" "benign_$t" "dx_benign_$t" 1
done

for ARM in L2 dx; do
  hb "STAGE 4[$ARM]: collect_activations (clean, apgd, 4 benigns; 6 layers)"
  CMB="$WORK/combined_$ARM"; mkdir -p "$CMB"
  ln -sfn "$WORK/atk_apgd/attacks/clean" "$CMB/clean"
  ln -sfn "$WORK/atk_apgd/attacks/apgd" "$CMB/apgd"
  for t in $BENIGN_TYPES; do ln -sfn "$WORK/atk_${ARM}_$t/attacks/benign_$t" "$CMB/benign_$t"; done
  python -m adv_interp.cli.collect_activations --config config/base.yaml --model-config "$MODEL_CONFIG" \
    --attacks-dir "$CMB" --output "$WORK/acts_$ARM"
  hb "STAGE 5[$ARM]: reduce_acts (x, z via seed-$SEED SAEs, labelled ‖Δx‖)"
  python "$WORKTREE/experiments/2026-10-07_p1-single-detector/reduce_acts.py" \
    --acts-dir "$WORK/acts_$ARM/activations" --sae-template "$SAE_TMPL" \
    --families clean apgd benign_gaussian_noise benign_gaussian_blur benign_jpeg_compression benign_random_dropout \
    --device cuda --out "$OUT/arm_$ARM"
  du -sh "$WORK/acts_$ARM" || true
  rm -rf "$WORK/acts_$ARM"
done

python - "$OUT/timings.json" "$T_APGD" "$T_GEN" "$(( $(date +%s) - t0 ))" "$SAE_TMPL" <<'PY'
import json, sys
json.dump({"apgd_generate_s": int(sys.argv[2]), "all_generate_s": int(sys.argv[3]),
           "total_s": int(sys.argv[4]), "sae_template": sys.argv[5]}, open(sys.argv[1], "w"), indent=2)
PY
hb "DONE"
