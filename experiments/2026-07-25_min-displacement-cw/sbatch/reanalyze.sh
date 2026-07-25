#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --job-name=min-disp-reanalyze
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-25_min-displacement-cw/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-25_min-displacement-cw/logs/job-%j.err

# Re-analysis of the FULL run (job 807621) after two sanity checks it emitted FAILED.
# The attack itself is untouched and NOT re-run — the adversarial images, activations
# and latents on disk are correct; what was wrong was how downstream rows were joined.
#
#  1. ROW ORDER. collect_activations renumbers batch files as batch_{enumeration index}
#     over sorted(glob), so reading them back with sorted(glob) permutes the source
#     blocks once there are >=11 files ("batch_10" < "batch_2"). Activation file
#     batch_10 held records block batch_18. With 3 files (the smoke) the permutation is
#     the identity, which is exactly why the smoke passed. analyze.py now maps every
#     activation-derived array back to attack_records order by matching label vectors
#     block-by-block (a verified bijection, not an assumed renumbering); the
#     internal-vs-canonical ‖Δx‖ check validates the fix (must fall to ~1e-6).
#  2. CLEAN-CORRECT CONDITIONING. 64 images (= 4% = 1 − clean_acc 0.96) are already
#     misclassified, so the search "succeeds" at step 0 with ZERO displacement. Those
#     are not attacks; clean_predictions.py flags them per image and the floor set now
#     conditions on clean-correct (which REMOVES 64 zeros ⇒ moves the headline UP).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=65c4be146cce1f4697ffbb464d517d1d4bf6e04f
EXPDIR=$SOURCE_REPO/experiments/2026-07-25_min-displacement-cw
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

RUN_TAG=${RUN_TAG:-full}
E12B_MAX=${E12B_MAX:-256}
export OUT="$EXPDIR/outputs/$RUN_TAG"
TARGET_LAYER=encoder.layers.encoder_layer_10.mlp
BASE_CONFIG=config/base.yaml
MODEL_CONFIG=config/model/vit_b16.yaml
SAE10=$SOURCE_REPO/experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt
SAE11=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs/runs/sae_mlp_11/sae/sae.pt

hb "node=$(hostname) job=${SLURM_JOB_ID:-local} RUN_TAG=$RUN_TAG (re-analysis only, no re-attack)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs"; ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

[ -d "$OUT/act/activations/cw_mindisp" ] || { echo "FAIL: no activations under $OUT"; exit 1; }

hb "A. clean_predictions.py — per-image clean correctness (records order)"
python "$EXPDIR/clean_predictions.py" \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --clean-dir "$OUT/gen/attacks/clean" --output "$OUT/clean_predictions.csv"

hb "B. jspace_floor.py — ⊥/∥ on the clean-correct floor set"
python "$EXPDIR/jspace_floor.py" \
  --config "$BASE_CONFIG" --model-config "$MODEL_CONFIG" \
  --attacks-dir "$OUT/gen/attacks" --variant cw_mindisp \
  --records "$OUT/attack_records.csv" --clean-preds "$OUT/clean_predictions.csv" \
  --target-layer "$TARGET_LAYER" --e12b-max-images "$E12B_MAX" \
  --output "$OUT/perp_parallel.json"

hb "C. analyze.py — row-order fix + clean-correct conditioning"
python "$EXPDIR/analyze.py" \
  --out "$OUT" \
  --records "$OUT/attack_records.csv" \
  --clean-preds "$OUT/clean_predictions.csv" \
  --dx-mlp10 "$OUT/displacement_cw_mindisp_mlp_10.csv" \
  --dx-mlp11 "$OUT/displacement_cw_mindisp_mlp_11.csv" \
  --activations "$OUT/act/activations" \
  --lat-mlp10 "$OUT/lat_mlp10/latents" --lat-mlp11 "$OUT/lat_mlp11/latents" \
  --sae-mlp10-health "$(dirname "$SAE10")/sae_health.json" \
  --sae-mlp11-health "$(dirname "$SAE11")/sae_health.json" \
  --asr "$OUT/asr_cw_mindisp.json" \
  --attack-meta "$OUT/attack_meta.json"

hb "SUMMARY ($RUN_TAG, re-analysed) — every number read back from $OUT"
python - <<'PY'
import json, os
from pathlib import Path
OUT = Path(os.environ["OUT"])
s = json.load(open(OUT / "floor_summary.json"))
d = json.load(open(OUT / "detection_auc.json"))
v = json.load(open(OUT / "verdict.json"))
sa = json.load(open(OUT / "sanity.json"))
f, g = s["floor_dx_mlp10"], s["floor_dx_mlp11"]
print("SANITY  align=%s  dx_internal_vs_canonical=%.2e (ok=%s)  row_perm_identity=%s  clean_wrong=%d==%d zeros(%s)"
      % (sa["clean_alignment_ok"], sa["internal_vs_canonical_dx_mlp10"]["max_abs_diff"],
         sa["internal_vs_canonical_dx_mlp10"]["ok"],
         sa["activation_row_order"]["is_identity"],
         sa["clean_correct_conditioning"]["n_clean_wrong"],
         sa["clean_correct_conditioning"]["n_zero_displacement_rows"],
         sa["clean_correct_conditioning"]["counts_agree"]))
print("n=%d  clean_correct=%d  floor set=%d  ASR|clean_correct=%.4f"
      % (s["n_images"], s["n_clean_correct"], s["n_floor"], s["asr_on_clean_correct"]))
print("floor ‖Δx‖ mlp_10 : median=%.4f IQR=[%.4f,%.4f] mean=%.4f±%.4f  frac≤0.30=%.4f  min=%.4f"
      % (f["median"], f["q1"], f["q3"], f["mean"], f["std"], f["frac_le_0.30"], f["min"]))
print("floor ‖Δx‖ mlp_11 : median=%.4f  frac≤0.30=%.4f" % (g["median"], g["frac_le_0.30"]))
print("input   Linf px   : median=%.4f   L2 px median=%.4f"
      % (s["input_linf_pixel_floor_set"]["median"], s["input_l2_pixel_floor_set"]["median"]))
print("anchors           : jpeg 0.284 (AUC_z 0.604) | stego 0.090 | CW(input-L2) 1.811 | FGSM@0.004 2.001")
for k, c in d["cells"].items():
    print("AUC %-10s floor=%.4f±%.4f  all=%.4f" % (k, c["floor_set"]["roc_auc_mean"],
          c["floor_set"]["roc_auc_std"], c["all_images"]["roc_auc_mean"]))
print("VERDICT branch:", v["branch"])
PY
hb "DONE — re-analysis"
