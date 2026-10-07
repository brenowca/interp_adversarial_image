#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-3
#SBATCH --job-name=p1-regen
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%A_%a.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%A_%a.err

# JOURNAL_V3 P1 step 3 (outcome-blind) — regenerate seeds 43–46 of the E1 multiseed run
# (activations were deleted in the 2026-08-29 cleanup) and reduce them to the P1 inputs:
# per-example ‖Δx‖ at all 6 layers (labelled), x (mean-pooled acts) and z (latents from
# that seed's EXISTING clean-only SAEs, tracked in git @ 7c370ff). No detector runs here.
#
# Same generation commands, calibration configs (E1 benign_*_dx.yaml) and seed override
# as 2026-07-23_h2-matched-dx-multiseed/run_seed.sh stages 1/3/4 (generation code is
# unchanged between affb818 and this SHA). Fidelity check: regenerated ‖Δx‖ @ mlp_10 vs
# that seed's archived work/disp/dx_*_mlp_10.csv.
# Heavy intermediates (attack images, 33 GB of acts) live in node-local $SCRATCH and are
# removed at exit; only reps_*.pt (gitignored), displacement.csv, metas come back.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] seed=${SEED:-?}: $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-07_p1-single-detector
E1DIR=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx
MSDIR=$SOURCE_REPO/experiments/2026-07-23_h2-matched-dx-multiseed
MODEL_CONFIG=config/model/vit_b16_6layer.yaml
MAX_BATCHES=${MAX_BATCHES:-50}
SEED=${SEED:-$((43 + ${SLURM_ARRAY_TASK_ID:-0}))}   # override: SEED=42 (E1-consistency test)
JOB=${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
WORKTREE=${SCRATCH:-/tmp}/worktree-p1-$JOB
WORK=${SCRATCH:-/tmp}/p1-regen-$JOB
OUT=$EXPDIR/outputs/runs/seed${SEED}
[ "$MAX_BATCHES" = 50 ] || OUT=$EXPDIR/outputs/smoke/seed${SEED}
BENIGN_TYPES="gaussian_noise gaussian_blur jpeg_compression random_dropout"
FAMILIES="fgsm benign_gaussian_noise benign_gaussian_blur benign_jpeg_compression benign_random_dropout"
# Reference run per seed: 42 → E1 (poti5, RTX 4070; its SAEs/latents are the published
# cell); 43–46 → the multiseed run (cidia 2080 Ti: 43, 45; tupi3 4090: 44, 46). Benign
# noise/dropout draws are only reproduced on the SAME GPU model (CUDA RNG; verified
# 2026-10-07 by smoke), so submit each seed to its original GPU model's partition.
REF_DISP=$MSDIR/outputs/runs/seed${SEED}/work/disp
SAE_TMPL=$MSDIR/outputs/runs/seed${SEED}/work/sae_{layer}/sae/sae.pt
if [ "$SEED" = 42 ]; then
  REF_DISP=$E1DIR/outputs/displacement
  SAE_TMPL=$E1DIR/outputs/runs/sae_{layer}/sae/sae.pt
fi

hb "node=$(hostname) job=$JOB sha=$SOURCE_SHA MAX_BATCHES=$MAX_BATCHES out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for p in "$E1DIR"/outputs/calib/benign_{gaussian_noise,gaussian_blur,jpeg_compression,random_dropout}_dx.yaml \
         "${SAE_TMPL/\{layer\}/mlp_10}" "$REF_DISP/dx_fgsm_mlp_10.csv"; do
  [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }
done

git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap 'rm -rf "$WORK"; [ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
sed -i "s/^seed:.*/seed: ${SEED}/" "$WORKTREE/config/base.yaml"; grep "^seed:" "$WORKTREE/config/base.yaml"
cp "$E1DIR"/outputs/calib/benign_*_dx.yaml "$WORKTREE/config/attack/"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs" "$WORK/combined" "$OUT"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

hb "STAGE 1: generate fgsm@0004 + 4 dx-matched benigns"
python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attack-config config/attack/fgsm_eps_0004.yaml --output "$WORK/atk_fgsm" --max-batches "$MAX_BATCHES"
ln -sfn "$WORK/atk_fgsm/attacks/clean" "$WORK/combined/clean"
ln -sfn "$WORK/atk_fgsm/attacks/fgsm" "$WORK/combined/fgsm"
for t in $BENIGN_TYPES; do
  hb "generate benign_$t"
  python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config "$MODEL_CONFIG" \
    --attack-config "config/attack/benign_${t}_dx.yaml" --output "$WORK/atk_$t" --max-batches "$MAX_BATCHES"
  ln -sfn "$WORK/atk_$t/attacks/benign_$t" "$WORK/combined/benign_$t"
done

hb "STAGE 2: check_alignment (labels + clean images across family runs)"
python "$MSDIR/check_alignment.py" --work "$WORK" --out "$OUT/alignment.json"

hb "STAGE 3: collect_activations (6 layers) → \$SCRATCH"
python -m adv_interp.cli.collect_activations --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attacks-dir "$WORK/combined" --output "$WORK/acts"

hb "STAGE 4: reduce_acts (x, z via seed-$SEED SAEs, labelled ‖Δx‖ × 6 layers)"
python "$WORKTREE/experiments/2026-10-07_p1-single-detector/reduce_acts.py" \
  --acts-dir "$WORK/acts/activations" \
  --sae-template "$SAE_TMPL" \
  --device cuda --out "$OUT"

# Fidelity needs all 50 files: with fewer, sorted() renumbering differs from the archive's.
if [ "$MAX_BATCHES" = 50 ]; then
hb "STAGE 5: fidelity — regenerated ‖Δx‖ @ mlp_10 vs reference run ($REF_DISP)"
python - "$OUT/displacement.csv" "$REF_DISP" "$OUT/regen_fidelity.json" "$FAMILIES" <<'PY'
import csv, json, sys
from pathlib import Path
ours, disp, out, fams = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split()
new = {}
for r in csv.DictReader(open(ours)):
    if r["layer"] == "mlp_10":
        new[(r["family"], int(r["source_idx"]))] = float(r["dx_norm"])
res = {}
for f in fams:
    old = {int(r["source_idx"]): float(r["dx_norm"]) for r in csv.DictReader(open(disp / f"dx_{f}_mlp_10.csv"))}
    d = [abs(new.get((f, s), float("nan")) - v) for s, v in old.items()]
    res[f] = {"n_archived": len(old), "max_abs": max(d), "exact": all(x == 0 for x in d)}
res["all_within_1e-4"] = all(v["max_abs"] < 1e-4 for v in res.values() if isinstance(v, dict))
out.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
PY
fi
du -sh "$WORK" || true
hb "DONE"
