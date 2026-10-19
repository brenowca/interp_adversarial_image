#!/bin/bash
#SBATCH --partition=poti
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=p7-pilot
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-19_apgd-p7/logs/job-%j.err

# JOURNAL_V3 P7 pilot (outcome-blind) — APGD-CE L∞ ε=0.004, seed 42, MAX_BATCHES=50.
# Measures what the matching decision needs and nothing else: ASR / per-example flips,
# input L2 (normalized space, H2-v2 arithmetic) + pixel L∞, per-example ‖Δx‖ at the 6
# layers, same-source check vs E1 seed 42, wall time per stage. NO detector, NO SAE.
# poti = RTX 4070, the GPU model of E1 seed 42 (P1 pinning, CLUSTER_NOTES 2026-10-07).
# Heavy intermediates (attack images, activations) live in node-local $SCRATCH.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] p7-pilot: $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
EXPDIR=$SOURCE_REPO/experiments/2026-10-19_apgd-p7
MODEL_CONFIG=config/model/vit_b16_6layer.yaml
MAX_BATCHES=${MAX_BATCHES:-50}
JOB=${SLURM_JOB_ID:-local}
WORKTREE=${SCRATCH:-/tmp}/worktree-p7-$JOB
WORK=${SCRATCH:-/tmp}/p7-pilot-$JOB
OUT=$EXPDIR/outputs/pilot/seed42
[ "$MAX_BATCHES" = 50 ] || OUT=$EXPDIR/outputs/smoke/seed42
H2V2=$SOURCE_REPO/experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json
E1CAL=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs/calib/dx_calibration.json
E1S42=$SOURCE_REPO/experiments/2026-10-07_p1-single-detector/outputs/runs/seed42/displacement.csv
declare -A T

hb "node=$(hostname) job=$JOB sha=$SOURCE_SHA MAX_BATCHES=$MAX_BATCHES out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for p in "$H2V2" "$E1CAL" "$E1S42"; do [ -e "$p" ] || { echo "FAIL: missing $p"; exit 1; }; done

git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap 'rm -rf "$WORK"; [ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
grep "^seed:" "$WORKTREE/config/base.yaml"   # 42 at this SHA; not overridden
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
ln -snf "$SOURCE_REPO/data" "$WORKTREE/data"
mkdir -p "$WORKTREE/outputs" "$WORK/combined" "$OUT"
ln -snf "$SOURCE_REPO/outputs/checkpoints" "$WORKTREE/outputs/checkpoints"
cd "$WORKTREE"

hb "STAGE 1: generate APGD-CE ε=0.004 (100 iter, 1 restart) + clean"
t0=$(date +%s)
python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attack-config config/attack/apgd_eps_0004.yaml --output "$WORK/atk_apgd" --max-batches "$MAX_BATCHES" &
GEN=$!
while kill -0 $GEN 2>/dev/null; do
  sleep 60
  hb "hb: generating, $(ls "$WORK/atk_apgd/attacks/apgd" 2>/dev/null | wc -l)/$MAX_BATCHES batches"
done
wait $GEN
T[generate]=$(( $(date +%s) - t0 ))
ln -sfn "$WORK/atk_apgd/attacks/clean" "$WORK/combined/clean"
ln -sfn "$WORK/atk_apgd/attacks/apgd" "$WORK/combined/apgd"

hb "STAGE 2: input sanity (L2, L∞ pixel, per-example flips)"
t0=$(date +%s)
python "$EXPDIR/pilot_inputs.py" --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attacks-dir "$WORK/atk_apgd/attacks" --attack-name apgd --eps 0.004 --out "$OUT"
T[inputs]=$(( $(date +%s) - t0 ))

hb "STAGE 3: collect_activations (6 layers; clean + apgd)"
t0=$(date +%s)
python -m adv_interp.cli.collect_activations --config config/base.yaml --model-config "$MODEL_CONFIG" \
  --attacks-dir "$WORK/combined" --output "$WORK/acts"
T[collect]=$(( $(date +%s) - t0 ))

hb "STAGE 4: reduce_acts (labelled ‖Δx‖ × 6 layers; no SAE)"
t0=$(date +%s)
python "$WORKTREE/experiments/2026-10-07_p1-single-detector/reduce_acts.py" \
  --acts-dir "$WORK/acts/activations" --families clean apgd --device cuda --out "$OUT"
rm -f "$OUT"/reps_*.pt   # x reps not needed by the pilot (and gitignored elsewhere)
T[reduce]=$(( $(date +%s) - t0 ))

python - "$OUT/timings.json" <<PY
import json, sys
json.dump({"generate": ${T[generate]}, "inputs": ${T[inputs]}, "collect": ${T[collect]},
           "reduce": ${T[reduce]}, "max_batches": $MAX_BATCHES}, open(sys.argv[1], "w"), indent=2)
PY

if [ "$MAX_BATCHES" = 50 ]; then
  hb "STAGE 5: pilot_metrics.json (decision rule per arm; same-source check vs E1 seed 42)"
  python "$EXPDIR/pilot_summary.py" --pilot-dir "$OUT" --h2v2-metrics "$H2V2" \
    --e1-calib "$E1CAL" --e1-seed42-disp "$E1S42" --timings "$OUT/timings.json"
fi
du -sh "$WORK" || true
hb "DONE"
