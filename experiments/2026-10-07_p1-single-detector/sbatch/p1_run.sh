#!/bin/bash
#SBATCH --partition=poti
#SBATCH --nodelist=poti3
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --job-name=p1-confirm
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-10-07_p1-single-detector/logs/job-%j.err

# JOURNAL_V3 P1 steps 4–5 (confirmatory; P1 FROZEN 2026-10-07 + pre-results amendment).
# CPU-only, pinned to poti3 (Breno 2026-10-07: one node for every detector fit).
#   0. calibration sanity: (a) stats path on the published scores must be bit-exact vs
#      the calibration cell; (b) full re-fit of the calibration cell on poti3 must be
#      bit-identical to the earlier poti3 re-fit (outputs/calib_repro_poti3).
#   1. one driver run per seed × layer × rep (IQR band) → outputs/confirm/cells/
#      (resumable: cells with a metrics.json are skipped; only seeds in $SEEDS).
#   2. p1_aggregate.py over every cell on disk → outputs/confirm/{p1_cells.csv,
#      p1_layer_agg.csv, p1_gate.json}. The gate stays "not reached" until all seeds exist.
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=${SOURCE_SHA:?set SOURCE_SHA}
SEEDS=${SEEDS:-42}
LAYERS="mlp_0 mlp_3 mlp_6 mlp_9 mlp_10 mlp_11"
EXPDIR=$SOURCE_REPO/experiments/2026-10-07_p1-single-detector
E1=$SOURCE_REPO/experiments/2026-07-22_h2-matched-dx/outputs
MS=$SOURCE_REPO/experiments/2026-07-23_h2-matched-dx-multiseed/outputs/runs
CONF=$EXPDIR/outputs/confirm
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID:-local}

hb "node=$(hostname -s) job=${SLURM_JOB_ID:-local} sha=$SOURCE_SHA seeds=$SEEDS cpu=$(lscpu | sed -n 's/^Model name: *//p')"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
export PYTHONPATH="$WORKTREE/src:${PYTHONPATH:-}"
DRIVER=$WORKTREE/experiments/2026-07-22_collapse-e5/collapse_driver.py
mkdir -p "$CONF/cells"

hb "STAGE 0a: calibration stats path on the published scores (must be bit-exact)"
python - "$DRIVER" "$SOURCE_REPO" "$CONF/calib_stats_check.json" <<'PY'
import importlib.util, json, sys
from pathlib import Path
import pandas as pd
drv_path, repo, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("d", drv_path); d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
t = pd.read_csv(repo / "experiments/2026-07-22_collapse-e5/outputs/collapse_table.csv")
ref = json.loads((repo / "experiments/2026-10-07_p1-calibration-cell/outputs/metrics.json").read_text())
p1 = d.p1_cell_stats(t, 1.8, 2.2, [0.0], n_boot=1000)   # clean scores only feed the alarm rate
res = {f: {k: (p1["families"][f][k] == ref["families"][f][k]) for k in ("auc", "lo", "hi", "n", "null5", "null95")}
       for f in ref["families"]}
res["n_fgsm_equal"] = p1["n_fgsm_in_band"] == ref["n_fgsm_in_band"]
res["all_bit_exact"] = res["n_fgsm_equal"] and all(all(v.values()) for k, v in res.items() if isinstance(v, dict))
out.write_text(json.dumps(res, indent=2)); print(json.dumps(res))
if not res["all_bit_exact"]:
    sys.exit("calibration stats path NOT bit-exact — stop")
PY

hb "STAGE 0b: calibration cell full re-fit on poti3 vs earlier poti3 re-fit"
python "$DRIVER" --layer mlp_10 --rep z --seed 42 --band fixed \
  --latents-dir "$E1/runs/lat_mlp_10/latents" --displacement-csv "$E1/displacement.csv" \
  --sae-health "$E1/runs/sae_mlp_10/sae/sae_health.json" \
  --journal "$WORKTREE/JOURNAL_V3.md" --out "$CONF/calib_poti3"
python - "$CONF/calib_poti3/collapse_table.csv" "$EXPDIR/outputs/calib_repro_poti3/collapse_table.csv" "$CONF/calib_node_check.json" <<'PY'
import json, sys
import pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
same = a.shape == b.shape and (a.values == b.values).all()
res = {"identical_to_previous_poti3_refit": bool(same),
       "max_abs_score_diff": float((a.score - b.score).abs().max()) if a.shape == b.shape else None}
open(sys.argv[3], "w").write(json.dumps(res, indent=2)); print(json.dumps(res))
PY

for S in $SEEDS; do
  for L in $LAYERS; do
    for R in x z; do
      C=$CONF/cells/seed${S}_${L}_${R}
      if [ -f "$C/metrics.json" ]; then hb "skip $C (done)"; continue; fi
      # Explicit inputs: heavy artifacts are gitignored, so the worktree's defaults miss them.
      if [ "$S" = 42 ]; then          # E1 = published cell: z latents, SAEs, ‖Δx‖; x from poti regen
        H=$E1/runs/sae_${L}/sae/sae_health.json
        DX=$E1/displacement.csv
        if [ "$R" = z ]; then IN=(--latents-dir "$E1/runs/lat_${L}/latents")
        else IN=(--reps-pt "$EXPDIR/outputs/runs/seed42/reps_${L}.pt"); fi
      else                            # P1 regeneration (x, z via that seed's SAEs, ‖Δx‖)
        H=$MS/seed${S}/work/sae_${L}/sae/sae_health.json
        DX=$EXPDIR/outputs/runs/seed${S}/displacement.csv
        IN=(--reps-pt "$EXPDIR/outputs/runs/seed${S}/reps_${L}.pt")
      fi
      hb "STAGE 1: cell seed=$S layer=$L rep=$R"
      python "$DRIVER" --layer "$L" --rep "$R" --seed "$S" --band iqr "${IN[@]}" \
        --displacement-csv "$DX" --sae-health "$H" --journal "$WORKTREE/JOURNAL_V3.md" --out "$C"
    done
  done
done

hb "STAGE 2: aggregate every cell on disk"
python "$WORKTREE/experiments/2026-10-07_p1-single-detector/p1_aggregate.py" \
  --cells-dir "$CONF/cells" --out "$CONF"
hb "DONE"
