#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=pgd-dx
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_pgd-displacement/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-21_pgd-displacement/logs/job-%j.err

# E6 (‖Δx‖ axis) — per-image activation-space displacement for PGD across the
# ε-sweep, at the canonical layer mlp_10, PLUS the FGSM ε=0.004 reference.
# Pure reuse of activations already on disk (no attack, no SAE, no GPU). CPU-only,
# but loading full activation stacks exceeds the ~2GB login node → runs via sbatch.
# Goal: PGD ‖Δx‖ mean per ε alongside FGSM, to later compare detectability at
# matched measured ‖Δx‖ (thesis: PGD no more detectable than FGSM at equal ‖Δx‖).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
SOURCE_SHA=643dd6c1c368dfde7309555e9971564bcdd2c0c5
export EXPDIR=$SOURCE_REPO/experiments/2026-07-21_pgd-displacement
WORKTREE=${SCRATCH:-/tmp}/worktree-${SLURM_JOB_ID}
LAYER=mlp_10

hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"

hb "git worktree add $WORKTREE @ $SOURCE_SHA"
git -C "$SOURCE_REPO" worktree add --detach "$WORKTREE" "$SOURCE_SHA"
trap '[ -d "$WORKTREE" ] && git -C "$SOURCE_REPO" worktree remove --force "$WORKTREE" 2>/dev/null || true' EXIT
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"
cd "$WORKTREE"

PGD_BASE="$SOURCE_REPO/experiments/2026-07-02_pgd-h1h2/outputs/h1_sweep"
FGSM_BASE="$SOURCE_REPO/experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10"
PERCSV="$EXPDIR/outputs/displacement_per_image"
mkdir -p "$PERCSV"

# ---- eps label -> value mapping (matches h1_sweep dir labels) ----
declare -A EPSVAL=( [0001]=0.001 [0002]=0.002 [0004]=0.004 [0008]=0.008 \
                    [0012]=0.012 [0016]=0.016 [0024]=0.024 [0032]=0.032 )

# ============================ PGD ‖Δx‖ per ε ============================
for e in 0001 0002 0004 0008 0012 0016 0024 0032; do
  ev=${EPSVAL[$e]}
  clean="$PGD_BASE/$e/activations/activations/clean"
  pgd="$PGD_BASE/$e/activations/activations/pgd"
  hb "PGD ‖Δx‖ eps=$ev (label=$e) layer=$LAYER"
  python -m adv_interp.cli.compute_displacement \
    --clean-dir "$clean" --pert-dir "$pgd" \
    --layer "$LAYER" --family pgd --eps "$ev" \
    --output "$PERCSV/displacement_pgd_${e}_mlp10.csv"
done

# ============================ FGSM ‖Δx‖ reference (ε=0.004) ============================
hb "FGSM ‖Δx‖ reference eps=0.004 layer=$LAYER"
python -m adv_interp.cli.compute_displacement \
  --clean-dir "$FGSM_BASE/clean" --pert-dir "$FGSM_BASE/fgsm" \
  --layer "$LAYER" --family fgsm --eps 0.004 \
  --output "$PERCSV/displacement_fgsm_0004_mlp10.csv"

# ============================ Assemble summary ============================
hb "assemble summary CSV (mean ‖Δx‖ per family/ε)"
python - <<'PY'
import csv, glob, os, statistics
from pathlib import Path
percsv = Path(os.environ["EXPDIR"]) / "outputs/displacement_per_image"
rows = []
for f in sorted(percsv.glob("displacement_*_mlp10.csv")):
    dx, xc = [], []
    fam = eps = layer = None
    with open(f) as fh:
        for r in csv.DictReader(fh):
            fam, eps, layer = r["family"], r["eps"], r["layer"]
            dx.append(float(r["dx_norm"])); xc.append(float(r["x_clean_norm"]))
    n = len(dx)
    rows.append({
        "family": fam, "eps": eps, "layer": layer, "n": n,
        "dx_norm_mean": statistics.fmean(dx),
        "dx_norm_std": statistics.pstdev(dx) if n > 1 else 0.0,
        "dx_norm_min": min(dx), "dx_norm_max": max(dx),
        "x_clean_norm_mean": statistics.fmean(xc),
    })
# sort: pgd by eps then fgsm
def key(r):
    return (0 if r["family"] == "pgd" else 1, float(r["eps"]))
rows.sort(key=key)
out = Path(os.environ["EXPDIR"]) / "outputs/pgd_displacement_summary.csv"
cols = ["family","eps","layer","n","dx_norm_mean","dx_norm_std",
        "dx_norm_min","dx_norm_max","x_clean_norm_mean"]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow(r)
print(f"wrote {out}")
# overlap check: does PGD ‖Δx‖ range span the FGSM ε=0.004 mean?
fgsm = next((r for r in rows if r["family"] == "fgsm"), None)
pgd = [r for r in rows if r["family"] == "pgd"]
if fgsm and pgd:
    fm = fgsm["dx_norm_mean"]
    lo = min(r["dx_norm_mean"] for r in pgd)
    hi = max(r["dx_norm_mean"] for r in pgd)
    overlap = lo <= fm <= hi
    print(f"FGSM eps=0.004 dx_mean={fm:.4f}; PGD dx_mean range=[{lo:.4f},{hi:.4f}]; "
          f"FGSM-within-PGD-range={overlap}")
PY

hb "summary:"
column -t -s, "$EXPDIR/outputs/pgd_displacement_summary.csv" || cat "$EXPDIR/outputs/pgd_displacement_summary.csv"
hb "DONE — PGD ‖Δx‖ sweep + FGSM reference"
