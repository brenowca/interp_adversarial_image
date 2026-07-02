#!/bin/bash
#SBATCH --partition=tupi,poti,cidia
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=signal-zoo
#SBATCH --output=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_signal-zoo/logs/job-%j.out
#SBATCH --error=/home/users/bwsrdcarvalho/repos/interp_adversarial_image/experiments/2026-07-02_signal-zoo/logs/job-%j.err

# Fase 5.2 signal zoo @ε=0.004, mlp_10. CPU-only, read-only over FROZEN activations
# + ε=0.004 SAE. Computes S6/S7/S8 + non-linear/non-pooled probes; reads S1-S5 from
# the decomposition CSV. Incremental CSV (timeout-safe).
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] $*"; }

SOURCE_REPO=/home/users/bwsrdcarvalho/repos/interp_adversarial_image
EXPDIR=$SOURCE_REPO/experiments/2026-07-02_signal-zoo
hb "node=$(hostname) job=${SLURM_JOB_ID:-local}"
cd "$SOURCE_REPO"
# shellcheck disable=SC1091
source "$SOURCE_REPO/.venv/bin/activate"

hb "run zoo_signals.py"
python "$EXPDIR/zoo_signals.py" --out "$EXPDIR/outputs/zoo"

hb "zoo_metrics.csv:"
column -t -s, "$EXPDIR/outputs/zoo/zoo_metrics.csv" || true
hb "DONE — signal zoo @ε=0.004"
