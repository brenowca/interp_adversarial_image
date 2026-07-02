#!/usr/bin/env bash
# Fase 5.3 — one grid cell = one (ε, seed). Generates fgsm@ε + matched benigns,
# collects activations at 3 layers (mlp_0/6/10) in one forward, trains a clean-only
# SAE per layer, runs the x-vs-z decomposition, and writes a tagged per-cell CSV.
# Runs inside the worktree (seed already sed'd into config/base.yaml by array.sh).
#
# Env: EPS_LABEL SEED MATCHED_SUFFIX BENIGN_TYPES CELL_OUT CELLS_DIR MODEL_CONFIG
#      DRIVER MAX_BATCHES
set -euo pipefail
stamp() { date '+%H:%M:%S'; }; hb() { echo "===[$(stamp)] cell ε=${EPS_LABEL} seed=${SEED}: $*"; }

BASE_CONFIG=config/base.yaml
SAE_CONFIG=config/sae/default.yaml
MAX_BATCHES=${MAX_BATCHES:-50}
CELL="${CELL_OUT}"; mkdir -p "${CELL}"
CMB="${CELL}/combined"; mkdir -p "${CMB}"

# 1. FGSM@ε (gives clean + fgsm [+ stego, unused]).
hb "generate fgsm@${EPS_LABEL}"
python -m adv_interp.cli.generate_attacks --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
  --attack-config "config/attack/fgsm_eps_${EPS_LABEL}.yaml" \
  --output "${CELL}/atk_fgsm" --max-batches "${MAX_BATCHES}"
ln -sfn "$(readlink -f "${CELL}/atk_fgsm/attacks/clean")" "${CMB}/clean"
ln -sfn "$(readlink -f "${CELL}/atk_fgsm/attacks/fgsm")"  "${CMB}/fgsm"

# 2. Matched benigns (calibrated to ε's L2).
for t in ${BENIGN_TYPES}; do
  hb "generate benign_${t} (${MATCHED_SUFFIX})"
  python -m adv_interp.cli.generate_attacks --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
    --attack-config "config/attack/benign_${t}_${MATCHED_SUFFIX}.yaml" \
    --output "${CELL}/atk_${t}" --max-batches "${MAX_BATCHES}"
  ln -sfn "$(readlink -f "${CELL}/atk_${t}/attacks/benign_${t}")" "${CMB}/benign_${t}"
done

# 3. Collect activations at 3 layers (one forward; model-config hooks mlp_0/6/10).
hb "collect_activations (3 layers)"
python -m adv_interp.cli.collect_activations --config "${BASE_CONFIG}" --model-config "${MODEL_CONFIG}" \
  --attacks-dir "${CMB}" --output "${CELL}/acts"
ACTS="${CELL}/acts/activations"

# 4. Clean-only SAE per layer + assemble the decomposition params.
PARAMS="${CELL}/params.yaml"
cat > "${PARAMS}" <<YAML
decomposition:
  representations: [x, z]
  detector: {n_splits: 5}
sae_arch: {class: SparseAutoencoder, input_dim: 768, latent_dim: 1024, sparsity_coeff: 0.1}
layers:
YAML
for spec in mlp_0:0 mlp_6:6 mlp_10:10; do
  name="${spec%%:*}"; num="${spec##*:}"
  hb "train_sae ${name} (clean-only)"
  python -m adv_interp.cli.train_sae --config "${BASE_CONFIG}" --sae-config "${SAE_CONFIG}" \
    --activations-dir "${ACTS}" --output "${CELL}/sae_${name}" \
    --target-layer "encoder.layers.encoder_layer_${num}.mlp"
  FVE=$(python -c "import json;print(round(json.load(open('${CELL}/sae_${name}/sae/sae_health.json'))['reconstruction_fve'],4))")
  cat >> "${PARAMS}" <<YAML
  - name: ${name}
    activations: ${ACTS}
    sae: ${CELL}/sae_${name}/sae/sae.pt
    fve: ${FVE}
YAML
done

# 5. x-vs-z decomposition across the 3 layers.
hb "decomposition (x,z × 3 layers)"
python "${DRIVER}" --params "${PARAMS}" --out "${CELL}/decomp"

# 6. Tag the per-cell CSV with (eps, seed) into the shared cells dir.
hb "write tagged cell CSV"
EPS_LABEL="${EPS_LABEL}" SEED="${SEED}" CELL="${CELL}" CELLS_DIR="${CELLS_DIR}" python - <<'PY'
import csv, os
cell=os.environ["CELL"]; eps=os.environ["EPS_LABEL"]; seed=os.environ["SEED"]
rows=list(csv.DictReader(open(f"{cell}/decomp/decomposition_metrics.csv")))
out=f"{os.environ['CELLS_DIR']}/cell_{eps}_seed{seed}.csv"
with open(out,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["eps","seed","layer","task","representation","roc_auc","roc_auc_std","n"])
    for r in rows:
        w.writerow([eps,seed,r["layer"],r["task"],r["representation"],r["roc_auc"],r["roc_auc_std"],r["n"]])
print("wrote",out,f"({len(rows)} rows)")
PY
hb "DONE"
