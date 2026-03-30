#!/usr/bin/env bash
set -euo pipefail

# Benign Perturbations Experiment: Test detector response to non-adversarial perturbations
# This experiment validates whether the detector specifically detects adversariality vs any perturbation

echo "Starting Benign Perturbations Experiment..."
echo "Testing detector on non-adversarial perturbations vs FGSM attacks"

# Define perturbation types to test
PERTURBATIONS=("gaussian_noise" "gaussian_blur" "jpeg_compression" "random_dropout")
BASE_CONFIG="config/base.yaml"
MODEL_CONFIG="config/model/vit_b16.yaml"
SAE_CONFIG="config/sae/default.yaml"
FGSM_CONFIG="config/attack/fgsm.yaml"

# Create results directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="outputs/benign_perturbations_${TIMESTAMP}"
mkdir -p ${RESULTS_DIR}

echo "Results will be saved to: ${RESULTS_DIR}"
echo "----------------------------------------"

# Track metrics for analysis
METRICS_FILE="${RESULTS_DIR}/benign_perturbations_metrics.csv"
echo "perturbation_type,detector_auc,detector_pr_auc,detector_accuracy" > ${METRICS_FILE}

echo ""
echo "First, running FGSM baseline for comparison..."
echo "============================================="

# Run FGSM attack as baseline
SUFFIX="fgsm_baseline"
echo "Step 1/5: Generating FGSM attacks..."
python -m adv_interp.cli.generate_attacks \
  --config ${BASE_CONFIG} \
  --model-config ${MODEL_CONFIG} \
  --attack-config ${FGSM_CONFIG} \
  --output ${RESULTS_DIR}/attacks_${SUFFIX} \
  --max-batches 5

echo "Step 2/5: Collecting activations..."
python -m adv_interp.cli.collect_activations \
  --config ${BASE_CONFIG} \
  --model-config ${MODEL_CONFIG} \
  --attacks-dir ${RESULTS_DIR}/attacks_${SUFFIX}/attacks \
  --output ${RESULTS_DIR}/activations_${SUFFIX}

echo "Step 3/5: Training SAE and saving latents..."
python -m adv_interp.cli.train_sae \
  --config ${BASE_CONFIG} \
  --sae-config ${SAE_CONFIG} \
  --activations-dir ${RESULTS_DIR}/activations_${SUFFIX}/activations \
  --output ${RESULTS_DIR}/sae_${SUFFIX} \
  --save-latents

echo "Step 4/5: Training detector..."
python -m adv_interp.cli.train_detector \
  --config ${BASE_CONFIG} \
  --latents-dir ${RESULTS_DIR}/sae_${SUFFIX}/latents \
  --output ${RESULTS_DIR}/detector_${SUFFIX} \
  --clean-substrings clean

echo "Step 5/5: Evaluating detector..."
python -m adv_interp.cli.evaluate_detector \
  --config ${BASE_CONFIG} \
  --latents ${RESULTS_DIR}/sae_${SUFFIX}/latents \
  --detector ${RESULTS_DIR}/detector_${SUFFIX}/detector.pt \
  --detector-type logistic \
  --output ${RESULTS_DIR}/eval_${SUFFIX} \
  --clean-substrings clean

echo ""
echo "Now testing benign perturbations..."
echo "=================================="

for perturbation in "${PERTURBATIONS[@]}"; do
    echo ""
    echo "Processing perturbation: ${perturbation}"
    echo "---------------------------------------"
    
    ATTACK_CONFIG="config/attack/benign_${perturbation}.yaml"
    SUFFIX="benign_${perturbation}"
    
    # Check if attack config exists
    if [[ ! -f ${ATTACK_CONFIG} ]]; then
        echo "ERROR: Attack config not found: ${ATTACK_CONFIG}"
        continue
    fi
    
    echo "Step 1/5: Generating benign perturbations..."
    python -m adv_interp.cli.generate_attacks \
      --config ${BASE_CONFIG} \
      --model-config ${MODEL_CONFIG} \
      --attack-config ${ATTACK_CONFIG} \
      --output ${RESULTS_DIR}/attacks_${SUFFIX} \
      --max-batches 5
    
    echo "Step 2/5: Collecting activations..."
    python -m adv_interp.cli.collect_activations \
      --config ${BASE_CONFIG} \
      --model-config ${MODEL_CONFIG} \
      --attacks-dir ${RESULTS_DIR}/attacks_${SUFFIX}/attacks \
      --output ${RESULTS_DIR}/activations_${SUFFIX}
    
    echo "Step 3/5: Training SAE and saving latents..."
    python -m adv_interp.cli.train_sae \
      --config ${BASE_CONFIG} \
      --sae-config ${SAE_CONFIG} \
      --activations-dir ${RESULTS_DIR}/activations_${SUFFIX}/activations \
      --output ${RESULTS_DIR}/sae_${SUFFIX} \
      --save-latents
    
    echo "Step 4/5: Training detector..."
    python -m adv_interp.cli.train_detector \
      --config ${BASE_CONFIG} \
      --latents-dir ${RESULTS_DIR}/sae_${SUFFIX}/latents \
      --output ${RESULTS_DIR}/detector_${SUFFIX} \
      --clean-substrings clean
    
    echo "Step 5/5: Evaluating detector..."
    python -m adv_interp.cli.evaluate_detector \
      --config ${BASE_CONFIG} \
      --latents ${RESULTS_DIR}/sae_${SUFFIX}/latents \
      --detector ${RESULTS_DIR}/detector_${SUFFIX}/detector.pt \
      --detector-type logistic \
      --output ${RESULTS_DIR}/eval_${SUFFIX} \
      --clean-substrings clean
    
    echo "Completed pipeline for perturbation: ${perturbation}"
done

echo ""
echo "=========================================="
echo "Benign Perturbations Experiment Completed!"
echo "=========================================="
echo ""
echo "Results saved in: ${RESULTS_DIR}"
echo ""
echo "Next steps:"
echo "1. Run the analysis notebook: notebooks/08_benign_perturbations.ipynb"
echo "2. Compare detector AUC between FGSM and benign perturbations"
echo "3. If detector AUC is high for FGSM but low for benign perturbations → genuine adversarial detection"
echo "4. If detector AUC is high for both → trivial 'change detection'"
echo ""
echo "Expected comparison:"
echo "- FGSM baseline: High detector AUC (~0.99)"
echo "- Gaussian noise: Lower detector AUC (if genuine detection)"
echo "- Gaussian blur: Lower detector AUC (if genuine detection)"  
echo "- JPEG compression: Lower detector AUC (if genuine detection)"
echo "- Random dropout: Lower detector AUC (if genuine detection)"
echo ""
echo "Key validation criterion:"
echo "Detector should distinguish between adversarial perturbations (FGSM) and benign perturbations."
echo "High AUC for adversarial + Low AUC for benign = Genuine adversarial introspection ✓"
echo "High AUC for both = Trivial change detection ✗"