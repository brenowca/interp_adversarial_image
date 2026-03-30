#!/usr/bin/env bash
set -euo pipefail

# Magnitude Sweep Experiment: Test FGSM with different epsilon values
# This experiment validates whether the detector responds to adversariality or just magnitude of change

echo "Starting Magnitude Sweep Experiment..."
echo "Testing FGSM attack with epsilon = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]"

# Define epsilons to test
EPSILONS=(001 003 005 010 020 030)
BASE_CONFIG="config/base.yaml"
MODEL_CONFIG="config/model/vit_b16.yaml"
SAE_CONFIG="config/sae/default.yaml"

# Create results directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="outputs/magnitude_sweep_${TIMESTAMP}"
mkdir -p ${RESULTS_DIR}

echo "Results will be saved to: ${RESULTS_DIR}"
echo "----------------------------------------"

# Track metrics for analysis
METRICS_FILE="${RESULTS_DIR}/magnitude_sweep_metrics.csv"
echo "epsilon,attack_success_rate,activation_l2_distance,detector_auc,detector_pr_auc,detector_accuracy" > ${METRICS_FILE}

for eps in "${EPSILONS[@]}"; do
    echo ""
    echo "Processing epsilon = 0.${eps}"
    echo "================================"
    
    ATTACK_CONFIG="config/attack/fgsm_eps_${eps}.yaml"
    SUFFIX="eps_${eps}"
    
    # Check if attack config exists
    if [[ ! -f ${ATTACK_CONFIG} ]]; then
        echo "ERROR: Attack config not found: ${ATTACK_CONFIG}"
        continue
    fi
    
    echo "Step 1/5: Generating attacks..."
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
    
    echo "Completed pipeline for epsilon = 0.${eps}"
done

echo ""
echo "========================================"
echo "Magnitude Sweep Experiment Completed!"
echo "========================================"
echo ""
echo "Results saved in: ${RESULTS_DIR}"
echo ""
echo "Next steps:"
echo "1. Run the analysis notebook: notebooks/07_magnitude_validation.ipynb"
echo "2. Check if detector AUC correlates with epsilon (trivial) or remains high regardless (genuine detection)"
echo "3. Compare attack success rates vs detector performance"
echo ""
echo "Expected outputs per epsilon:"
echo "- attacks_eps_XXX/: Generated attack batches"
echo "- activations_eps_XXX/: Model activations"  
echo "- sae_eps_XXX/: SAE weights and latents"
echo "- detector_eps_XXX/: Detector weights and metrics"
echo "- eval_eps_XXX/: Final evaluation metrics"
echo ""
echo "Key validation criterion:"
echo "If detector AUC ~1.0 for all epsilons (including weak attacks), suggests genuine adversarial detection."
echo "If detector AUC correlates with epsilon strength, suggests trivial 'magnitude detection'."