# adv_interpretability

A research scaffold for studying interpretability of adversarial and steganographic attacks on vision/VLM models using sparse autoencoders (SAEs). The code is organized to keep training logic in Python modules/CLIs, with notebooks reserved for analysis and plotting of saved artifacts.

## Repository layout
- `src/adv_interp/` — core package (data, models, attacks, SAEs, detectors, analysis, utils, CLIs).
- `config/` — YAML configs for datasets, models, attacks, and SAE variants.
- `scripts/` — convenience shell wrappers for end-to-end steps.
- `notebooks/` — analysis/visualization only (no training logic).
- `outputs/` — run outputs (attacks, activations, SAEs, detectors, figures).

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .          # or: pip install -e ".[dev]" for linting/notebook extras
```

## End-to-end pipeline
1) **Generate attacks** (`adv_interp.cli.generate_attacks`):  
   - Loads dataset + model.  
   - Saves clean images plus adversarial (FGSM/PGD) and stego-text variants to `outputs/runs/<run>/attacks/`.

2) **Collect activations** (`adv_interp.cli.collect_activations`):  
   - Loads saved attack batches.  
   - Registers forward hooks on configured layers.  
   - Saves activations per layer to `outputs/runs/<run>/activations/`.

3) **Train SAEs** (`adv_interp.cli.train_sae`):  
   - Loads activations, trains a sparse autoencoder, saves weights/logs to `outputs/runs/<run>/sae/`.

4) **Train detectors** (`adv_interp.cli.train_detector`):  
   - Encodes activations with the SAE (latents) and trains a logistic/MLP detector to separate clean vs attacked.  
   - Saves detector weights/metrics to `outputs/runs/<run>/detector/`.

5) **Evaluate detectors** (`adv_interp.cli.evaluate_detector`):  
   - Loads held-out latents + detector weights, computes ROC/PR/acc metrics, saves to the run directory.

```bash
SUFFIX=run

# 1) Generate attacks
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attack-config config/attack/fgsm.yaml \
  --output outputs/runs/attacks_${SUFFIX}

# 2) Collect activations (labels included)
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attacks-dir outputs/runs/attacks_${SUFFIX}/attacks \
  --output outputs/runs/activations_${SUFFIX}

# 3) Train SAE and save latents+labels
python -m adv_interp.cli.train_sae \
  --config config/base.yaml \
  --sae-config config/sae/default.yaml \
  --activations-dir outputs/runs/activations_${SUFFIX}/activations \
  --output outputs/runs/sae_${SUFFIX} \
  --save-latents

# 4) Train detector on saved latents
python -m adv_interp.cli.train_detector \
  --config config/base.yaml \
  --latents-dir outputs/runs/sae_${SUFFIX}/latents \
  --output outputs/runs/detector_${SUFFIX} \
  --clean-substrings clean

# 5) Evaluate detector
python -m adv_interp.cli.evaluate_detector \
  --config config/base.yaml \
  --latents outputs/runs/sae_${SUFFIX}/latents \
  --detector outputs/runs/detector_${SUFFIX}/detector.pt \
  --detector-type logistic \
  --output outputs/runs/eval_${SUFFIX} \
  --clean-substrings clean
```

## What each script does
- `python -m adv_interp.cli.generate_attacks --config ... --model-config ... --attack-config ...`  
  Builds a model + dataloader, runs selected attacks, and saves clean/adv/stego batches (`.pt` files with `images`, `labels`). Supports multiple attackers (FGSM, PGD) plus stego overlay.

- `python -m adv_interp.cli.collect_activations --config ... --model-config ... --attacks-dir ...`  
  Iterates saved batches, runs the model forward with hooks on `model.target_layers`, and saves activations per batch/layer.

- `python -m adv_interp.cli.train_sae --config ... --sae-config ... --activations-dir ...`  
  Loads activations, trains a sparse autoencoder (linear encoder/decoder + L1 sparsity), and writes `sae.pt`.

- `python -m adv_interp.cli.train_detector --config ... --latents-dir ...`  
  Trains a detector on SAE latents (binary labels clean vs attacked). Supports logistic regression or a small MLP.

- `python -m adv_interp.cli.evaluate_detector --config ... --latents ... --detector ...`  
  Evaluates a saved detector on latents, outputs ROC-AUC/PR-AUC/accuracy.

## Adversarial and stego attacks (details)
- **FGSM (`attacks/fgsm.py`)**  
  One-step sign attack: `x_adv = clip(x + eps * sign(∇_x CE(model(x), y)))`, clamped to `[0,1]`. Configurable `epsilon`.

- **PGD (`attacks/pgd.py`)**  
  Iterative projected attack within an L∞ ball: random start (optional), repeated gradient sign steps with step size `alpha`, projection to `|x_adv - x| <= epsilon`, clamp to `[0,1]`. Configurable `epsilon`, `steps`, `step_size`, `random_start`.

- **Stego text (`attacks/stego_text.py`)**  
  Low-contrast text overlay simulating watermark/steganography. Parameters: `text`, `opacity`, `font_size`, `position` (center/corners), `color`. Uses PIL to alpha-composite text on each image; returns tensors.

Attack configs live in `config/attack/*.yaml` and are merged with the base config at runtime.

## Running examples
```bash
# Generate FGSM attacks with ViT-B/16
python -m adv_interp.cli.generate_attacks \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attack-config config/attack/fgsm.yaml

# Collect activations for saved attacks
python -m adv_interp.cli.collect_activations \
  --config config/base.yaml \
  --model-config config/model/vit_b16.yaml \
  --attacks-dir outputs/runs/<run_id>/attacks

# Train SAE on collected activations
python -m adv_interp.cli.train_sae \
  --config config/base.yaml \
  --sae-config config/sae/default.yaml \
  --activations-dir outputs/runs/<run_id>/activations/fgsm
```

## Notes and tips
- Prefer GPU for attack generation, activation collection, and training scripts; CPU is fine for notebooks/plots or tiny smoke tests.
- Adjust datasets/models via YAML under `config/`. Add new attack/model/detector variants by extending the corresponding modules and configs.
- Outputs under `outputs/runs/` are timestamped; figures can be stored in `outputs/figures/`.
