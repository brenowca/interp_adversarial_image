# adv_interpretability

A lightweight research scaffold for studying interpretability of adversarial and steganographic attacks on vision/VLM models using sparse autoencoders.

## What's inside
- Modular Python package `adv_interp` for data, models, attacks, SAEs, detectors, and analysis utilities.
- CLI entrypoints for each stage of the pipeline (attack generation → activation collection → SAE training → detector training/evaluation).
- YAML configs for reproducible experiments and easy variant swapping.
- Notebooks kept for analysis/visuals only; core logic stays in the package.

## Quickstart
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Generate attacks (example):
   `python -m adv_interp.cli.generate_attacks --config config/base.yaml --model-config config/model/vit_b16.yaml --attack-config config/attack/fgsm.yaml`

More pipeline examples live in `scripts/`.
