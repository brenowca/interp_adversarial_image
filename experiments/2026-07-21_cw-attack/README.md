# 2026-07-21 — Carlini-Wagner L2 minimal-norm attack (E7)

**Plan:** `EXPERIMENT_PLAN_ATTACKS.md` §E7 (Tier 2). **Label:** [EXPLORATORY].

## Question
CW-L2 is the only *successful* candidate for the **low-input-norm adversarial**
cell of the design matrix (§0). It replaces stego as the low-input-norm anchor
(stego is not functionally adversarial; CW flips labels). We measure, on the same
1600 CIFAR source images at the canonical layer `mlp_10`:
- CW **success rate** (≈100% by construction) + attack accuracy;
- realized **input-L2** distribution (normalized-space, comparable to FGSM 6.85 @
  ε=0.004; and pixel-space, CW's own objective);
- **detection AUC** (SAE latents `z`, grouped-CV clean-vs-cw);
- per-image **‖Δx‖** activation displacement at `mlp_10` — *the thesis variable*.

## Pre-stated expectations (E7, activation-space, declared before running)
- **(a) thesis-supporting:** CW flips ≥95% with ‖Δx‖ small (below benign range) and
  AUC ≤ ~0.6 at every layer → a real attack the detector cannot see.
- **(b) thesis-falsifying:** ‖Δx‖ small AND AUC ≥ ~0.8 → structure visible beyond
  displacement; conclusion changes (criterion untouched).
- **(c) amplification:** input-L2 tiny but ‖Δx‖ large and CW detectable → consistent
  with the thesis about *what* the detector reads, a finding about *where*
  displacement comes from. Not a falsification.

## What changed vs prior runs
- New attack family `cw` (torchattacks CW-L2, `config/attack/cw.yaml`,
  `attacks/carlini_wagner.py`). CW returns NORMALIZED images like fgsm/pgd.
- Reuses the clean-only ε=0.004 SAE (mlp_10) from
  `experiments/2026-06-23_corrected-rerun/.../0004/sae/sae/sae.pt` — encode-only.
- CW is iterative (50 steps) → generation is the slow stage (~20-40 min @ 1600 imgs).

## Protocol (sbatch/job.sh, SHA-pinned)
generate_attacks (cw) → collect_activations (mlp_10+mlp_11) → compute_asr (cw) →
encode_latents (reused SAE) → evaluate_detector (grouped-CV) → compute_displacement
(clean-vs-cw ‖Δx‖ @ mlp_10) → realized input-L2 (norm+pixel) + summaries.

## Run
```
# Smoke (3 batches = 96 imgs): confirms end-to-end + that CW flips labels.
sbatch --export=ALL,MAX_BATCHES=3,RUN_TAG=smoke experiments/2026-07-21_cw-attack/sbatch/job.sh
# Full (50 batches = 1600 imgs):
sbatch experiments/2026-07-21_cw-attack/sbatch/job.sh
```

## Reuse block
- SAE: `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt`
  (clean-only, mlp_10, input_dim=768 latent_dim=1024).

## Status
- [ ] smoke (MAX_BATCHES=3) — CW generation + collect + ASR + displacement end-to-end;
      attack_accuracy drops hard
- [ ] full (MAX_BATCHES=50)
- [ ] fill Results table + draft RESEARCH_LOG.md entry (interpretation advisor-pending)

## Results (fill from files under `outputs/full/`)
| Metric | Value | Source |
|---|---|---|
| CW ASR / attack_acc / clean_acc | — | `outputs/full/asr_cw.json` |
| CW detection AUC (SAE-z, mlp_10) | — | `outputs/full/eval/metrics.json` |
| CW input-L2 (normalized mean) | — | `outputs/full/cw_input_l2.json` |
| CW input-L2 (pixel mean) | — | `outputs/full/cw_input_l2.json` |
| CW ‖Δx‖ mlp_10 (mean±std) | — | `outputs/full/displacement_summary.json` |
| stego AUC (ref cross-check) | — | `outputs/full/eval/metrics.json` |
| **Design-matrix cell (a/b/c)** | — | (from AUC vs ‖Δx‖ vs FGSM~2.0 / benign 0.19-0.59) |
