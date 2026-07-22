# 2026-07-21_mahalanobis — E8: Mahalanobis-on-raw-activations baseline (Lee et al. 2018)

**Plan:** `EXPERIMENT_PLAN_ATTACKS.md` §E8 (PRE — "mandatory" in `RELATED_WORK.md`).

## Question
Does the reviewer's classical OOD baseline — a class-conditional Gaussian + Mahalanobis
distance on mean-pooled **raw** activations `x` — reproduce the logistic-probe-on-`x`
AUC pattern across layers and families, under the SAME frozen grouped-CV protocol? If a
generic off-manifold distance lands where the trained linear probe lands everywhere,
that is independent support for the generic-displacement reading (the detector reads
`‖Δx‖`, not adversarial meaning).

## What changed vs prior runs
Nothing regenerated. This reuses FROZEN activations and imports the estimator
UNMODIFIED. It swaps the logistic head (`grouped_cv_auc`) for
`grouped_cv_mahalanobis` on the *same* mean-pooled `x`, same clean-vs-family tasks,
same source-image grouping.

## Protocol
- Feature: `x = activation.mean(dim=tokens)` (768-dim), exactly the decomposition's `x`.
- Estimator: `adv_interp.detection.signals.grouped_cv_mahalanobis` (fit clean mean+cov
  on TRAIN-fold clean rows; score = squared Mahalanobis distance; shrinkage 1e-3).
- Grouped 5-fold CV, group = source-image id (clean_i and family_i share a fold).
- Sources:
  - **decomp** mlp_10, ε=0.004: clean vs {fgsm, benign_*, ctrl_*, stego}.
  - **gap** mlp_0/6/10, ε∈{0.002,0.004}, seeds 42..46: clean vs {fgsm, benign_*}.
    Mahalanobis AUC averaged over the 5 seeds; `maha_std` = std ACROSS seeds.

## Reference (logit-x, from frozen CSVs — apples-to-apples foil)
- decomp: `experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv`
  (`representation == x`). mlp_10/ε=0.004: fgsm 0.9888, blur 0.9231, noise 0.6725,
  dropout 0.7052.
- gap: `experiments/2026-07-02_gap-robustness/outputs/cells/cell_*.csv`
  (`representation == x`), averaged over the same seeds.

## Reuse block (no re-attack / no SAE / no model / no GPU)
- `experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10/` (mlp_10, ε=0.004).
- `experiments/2026-07-02_gap-robustness/outputs/runs/cell_{0002,0004}_seed{42..46}/acts/activations/` (mlp_0/6/10).

## Run
```
sbatch experiments/2026-07-21_mahalanobis/sbatch/job.sh
```
CPU-only, tupi/poti/cidia, 32G, ≤1h. Read-only over frozen activations; runs from the
source-repo working tree at SHA `643dd6c` (driver is the untracked experiment file).

## Gate
None (this is a baseline/anchor, not a pre-registered gate). Reported plainly:
maha_auc vs logit_auc_ref per (source, eps, layer, family), delta = maha − logit.

## Status
- [x] scaffold + driver written; `bash -n` + `py_compile` clean
- [x] submitted (jobid: 806206)
- [ ] COMPLETED — fill Results

## Results
`outputs/maha_vs_logit.csv` (summary) + `outputs/maha_gap_per_seed.csv` (per-seed).

_(filled after completion)_
