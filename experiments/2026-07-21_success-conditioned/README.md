# 2026-07-21_success-conditioned — E3: success rates + success-conditioned AUC

**Question (EXPERIMENT_PLAN_ATTACKS.md §E3, [EXPLORATORY]).** At each FGSM ε,
split the adversarial examples into {successful, unsuccessful} (did the attack
flip THIS image's prediction: clean-correct ∧ attack-wrong) and compute detection
AUC separately on each subset vs clean. If AUC is indistinguishable between the
two subsets at the same ε, the detector reads magnitude, not the attack's
functional effect — the magnitude reading wins directly.

**Power caveat (I-3).** Only the mid-ε band has both subsets with adequate n
(low ε: almost nothing flips; high ε: almost everything flips). The `powered`
flag requires n ≥ 30 per subset; outside the powered band, descriptive only.

## What changed vs prior runs
Nothing regenerated — pure analysis over the 2026-06-23 corrected-rerun H1 sweep
plus one model-forward pass (per-example flips). New library units used for the
first time: `analysis.success_conditioning` (per_example_flips,
success_conditioned_auc) and `detection.scores.grouped_cv_scores` (out-of-fold
per-example scores, same grouped-CV protocol as the frozen `grouped_cv_auc`).

## Protocol
Per ε ∈ {0.002, 0.004, 0.008, 0.012}:
1. Flips: model forward (ViT-B/16 + May head) on saved clean + fgsm image
   batches, paired by lexicographic batch order (the pipeline's order).
2. Scores: `grouped_cv_scores` on SAE z-latents, clean vs fgsm, groups keyed to
   source image (clean_i / fgsm_i same fold), k=5, standardized, converged
   logistic. Every example scored once, out-of-fold.
3. `success_conditioned_auc(score, y, flipped, min_n=30)`.

Alignment guards: clean/fgsm attack labels identical per batch; latent labels
(clean and fgsm) identical to attack labels; out-of-fold scores cover every row
exactly once. `auc_all_oof` cross-checked against the canonical
`eval/metrics.json` roc_auc_mean per ε (context, not citable replacement).

## Reuse
- `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/<eps>/attacks/attacks/{clean,fgsm}` — images+labels
- `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/<eps>/sae/latents/{clean,fgsm}` — z-latents
- `outputs/checkpoints/vit_b16_cifar10.pt` — May head (val_acc 0.952)

## Run
```
sbatch experiments/2026-07-21_success-conditioned/sbatch/job.sh
```
Smoke (ε=0.004, 4 batches/side) runs first inside the same job; `set -e` stops
before the full pass on smoke failure.

## Status
- [x] Scaffolded (driver, sbatch, params)
- [ ] Submitted (job: TBD)
- [ ] Smoke passed (in-job; `outputs/smoke/`)
- [ ] Full run completed
- [ ] Results table filled

## Results
_Pending — to be filled from `outputs/success_conditioned.csv` after the job
completes. Columns: eps, flip_rate, auc_success, n_success, auc_fail, n_fail,
powered, auc_all_oof, auc_canonical_mean._
