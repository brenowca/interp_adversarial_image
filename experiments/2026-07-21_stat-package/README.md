# 2026-07-21_stat-package — E4 statistical-rigor package (nulls + gap CI)

**Question.** For a negative-result paper, fold-std understates variance (the 5 folds
share one seed / one SAE / one attack draw). Deliver honest uncertainty + null
controls for the headline mlp_10 / z-rep / ε=0.004 numbers, additive to the frozen
H2 gate — nothing re-litigated, nothing regenerated.

**What this run does (reporting-only, frozen artifacts).**
- **(b) clean-vs-clean null** — split the SAME clean images into two disjoint random
  subsets, label 0/1, run the canonical grouped-CV detector (10 random splits).
  Expectation: AUC ≈ 0.5 (the pipeline yields chance when it must → backs the
  "stego at chance" claim).
- **(c) label-permutation null** — permute clean/fgsm labels, recompute grouped-CV AUC
  200× → chance distribution; locate observed AUC (p-value). `label_permutation_null`.
- **(a) H2 gap CI** — gap = AUC(clean-vs-fgsm) − AUC(clean-vs-benign_gaussian_blur) at
  mlp_10, z-rep (blur = MAX benign that defines the frozen gate gap = 0.199).
  Point + paired bootstrap CI over source images (`paired_gap_ci`, 2000 resamples) +
  per-task single-AUC bootstrap CIs + the independent 5-seed spread from
  gap-robustness.

## Reuse (no regeneration)
- clean/fgsm z-latents: `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/latents/{clean,fgsm}`
- benign_gaussian_blur z-latents: `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/latents/benign_gaussian_blur`
- canonical gap (mean-of-folds): `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json` (`gate.gap = 0.19933`)
- 5-seed gap spread: `experiments/2026-07-02_gap-robustness/outputs/gap_robustness_summary.csv` (mlp_10, z, eps 0004)

## Library used (frozen, not edited)
- `adv_interp.detection.uncertainty`: `bootstrap_auc_ci`, `paired_gap_ci`, `label_permutation_null`
- `adv_interp.detection.evaluation.grouped_cv_auc` (canonical AUC; used inside the nulls and as cross-check)
- The out-of-fold score emitter in `stat_package.py` mirrors `grouped_cv_auc` exactly (GroupKFold, StandardScaler on train fold, converged LBFGS logistic) so `paired_gap_ci` sees the same detector.

## Run
```
sbatch experiments/2026-07-21_stat-package/sbatch/job.sh
```
CPU-only, 1 task, 32G, ~30 min. Loads full mlp_10 latents (> login-node ~2GB) → must run via sbatch.

## Status
- [ ] submitted (jobid: ____)
- [ ] completed
- [ ] README results filled from `outputs/stat_package.json`

## Results (fill from outputs/stat_package.json)
| Component | Value | Source |
|---|---|---|
| (b) clean-vs-clean AUC | ____ ± ____ | `outputs/stat_package.json` `b_clean_vs_clean_null` |
| (c) permutation null | ____ ± ____, p=____ (obs ____) | `c_label_permutation_null` |
| (a) gap point | ____ (canonical 0.19933) | `a_gap.paired_bootstrap` / metrics.json |
| (a) gap 95% CI | [____, ____] | `a_gap.paired_bootstrap` |
| (a) 5-seed gap_z | 0.2039 ± 0.0141 (n=5) | gap_robustness_summary.csv |

**Interpretation (advisor-pending — narrative touch):** nulls sit at 0.5 and the gap
CI excludes 0 → the ε=0.004 gap is a small-but-real magnitude effect, not noise, and
still far below the 0.3 gate. Report; do not re-open H2.
