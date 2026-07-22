# 2026-07-22_collapse-e5 — E5: the title figure (score↔‖Δx‖ collapse)

**Question (E5, EXPERIMENT_PLAN_ATTACKS.md §E5).** Is the detector score a
**family-blind function of activation displacement ‖Δx‖**? At *equal* ‖Δx‖, do benign
and adversarial examples receive the *same* score? If the per-family curves **collapse**
onto one → the detector reads magnitude, not adversarialness (the thesis). This is
**not** a correlation test: "score rises with ‖Δx‖" is tautological for a magnitude
detector; the informative content is collapse vs family-separation.

**[EXPLORATORY].** Consumes E1 (`2026-07-22_h2-matched-dx`), which made the test
possible by matching the four benign families' ‖Δx‖ to FGSM's (≈2.0 @ mlp_10). Before
E1, benigns sat at 0.19–0.59 vs FGSM 2.0 — supports never overlapped, so a collapse
test was meaningless. Realized mean ‖Δx‖ @ mlp_10: fgsm 2.00, benigns 1.78–2.11
(overlapping supports, per E1 `h2_matched_dx_summary.json`).

## Method (ONE detector — the key requirement)

- Train **ONE** clean-vs-fgsm logistic detector on mean-pooled SAE latents `z`
  (standardized), scored by **held-out grouped k-fold CV** (k=5, source-keyed) via
  `adv_interp.detection.scores.grouped_cv_scores`. clean_i / fgsm_i share a group id
  → no image leaks across folds.
- **Benigns are scored out-of-sample by the SAME detector.** GroupKFold is
  deterministic given the groups, so the folds are replicated and each benign example
  is scored by the fold-model that **held out its source image**. Every example (clean,
  fgsm, each benign) is scored exactly once by a clean-vs-fgsm model that never saw its
  source. **Benigns never enter the detector's training.** The replicated fold loop's
  clean/fgsm test scores are cross-checked against `grouped_cv_scores` (alignment guard,
  must match to float precision).
- Pair each perturbed example's score with its per-example ‖Δx‖ (E1 `displacement.csv`,
  layer=mlp_10) by `source_idx`. Pool fgsm + 4 benigns → `(dx_norm, score, family)`.
- `adv_interp.analysis.collapse_test.{collapse_test,plot_collapse}`: nested F-test,
  reduced `score~poly(‖Δx‖)` vs full `+family`. `family_adds_power=True` → families
  separate beyond ‖Δx‖ (collapse NOT supported); `False` → collapse (thesis supported).

Read-only, CPU-only. No model, no GPU, no re-attack, no SAE retrain. Estimators
imported unmodified from `src`; code pinned at `SOURCE_SHA` via git worktree.

## Reuse

- `experiments/2026-07-22_h2-matched-dx/outputs/runs/lat_mlp_10/latents/{clean,fgsm,benign_*}/latents_all.pt`
  — mean-pooled SAE latents `z` (1600/family, 1024-dim).
- `experiments/2026-07-22_h2-matched-dx/outputs/displacement.csv` — per-example ‖Δx‖
  (filtered to `layer=mlp_10`).

## Run

```bash
sbatch experiments/2026-07-22_collapse-e5/sbatch/job.sh
```

Outputs → `outputs/`: `metrics.json` (verdict + per-family mean score + sanity guards),
`collapse_table.csv` (the plotted object), `collapse_e5_mlp_10.png` (the figure).

## Status

- [x] submitted (jobid: 806642; first attempt 806639 failed on a too-strict guard — see note)
- [x] completed (COMPLETED, 1:48 wall, tupi1)
- [x] README Results filled + RESEARCH_LOG entry drafted (interpretation advisor-pending)

**Note on the failed first attempt (806639).** The alignment guard tripped
(`max|Δ|=0.05` between the replicated benign-fold models and `grouped_cv_scores`).
Cause: `grouped_cv_scores` upcasts `X` to float64 internally while the driver kept the
latents as float32 (`.float()`), so lbfgs converged to slightly different models. Fixed
by loading latents as float64; re-run 806642 has `fold_replication_max_abs_diff=0.0`.

## Results

| quantity | value | source |
|---|---|---|
| collapse verdict (`family_adds_power`) | **True** — families separate beyond ‖Δx‖ (NOT collapse) | `outputs/metrics.json` |
| p_value / Δr² | p=0.0 / Δr²=0.373 (F=1204, n=8000) | `outputs/metrics.json` |
| single clean-vs-fgsm detector AUC(z) | 0.9325 (cross-check E1 z fgsm 0.933 ✓) | `outputs/metrics.json` |
| sanity | label_alignment_ok=True; fold_replication_ok=True (Δ=0.0) | `outputs/metrics.json` |
| per-family mean score @ matched ‖Δx‖ [1.8,2.2] (‖Δx‖≈1.98) | fgsm **0.877**, gaussian_noise **0.890**, random_dropout **0.519**, jpeg **0.291**, gaussian_blur **0.206** | `outputs/metrics.json` |
| figure | curves clearly separated (fgsm+noise high, blur/jpeg/dropout low) | `outputs/collapse_e5_mlp_10.png` |

**Read (advisor-pending).** At matched ‖Δx‖≈2.0 the family curves **do not collapse**:
the clean-vs-fgsm detector scores FGSM (0.88) and gaussian_noise (0.89) alike but scores
blur (0.21), jpeg (0.29) and dropout (0.52) much lower. So this detector's score is
**not** a family-blind function of activation displacement at mlp_10 — it reads a
family-specific direction/structure beyond pure magnitude (thesis NOT supported at this
layer, by this test). Nuance for the narrative: FGSM's nearest neighbour on the curve is
a *benign* family (gaussian_noise), not a separate adversarial cluster — the split is
"noise-like vs smooth/structured perturbations", not "adversarial vs benign".
