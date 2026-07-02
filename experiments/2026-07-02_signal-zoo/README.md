# 2026-07-02_signal-zoo — Fase 5.2 signal zoo (@ε=0.004, mlp_10)

The C&W-style move: test the *family* of SAE-detection signals under ONE protocol
(grouped-CV, per-family, matched-L2 measured), not a single method. Version of
C&W-2017 Table 1 for SAE detection.

## Signals

| id | signal | where | source |
|---|---|---|---|
| S1–S5 | logistic on `x / z / x̂ / r / ‖r‖` | decomp CSV | READ from `2026-06-30_decomp-eps0004` |
| S6 | cosine to clean centroid (`x`) | new | dense SAEgis baseline |
| S7 | logistic on per-feature firing frequency | new | rare-feature / overlap proxy (Fase 4.1) |
| S8 | Mahalanobis on `x` | new | Lee 2018 (= 5.1b) |
| N1/N2 | MLP (non-linear) on `x` / `z` | new | 5.1c |
| N3 | logistic on max-pooled `x` (non-mean-pooled) | new | 5.1c |

Estimators live in `src/adv_interp/detection/signals.py` (single source; the frozen
`grouped_cv_auc` in `evaluation.py` is untouched). Driver: `zoo_signals.py`.

## Reuse (frozen; CPU-only, no GPU, no re-attack)

Activations: `2026-06-30_decomp-eps0004/outputs/acts_mlp10` (clean + fgsm + 4 matched
`benign_*` + 4 control `ctrl_*` + stego). SAE: ε=0.004 clean-only. L2: from
`2026-06-29_h2-v2-eps0004/.../metrics.json` (`l2_report`).

## Run

```
sbatch experiments/2026-07-02_signal-zoo/sbatch/job.sh
```

Output → `outputs/zoo/zoo_metrics.csv` `{signal, family, eps, roc_auc, roc_auc_std,
l2_measured, n}`. CPU, ~0 GPU-h. Incremental CSV (timeout-safe).

## Status

- [ ] submitted / running / done.

Note: ε=0.012 column and the S6–S8 at more layers/seeds come with Fase 5.3 (gap
robustness); this run is the ε=0.004 / mlp_10 slice.
