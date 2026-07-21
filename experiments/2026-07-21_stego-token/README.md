# 2026-07-21 — E9: token-resolved probe on stego (defends L4)

## Question
Is stego's chance-level detection AUC a real signal-absence, or a **mean-pooling
artifact**? Mean-pool dilutes a localized watermark by 1/T (T=197 tokens). If stego
stays undetectable without pooling (CLS / max-over-tokens / best-per-token), **L4 is
safe**. If it becomes detectable, **L4 must be rescoped** to the pooled instrument
(and CW carries the low-displacement anchor alone).

## What changed vs prior runs
Same frozen clean/stego activations as the decomposition (mlp_10, ε=0.004); instead
of only mean-pooling, we probe CLS token, max-over-tokens, and each token position
separately, all through the FROZEN `grouped_cv_auc`.

## Protocol
- Reuse (no re-attack, no re-collect): `experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10/{clean,stego}`
  (symlinks to `2026-06-23_corrected-rerun/.../0004/activations/activations/{clean,stego}`),
  raw token-resolved activations `(1600, 197, 768)` at `encoder.layers.encoder_layer_10.mlp`.
- Library: `adv_interp.analysis.token_probe.{token_features,token_resolved_auc}` (Unit D),
  frozen eval `adv_interp.detection.evaluation.grouped_cv_auc` (k=5, grouped by source image).
- Views (all on raw x, one code path): meanpool, cls (token 0), maxpool, per-token scan (197 positions → best).

## Baseline
Mean-pool stego AUC on raw x = **0.5423** (`2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv`,
row `mlp_10,clean_vs_stego,x`). The zoo/decomp 0.519 is the SAE-latent `z` representation,
a different feature space — meanpool here (raw x) is the apples-to-apples baseline.

## Gate (verdict rule)
- **L4 safe**: cls, maxpool, and best-per-token all stay ~chance (≈ meanpool baseline, no
  material lift above ~0.55).
- **L4 needs rescoping**: any non-pooled view becomes materially detectable
  (clearly above the meanpool baseline / above ~0.6).

## Run
```
sbatch experiments/2026-07-21_stego-token/sbatch/job.sh
```
CPU-only, read-only over frozen activations. SHA-pinned worktree @ `643dd6c`.

## Status
- [x] scaffold + driver + sbatch (`bash -n`, `py_compile` OK)
- [x] single-batch local sanity (shape (32,197,768), key resolves to encoder_layer_10.mlp)
- [x] submitted — job 806204 (cancelled: serial 197-token scan too slow); resubmitted job 806219
- [x] completed — job 806219, ~3.5 min wall on cidia

## Results (clean vs stego, mlp_10, ε=0.004, n=3200, k=5 grouped CV)
Source: `outputs/token_probe_metrics.json` (job 806219)

| view | ROC-AUC | vs meanpool baseline |
|---|---|---|
| meanpool (baseline x) | 0.5422 ± 0.0057 | — (matches decomp x=0.5423) |
| cls token (token 0) | 0.5174 ± 0.0015 | −0.025 |
| maxpool | 0.5118 ± 0.0053 | −0.030 |
| **best-per-token (token 5)** | **0.6668 ± 0.0095** | **+0.125** |

Per-token scan: median AUC across all 197 tokens = 0.508 (chance). Signal is a
**contiguous cluster on the first ~6 patch tokens**, not a lone selection-max spike:
token 5 = 0.667, token 2 = 0.655, token 1 = 0.633, token 6 = 0.633, token 4 = 0.621,
token 3 = 0.601 (6 tokens > 0.60; the other 191 sit at chance, CLS/token-0 = 0.517).

### Verdict (pre-registered E9 gate) — **advisor-pending (narrative, Breno decides)**
- Pooled views (meanpool 0.542, cls 0.517, maxpool 0.512) stay ~chance — consistent
  with "stego undetectable" as measured by the pooled instrument.
- BUT the per-token probe makes stego **materially detectable** (best 0.667; a coherent
  6-token cluster), clearing the gate's ">~0.6 / clearly above baseline" rescope
  trigger. This is exactly the mean-pooling-artifact objection E9 targets: a signal
  localized to ~6 of 197 tokens is diluted 1/197 by mean-pool and also missed by
  maxpool (which reads a single dominant coordinate, not a per-token linear combo).
- **→ By the gate, L4 must be rescoped to the pooled instrument** (stego is undetectable
  *when mean-pooled*, not undetectable in principle); CW then carries the
  low-displacement adversarial anchor alone. Scope/narrative call is Breno's.
- Caveat noted for honesty: best-per-token is a max over 197 positions (selection bias),
  but the contiguous 6-token cluster far above the 0.508 median with tight fold-std
  (~0.01) rules out a null-tail artifact.
