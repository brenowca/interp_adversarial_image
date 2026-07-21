# 2026-07-21 — PGD activation displacement ‖Δx‖ (E6 ‖Δx‖ axis)

## Question
What is the per-image **activation-space displacement** ‖Δx‖ (mean-pooled rep at
layer `mlp_10`) that PGD induces across the ε-sweep, and how does it compare to the
FGSM reference (ε=0.004)? This is the missing axis of E6: the PGD H1/H2 runs
(`experiments/2026-07-02_pgd-h1h2`, `experiments/2026-07-02_pgd-h2-eps0002`) measured
detectability and input-L2 but not ‖Δx‖. ‖Δx‖ is the variable the thesis is about
(design matrix §0, C-1) — needed to later compare PGD vs FGSM detectability at
**matched measured ‖Δx‖**.

## What changed vs prior runs
Nothing is attacked or trained. **Pure reuse** of activations already on disk:
- PGD: `experiments/2026-07-02_pgd-h1h2/outputs/h1_sweep/<label>/activations/activations/{clean,pgd}`
  for labels {0001,0002,0004,0008,0012,0016,0024,0032} (ε 0.001–0.032), 50 batches each.
- FGSM: `experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10/{clean,fgsm}` (ε=0.004).

## Protocol
`python -m adv_interp.cli.compute_displacement` per source pair → per-image
`{source_idx, family, eps, layer, dx_norm, x_clean_norm}` CSVs, mean-pooled over
tokens at `mlp_10`, paired row-for-row (the CLI hard-fails if clean/pert row counts
differ — the clean-alignment guard). A summary step aggregates mean/std/min/max ‖Δx‖
per family/ε and reports whether the FGSM ε=0.004 mean falls inside the PGD ‖Δx‖ range.

## Gate
Descriptive (no frozen gate). Success = 9 per-image CSVs (8 PGD + 1 FGSM) + summary
CSV produced, with the FGSM/PGD ‖Δx‖ overlap noted for the later matched-‖Δx‖ compare.

## Reuse
- `experiments/2026-07-02_pgd-h1h2/outputs/h1_sweep/*/activations/activations/{clean,pgd}`
- `experiments/2026-06-30_decomp-eps0004/outputs/acts_mlp10/{clean,fgsm}`

## Run
```
sbatch experiments/2026-07-21_pgd-displacement/sbatch/job.sh
```
CPU-only (no `--gres=gpu`), 32G, ~20 min. SHA-pinned worktree @ `643dd6c`.

## Status
- [x] submitted (jobid: 806203)
- [x] completed (COMPLETED, 00:06:50)
- [x] summary CSV filled below

## Results
Source: `outputs/pgd_displacement_summary.csv` (per-image: `outputs/displacement_per_image/`).
n=1600 per row, layer mlp_10. Clean rep norm ‖x_clean‖ mean = 10.000 (all rows).

| family | eps | mean ‖Δx‖ | std | min | max |
|---|---|---|---|---|---|
| pgd | 0.001 | 1.240 | 0.900 | 0.172 | 7.129 |
| pgd | 0.002 | 2.007 | 1.244 | 0.373 | 9.119 |
| pgd | 0.004 | 2.499 | 1.338 | 0.641 | 10.772 |
| pgd | 0.008 | 2.642 | 1.282 | 0.678 | 9.840 |
| pgd | 0.012 | 2.758 | 1.221 | 0.943 | 10.152 |
| pgd | 0.016 | 2.869 | 1.246 | 1.095 | 10.136 |
| pgd | 0.024 | 2.992 | 1.173 | 1.313 | 9.779 |
| pgd | 0.032 | 3.106 | 1.155 | 1.314 | 11.651 |
| **fgsm** | **0.004** | **2.001** | **1.191** | **0.487** | **10.191** |

**Overlap:** FGSM ε=0.004 mean ‖Δx‖ = 2.001 falls inside the PGD mean-‖Δx‖ range
[1.240, 3.106] (`FGSM-within-PGD-range=True`). PGD ε=0.002 (‖Δx‖ 2.007) is a near-exact
match to FGSM ε=0.004 (2.001) — a clean matched-‖Δx‖ pair for the later detectability
compare. Ranges overlap → matched-‖Δx‖ comparison is feasible.
