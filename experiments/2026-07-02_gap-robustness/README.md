# 2026-07-02_gap-robustness — Fase 5.3: is the non-saturated gap real? (G5.3)

Stress-tests the only pro-specificity residual (gap_z=0.199, gap_x=0.066 @ε=0.004/mlp_10)
against the FROZEN gate **G5.3**: `gap_z − 2·std > 0.05` in ε∈{0.002,0.004}, ≥2 layers
(mlp_0/6/10), ≥5 seeds. Anti-condition: if the **logit(AUC)** gap on x is compatible with
z, the "SAE amplifies specificity" reading is forbidden (ceiling-compression guard).

## Grid (array job, 10 cells)

2 ε {0.002, 0.004} × 5 seeds {42..46}. Each cell (`run_cell.sh`): fgsm@ε + matched
benigns → collect activations at mlp_0/6/10 (one forward) → clean-only SAE per layer →
x-vs-z decomposition → tagged per-cell CSV. Matched benigns: ε=0.004 → l2_0004 (4, incl
jpeg); ε=0.002 → l2_fgsm0002 (3; **jpeg excluded**, its L2 floor ~5.9 > 3.43). Per-cell
seed override via sed (D3.b convention). Generous 3h/cell walltime; per-cell CSVs so a
dying cell never loses the others.

## Run

```
# smoke first (1 cell, tiny):  MAX_BATCHES=3 sbatch --array=0 sbatch/array.sh
sbatch experiments/2026-07-02_gap-robustness/sbatch/array.sh   # full 0-9
# then:
python experiments/2026-07-02_gap-robustness/aggregate.py      # G5.3 verdict + summary CSV
```

Cost ~3 GPU-h + ~6 CPU-h. Outputs: `outputs/cells/cell_*.csv`,
`outputs/gap_robustness_summary.csv`.

## Status
- [x] DONE — smoke 798861 + array 798863 (10/10 COMPLETED). Verdict below.

### G5.3 verdict (`outputs/gap_robustness_summary.csv`)
**G5.3 = PASS.** gap_z − 2·std > 0.05 in ≥2 layers per ε:
- ε=0.002: mlp_6 +0.079, mlp_10 +0.148 (mlp_0 −0.261 fail — blur>fgsm at layer 0)
- ε=0.004: mlp_6 +0.117, mlp_10 +0.176 (mlp_0 −0.046 fail)

**Anti-condition (logit):** FIRES at ε=0.004 (gap_x compatible with gap_z at mlp_6/10 →
x is ceiling-compressed at 0.99, so gap_z>gap_x there is NOT amplification). At ε=0.002
z is logit-distinct from x (mlp_6/10) → 'SAE adds specificity' defensible only in the
deepest non-saturated regime. Specificity is a MID/LATE-layer effect (layer 0 negative).
