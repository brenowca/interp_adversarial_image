# 2026-06-30_decomp-eps0004 — x-vs-z decomposition in the non-saturated regime

**Why.** H2-v2 (`2026-06-29_h2-v2-eps0004`) measured the specificity gap only on `z`
(SAE latents): gap_z = 0.199 at FGSM ε=0.004. Two questions stayed open:

- **(a) SAE headroom in the non-saturated regime.** The "SAE not load-bearing" claim
  (x ≈ z) rests on the *saturated* decomposition (2026-06-22, ε=0.012, where x=z=1.0)
  + stego. Untested where the detector is discriminative.
- **(b) gap on raw x.** We don't know whether raw activation `x` shows a *larger* or
  *smaller* specificity gap than the 0.199 in `z`.

This re-runs the residual decomposition (`x, z, x̂, r, ‖r‖, x̂_norm, z_l1`) **at ε=0.004**,
layer `mlp_10`, per family, and reports the H2 gap per representation.

## Reuse (frozen; no model, no GPU, no re-attack, no SAE re-train)

- raw activations: `clean/fgsm/stego` from the ε=0.004 run (job 797211);
  matched benigns (`benign_*`) and control benigns (`ctrl_*`) from H2-v2 (job 798311).
- SAE: the ε=0.004 clean-only `sae.pt` (FVE 0.938).

Driver: `residual_decomposition.py` (frozen snapshot of the 2026-06-22 tool; identical).
The sbatch assembles `outputs/acts_mlp10/` (symlinks) then runs the driver. CPU-only.

## Tasks / gap

Auto-discovered from the family subdirs: `clean_vs_fgsm` (positive), `clean_vs_benign_*`
(4 matched @L2≈6.85 → **in the gap**), `clean_vs_ctrl_*` (4 control @L2≈20.5 → reported,
excluded), `clean_vs_stego` (reported, excluded). Per representation:
`gap = AUC(fgsm) − max AUC(clean_vs_benign_*)`.

**What to read.** `gap_x` vs `gap_z` (≈ 0.199 from H2-v2 — built-in consistency check).
If `x ≈ z`: SAE-not-load-bearing extends to the non-saturated regime. If `gap_x ≫ gap_z`:
the SAE is *discarding* adversarial-specific signal (z hurts).

## Run

```
sbatch experiments/2026-06-30_decomp-eps0004/sbatch/job.sh
```

Output → `outputs/decomposition_metrics.csv` (layer × task × representation × AUC),
gap per representation in the job log. Est. ~15–22 min, CPU-only, ~0 GPU-h.

## Status

- [ ] submitted / running / done.
