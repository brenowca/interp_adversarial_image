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

- [x] **DONE** — job 798730 COMPLETED (poti3, 58:07). CSV: `outputs/decomposition_metrics.csv` (70 rows).
- Prior job 798339 TIMEOUT (1h, 9/10 tasks, CSV unwritten) → fixed (incremental CSV + gap-first + 2h).

### Result (mlp_10, ε=0.004) — gap = AUC(fgsm) − max AUC(benign matched)

| rep | AUC(fgsm) | max benign | **gap** |
|---|---|---|---|
| x (raw) | 0.989 | 0.923 | **0.066** |
| **z (SAE latents)** | 0.932 | 0.733 | **0.199** |
| x_hat (recon) | 0.963 | 0.785 | 0.178 |
| r (residual) | 0.990 | 0.911 | 0.079 |
| r_norm / x_hat_norm / z_l1 | ~0.57 | ~0.55 | ≤0.05 |

**gap_z (0.199) > gap_x (0.066)** — the SAE encoding is MORE adversarial-specific than
raw x in the non-saturated regime. This **reverses** the saturated (ε=0.012, x=z=1.0)
"SAE not load-bearing" reading. Consistency: z reproduces the H2-v2 gate exactly.

Caveat: H2 still fails the frozen gate in every representation (best 0.199 < 0.3).
Single layer; the ε=0.004 layer sweep (mlp_0 low-level-signal objection) is NOT run here.
