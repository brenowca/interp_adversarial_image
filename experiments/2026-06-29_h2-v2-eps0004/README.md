# 2026-06-29_h2-v2-eps0004 — Close H2-v2 (matched-L2 @ ε=0.004, +ASR)

**Question (H2).** Does the intermediate representation carry an *adversarial-specific*
signal vs. a generic off-manifold perturbation of the **same L2 norm**? The v1
corrected rerun (job 797211) measured H2 at FGSM **ε=0.012**, where FGSM detection
**saturates** (AUC≈1.0) — so the gate `gap = AUC(fgsm) − max AUC(benign)` had no room
to exist, and the matched-L2 control (R-C1) was **not emitted**. This run closes that.

## What changed vs. the v1 corrected rerun

1. **Non-saturated ε.** FGSM **ε=0.004** (L2/img ≈ 6.85) instead of 0.012 (L2 ≈ 20.5).
2. **Matched-L2 benigns, MEASURED.** The 4 benign families are recalibrated to
   L2≈6.85 ±10% (`config/attack/benign_*_l2_0004.yaml`, via
   `scripts/calibrate_benign_l2.py`); the per-image L2 is **measured** and emitted
   (R-C1), not assumed. These are the H2 gate's foil (`benign_*`).
3. **Control benigns (non-matched).** The original L2≈20.5 benigns are also run as
   `ctrl_*` — reported, **excluded** from the gate — to show how the gap moves with
   benign norm (advisor decision 2026-06-30: "os dois").
4. **Stego reported.** The ε=0.004 stego latents (L2≈2.24) are evaluated
   (clean-vs-stego grouped-CV) and reported, **outside** the gate.
5. **ASR/accuracy for fgsm AND stego.** `compute_asr` clean-vs-attack accuracy so the
   detector AUCs can be read against whether the perturbation is a *successful* attack.

## Protocol (unchanged, corrected)

Grouped-CV per image-source, per-family, standardized, converged logistic; honest
`--target-layer encoder.layers.encoder_layer_10.mlp`; SAE clean-only (reused from the
ε=0.004 run). See `ANALYSIS_SPEC.md` (R-P1…R-P7, R-C1…R-C6).

**H2 gate (frozen):** `gap = AUC(fgsm@0.004) − max_family AUC(benign matched@6.85) > 0.3`
∧ `max benign matched < 0.7`. Failing is publishable (pre-registered negative).

## Reuse (no re-attack / no re-train SAE)

From `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/`:
`sae/sae/sae.pt`, `sae/latents/{clean,fgsm,stego}`, `attacks/attacks/{clean,fgsm,stego}`.

## Run

```
sbatch experiments/2026-06-29_h2-v2-eps0004/sbatch/job.sh
```

Outputs → `outputs/h2_crossval/metrics.json` (`per_family`, `gate`, `l2_report`,
`matched_l2_ok`, `clean_alignment_ok`, `asr`). Est. ~20–30 min, 1 GPU.

## Status

- [ ] submitted / running / done — fill on completion, then register in RESEARCH_LOG.
