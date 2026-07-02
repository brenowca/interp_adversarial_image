# 2026-07-02_pgd-h1h2 — Fase 5.1a: PGD H1 sweep (+ L2 decision)

PGD-L∞ is the pre-registered "most rigorous H1 test" (RELATED_WORK / CRITIQUE). This
runs the H1 ε-sweep with `ATTACK_FAMILY=pgd` under the corrected protocol (grouped-CV,
per-family, clean-only SAE, honest --target-layer), May head, mlp_10, and MEASURES
PGD's per-image L2 at ε=0.004 (unknown; FGSM is 6.85).

## What runs

`scripts/magnitude_sweep.sh` with ATTACK_FAMILY=pgd over 8 ε {0.001…0.032} →
`outputs/h1_sweep/magnitude_sweep_metrics.csv` (ε, ASR, clean/attack acc, detector
AUC±std, SAE health). Then `outputs/pgd_l2.json` (PGD ε=0.004 L2, ratio to FGSM,
matched?).

## Next (follow-up, not in this job)

H2 matched-L2 for PGD: reuse `scripts/cross_validation.sh` with ATTACK_FAMILY=pgd. If
PGD L2 ≈ 6.85 → reuse `benign_*_l2_0004.yaml`; else recalibrate benigns to PGD's L2
(via `scripts/calibrate_benign_l2.py --target-l2 <pgd_l2>`). Decision keyed on
`pgd_l2.json`.

## Run

```
sbatch experiments/2026-07-02_pgd-h1h2/sbatch/job.sh
```
Est. ~1–2 GPU-h (PGD 20-step generation is the extra cost vs FGSM).

## Status
- [ ] submitted / running / done.
