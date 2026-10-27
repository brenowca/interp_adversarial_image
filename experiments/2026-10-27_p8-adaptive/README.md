# 2026-10-27_p8-adaptive — JOURNAL_V3 P8: adaptive APGD against the probe

**Question (P8, frozen 2026-10-27 + pre-results amendment).** Does an attacker who knows
the probe (white-box: ViT-B/16 to mlp_10, mean pool, standardization, logistic weights)
evade it? Objective CE − λ·logit_probe; success = wrong label ∧ logit < τ (τ = 95th pct of
held-out clean scores per fold, FPR 5%). Cells: probe on x (primary) and on z (secondary),
clean-vs-APGD-CE probes from P7. Gate, escalation and diagnostics: JOURNAL_V3 §8c.

**What is new.** `attacks/apgd.py` `apgd_attack(objective=...)` (APGD-CE bit-exact vs P7),
`attacks/adaptive.py` `ProbeObjective` (per-image fold probes), `hooks.py` `detach=False`,
`grouped_cv_auc(return_models=True)`. Tests: `test_apgd_adaptive.py`, `test_grouped_cv_models.py`.

## Pipeline (one seed)
1. `p8_probes.py` (CPU): fold probes + τ from `2026-10-19_apgd-p7/outputs/runs/seed*/arm_L2/reps_mlp_10.pt`.
2. `p8_attack.py` (GPU, cell x then z): λ 0.1 → 1 → 10 sequential on not-yet-successful images;
   each image attacked by its held-out fold's probe; image order = `generate_attacks`
   (label join asserted per batch). Writes `per_example.csv`, `feats.pt`, `timings.json`.
3. Pilot only: `p8_pilot_summary.py` — sanity, **no outcome column read**.

## Rules written BEFORE the pilot ran (2026-10-27)
- Pilot = seed 42, ε = 0.004, 50 batches (n = 1600), poti (RTX 4070, P7's GPU), sanity only:
  L∞ ≤ ε; fold AUC = P7 `p7_auc.csv`; torch vs float64 probe score; clean features in the
  attack vs P7 reps; τ and n held-out clean per fold (≥ 300); success-flag consistency; wall time.
- **Reuse:** if the pilot's sanity passes and the code SHA is unchanged, its seed-42 outputs
  ARE the confirmatory seed 42 (no re-run); seeds 43–46 run at the same SHA. If any code
  changes after the pilot, seed 42 is re-run with the rest.

## Run
```
SHA=$(git rev-parse HEAD)
sbatch --time=00:40:00 --export=ALL,SOURCE_SHA=$SHA,MAX_BATCHES=2 experiments/2026-10-27_p8-adaptive/sbatch/seed.sh  # smoke
sbatch --export=ALL,SOURCE_SHA=$SHA experiments/2026-10-27_p8-adaptive/sbatch/seed.sh                                # pilot seed 42
```

## Status
- [ ] smoke (MAX_BATCHES=2)
- [ ] pilot seed 42 → `outputs/pilot/seed42/pilot_sanity.json`
- [ ] seeds 43–46 (ε = 0.004)
- [ ] per-cell escalation to ε = 0.032 (5 seeds) / 0.008, 0.016 (seed 42) as required
- [ ] gate + diagnostics (‖Δx‖, cos θ vs P7 APGD-CE baseline, retrained probe, transfer to P1, Square on failure cells)
