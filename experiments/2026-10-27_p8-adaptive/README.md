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
- **Scope of "code" for the reuse rule (Breno 2026-10-28, decision (c)):** the code that
  generates data — `attacks/apgd.py`, `attacks/adaptive.py`, `models/hooks.py`,
  `p8_attack.py`, `p8_probes.py`, `sbatch/seed.sh`. Analysis/sanity scripts, tests and
  docstrings may change without re-running (they change no byte the jobs produced).

## Run
```
SHA=$(git rev-parse HEAD)
sbatch --time=00:40:00 --export=ALL,SOURCE_SHA=$SHA,MAX_BATCHES=2 experiments/2026-10-27_p8-adaptive/sbatch/seed.sh  # smoke
sbatch --export=ALL,SOURCE_SHA=$SHA experiments/2026-10-27_p8-adaptive/sbatch/seed.sh                                # pilot seed 42
```

## Status
- [x] smoke — 833624 failed on the label-join guard (fixed in 8ac02a6); 833627 OK
- [x] pilot seed 42 → `outputs/pilot/seed42/pilot_sanity.json` (833628, sanity ok; reused as confirmatory seed 42, SHA unchanged)
- [x] seeds 43–46 (ε = 0.004) — 833631–833634, RTX 4070, sanity ok; ~7.7 GPU-h total for 5 seeds
- [x] per-cell escalation — not triggered (both cells reach evasion at 0.004)
- [x] gate + diagnostics → branch **A** in both cells (Square not triggered: no failure cell)

## Results — gate at ε = 0.004 (seeds 42–46)
Source: `outputs/metrics.json` (`p8_gate.py`), per-image rows in `outputs/{pilot,runs}/seed*/cell_*_eps0.004/per_example.csv`.

| Cell | ASR_adapt mean ± std (5 seeds, clean-correct) | per seed | share by successful λ (0.1 / 1 / 10) | Verdict |
|---|---|---|---|---|
| x | 0.774 ± 0.010 | 0.772 / 0.788 / 0.769 / 0.759 / 0.781 | 0.772 / 0.001 / 0.000 | evasion |
| z | 0.730 ± 0.017 | 0.734 / 0.705 / 0.716 / 0.737 / 0.756 | 0.713 / 0.011 / 0.006 | evasion |

Sanity (all seeds, both cells): fold AUC = P7, L∞ ≤ ε, clean features vs P7 reps ≤ 7.2e-7,
probe score torch vs float64 ≤ 7.3e-6, `success` ≡ `lam_success > 0` (0 disagreements).
Branch A vs A′: pending the retrained-probe diagnostic (ii).

## Results — diagnostics (clean-correct images; `outputs/diag/diag_metrics_with_retrained.json`)

| | cell x | cell z |
|---|---|---|
| (ii) retrained probe AUC (mean, 5 seeds) | **0.991** | **0.998** |
| (i) ‖Δx‖ @ mlp_10 median, adaptive / APGD-CE | 2.550 / 2.375 | 2.823 / 2.375 |
| (i) cos θ median, adaptive / APGD-CE | −0.032 / +0.092 | −0.002 / 0.000 |
| (iii) P1 detector AUC on adaptive (seeds 42/44/46) | 0.420 / 0.439 / 0.339 | 0.509 / 0.655 / 0.591 |
| (iii) P1 detection rate at its 5%-FPR τ, adaptive | 0.157 / 0.127 / 0.091 | 0.402 / 0.571 / 0.505 |
| (iii) same, APGD-CE | AUC ≥ 0.996, det ≥ 0.982 | AUC ≥ 0.951, det ≥ 0.855 |

**Branch A in both cells** (amendment (vi): retrained AUC > 0.6). By successful λ: see `by_successful_lambda`
in the JSON (λ = 0.1 carries almost all successes).
