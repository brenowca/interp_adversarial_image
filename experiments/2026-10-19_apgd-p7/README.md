# 2026-10-19_apgd-p7 — JOURNAL_V3 P7: APGD-CE at ε=0.004 (pilot stage)

**Question (P7, Breno 2026-10-19, role (a)).** Does the conclusion survive a stronger
attack? APGD-CE (Croce & Hein 2020) at the canonical budget ε=0.004, against matched
benign families, in two arms:

- **Arm L2 — "same budget":** benigns matched to APGD's mean input L2 (H2-v2 protocol).
- **Arm Δx — "equal displacement":** benigns matched to APGD's mean ‖Δx‖ at mlp_10 (E1 protocol).

**What changed vs prior runs.** New attack `src/adv_interp/attacks/apgd.py`
(`apgd_ce_attack`, tests in `tests/test_apgd.py`), wired as `name: apgd` in
`generate_attacks`; config `config/attack/apgd_eps_0004.yaml` (n_iter 100, 1 restart).
The output per image is the max-CE iterate (Algorithm 1's x_max), never the clean image.

## Stage 1 — pilot (this README's scope; outcome-blind)

Seed 42, MAX_BATCHES=50 (n=1600), poti (RTX 4070, E1 seed-42 GPU). Measures ASR /
per-example flips, input L2 + pixel L∞, ‖Δx‖ at 6 layers, same-source check vs E1
seed 42, wall time per stage. **No detector, no SAE.**

### Decision rule (written 2026-10-19, BEFORE the pilot ran)

Per arm: if APGD's mean is within ±20% of the existing target, the arm reuses the
existing benigns; otherwise the benigns are recalibrated to APGD's measured mean.

| Arm | APGD quantity | Existing target (read from file) | Reuse if within ±20% |
|---|---|---|---|
| L2 | mean ‖adv−clean‖₂, normalized space | `2026-06-29_h2-v2-eps0004/.../metrics.json` → `l2_report.fgsm.l2_mean` | H2-v2 `benign_*_l2_0004.yaml` |
| Δx | mean ‖Δx‖ @ mlp_10 | `2026-07-22_h2-matched-dx/outputs/calib/dx_calibration.json` → `fgsm_target_dx` | E1 `benign_*_dx.yaml` |

Applied mechanically by `pilot_summary.py` → `outputs/pilot/seed42/pilot_metrics.json`.

### Freeze status

P7 is **not yet frozen**. Open with Breno before freeze: (1) blur at its search ceiling
in arm Δx (widen kernel/σ bounds a priori, or drop blur); (2) gate rule (proposed: E1
multiseed rule, gap mean±2std vs 0.05); (3) GPU budget for the 5-seed run (estimate
7–8 GPU-h, to be re-estimated from this pilot's timings).

## Run

```
SHA=$(git rev-parse HEAD)
sbatch --export=ALL,SOURCE_SHA=$SHA,MAX_BATCHES=2 experiments/2026-10-19_apgd-p7/sbatch/pilot.sh   # smoke
sbatch --export=ALL,SOURCE_SHA=$SHA experiments/2026-10-19_apgd-p7/sbatch/pilot.sh                 # pilot
```

## Status
- [ ] smoke (MAX_BATCHES=2)
- [ ] pilot seed 42 → `outputs/pilot/seed42/pilot_metrics.json`
- [ ] matching decision per arm (mechanical, from the rule above)
- [ ] P7 written into JOURNAL_V3.md and frozen by Breno

## Results
_(filled from `outputs/pilot/seed42/pilot_metrics.json` after the run)_
