# 2026-07-21_attack-lib-smoke — validate attack-plan library (A-F) on real data

Compute-node validation of the tests-first library units (`IMPLEMENTATION_PLAN_ATTACKS.md`).
Runs off-login (login node ~2GB, CLAUDE.md §6). CPU-only, ~15 min.

Steps (`sbatch/job.sh`): (1) full unit suite; (2) `compute_displacement` CLI clean-vs-fgsm
@ mlp_10 → `outputs/displacement_fgsm.csv`; (3) `emit_scores` CLI on the 0004 z-latents →
`outputs/scores_z.csv`; (4) keystone smoke (`smoke.py`) — per-family ‖Δx‖, `grouped_cv_scores`
AUC (consistency vs decomp: fgsm≈0.99, blur≈0.92, noise≈0.67, dropout≈0.71), and a one-detector
`collapse_test` on the real (‖Δx‖, score, family) table → `outputs/smoke_results.json`.

Reuse (frozen): `2026-06-30_decomp/outputs/acts_mlp10`, `2026-06-23_corrected-rerun/.../0004/sae/latents`.

## Run
```
sbatch experiments/2026-07-21_attack-lib-smoke/sbatch/job.sh
```

## Status
- [ ] submitted / done.
