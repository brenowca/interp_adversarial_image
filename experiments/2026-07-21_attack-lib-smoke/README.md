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
- [x] DONE — job 806191 (tupi4, 4:49). 17/17 unit tests on-node; both CLIs OK;
  grouped_cv_scores reproduces decomp x-AUCs; keystone chain runs.
- **Finding:** at matched INPUT-L2, FGSM ‖Δx‖=2.00 vs benigns 0.19–0.59 → the network
  amplifies the adversarial input 3–10× in activation space (C-1). Collapse test flags
  family_adds_power=True but the ‖Δx‖ supports barely overlap → E5 needs matched-‖Δx‖
  benigns (E1 support-overlap check), not matched-input-L2.
