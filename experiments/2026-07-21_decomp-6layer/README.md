# E2 — full residual decomposition at 6 layers, FGSM ε=0.004

**Question.** Across depth {mlp_0, mlp_3, mlp_6, mlp_9, mlp_10, mlp_11}, at
sub-saturated FGSM ε=0.004, what are the per-representation detector AUCs
(x, z, x̂, r, r_norm, x_hat_norm, z_l1) for clean vs {fgsm, 4 matched benigns}, and
how do **gap_x** and **gap_z** (adversarial-specificity gap = AUC(fgsm) − max
AUC(benign)) move with layer depth?

**Why (EXPERIMENT_PLAN_ATTACKS §E2).** At saturated ε=0.012 the AUCs are 1.0
everywhere, so "z never exceeds x" (L2) and "layer-0 refutes late-semantic" (L3)
have no discriminative power. The ε=0.004 decomposition existed only at mlp_10
(`2026-06-30_decomp-eps0004`: gap_x=0.0657, gap_z=0.1994). This run measures the
full depth profile so those claims become testable. **[EXPLORATORY]** — no frozen
gate is evaluated here.

**Falsification stakes.** If z > x (AUC) at sub-saturation, "SAE not load-bearing"
falls. If deep layers ≫ layer 0, the low-level-cue reading weakens.

## What changed vs prior runs
- vs `2026-06-30_decomp-eps0004` (mlp_10 only, reused frozen acts): this run
  **regenerates** attacks + activations at **6 layers in one forward** (new config
  `config/model/vit_b16_6layer.yaml`) and trains a clean-only SAE per layer, then
  runs the identical decomposition driver over 7 reps × 6 layers × 5 families.
- Consistency check: mlp_10 gap_x/gap_z here should reproduce ≈0.066 / 0.199.

## Protocol
- Model ViT-B/16 (May head, val_acc 0.952), seed 42. FGSM ε=0.004 + 4 benigns
  matched to L2≈6.85. n=3200/task (1600 clean + 1600 perturbed), MAX_BATCHES=50.
- Detection AUC via `grouped_cv_auc` (GroupKFold k=5 keyed to source image,
  standardize on train fold only) — the repo's single eval source of truth.
- SAE health per layer must pass: FVE ≥ 0.9, dead ≤ 30%, clean-only.

## Reuse block
- Attacks/activations/SAEs are **regenerated** (6-layer forward needed; prior runs
  hooked ≤3 layers). Heavy artifacts land in `outputs/runs/` (gitignored).
- Benign configs `config/attack/benign_*_l2_0004.yaml` and `fgsm_eps_0004.yaml`
  reused as-is (already calibrated to FGSM ε=0.004 L2).

## Run
Two stages (GPU held only for the short gen phase; the ~3.2h decomposition is
CPU-only — mirrors the 2026-06-30 CPU-only decomp).

```bash
# 0. SMOKE (validate 6-layer collect+SAE+decomp chain end-to-end, one quick GPU job)
sbatch --export=ALL,STAGE=all,MAX_BATCHES=3 experiments/2026-07-21_decomp-6layer/sbatch/gen.sh

# 1. FULL gen (GPU): attacks + 6-layer acts + 6 SAEs + decomp_params.yaml
sbatch experiments/2026-07-21_decomp-6layer/sbatch/gen.sh
# 2. FULL decomp (CPU, after gen ok): the 7×6×5 grouped-CV table
sbatch --dependency=afterok:<gen_jobid> experiments/2026-07-21_decomp-6layer/sbatch/decomp.sh
```

## Status
- [ ] smoke (STAGE=all, MAX_BATCHES=3) → CSV produced
- [ ] full gen (STAGE=gen, MAX_BATCHES=50) → 6 SAE health jsons + decomp_params.yaml
- [ ] full decomp → outputs/decomposition_metrics.csv (7 reps × 6 layers × 5 families)

## Results
`outputs/decomposition_metrics.csv` — one row per (layer, task, representation):
roc_auc ± std, pr_auc, n, fve. gap_x / gap_z per layer computed from it.
_(fill after completion, with source paths)_

| layer | gap_x | gap_z | SAE FVE | dead |
|---|---|---|---|---|
| mlp_0 | | | | |
| mlp_3 | | | | |
| mlp_6 | | | | |
| mlp_9 | | | | |
| mlp_10 | | | | |
| mlp_11 | | | | |
