# 2026-07-22_h2-matched-dx — E1: H2 @ ε=0.004, matched-‖Δx‖ benigns, 6 layers, + E5 inputs

**Question (E1, EXPERIMENT_PLAN_ATTACKS.md §E1).** Re-run H2 in the non-saturated
FGSM regime (ε=0.004) with the four benign families recalibrated so their
**activation-space displacement ‖Δx‖ matches FGSM's** at mlp_10 — and emit the two
per-example tables E5 consumes (‖Δx‖ and detector scores). This is the **keystone**
that feeds E5's overlap/collapse test.

**[EXPLORATORY / additive].** The frozen ε=0.012 H2 gate stands as reported and is
**not** re-evaluated here (CLAUDE.md guardrail 3). Every AUC comes from the repo's
single eval source of truth (`grouped_cv_auc`, via the decomposition driver).

## What changed vs prior runs

- vs `2026-06-29_h2-v2-eps0004` (input-L2 matched, **mlp_10 only**): benigns are now
  matched on the **activation-displacement axis** ‖Δx‖ (Breno's decision) via a new
  GPU calibration step (`calibrate_dx.py` → `config/attack/benign_*_dx.yaml`), across
  **6 layers** {mlp_0,3,6,9,10,11}, and the run emits **per-example ‖Δx‖** and
  **per-example detector scores** — the E5 substrate that did not exist before.
- vs `2026-07-21_decomp-6layer` (E2, input-L2 matched benigns, full 7-rep decomp):
  same 6-layer collect + clean-only SAE per layer, but benigns are ‖Δx‖-matched, the
  decomposition is restricted to reps {x, z}, and the two keystone CSVs are added.

FGSM ε=0.004 ‖Δx‖ at mlp_10 is ≈2.0; input-L2-matched benigns sat at 0.19–0.59, so
matching ‖Δx‖ requires benigns with **larger input perturbations than FGSM** — expected.

## Protocol

- ViT-B/16 (May head, val_acc 0.952), seed 42. FGSM ε=0.004 + 4 benigns matched to
  FGSM's mlp_10 ‖Δx‖ (±20% reported band; honest `within_tol`). n=3200/task
  (1600 clean + 1600 perturbed), MAX_BATCHES=50.
- Detection AUC via `grouped_cv_auc` (GroupKFold k=5 keyed to source image,
  standardize on train fold only). Reps **x** (raw activation, SAE-free — reliable)
  and **z** (SAE latents — flagged where SAE FVE < 0.9). H2 gap per layer/rep =
  AUC(fgsm) − max AUC(benign). SAE health (FVE ≥ 0.9, dead ≤ 30%) reported, not relaxed.
- Per-example ‖Δx‖ (`cli.compute_displacement`, SAE-independent) and per-example
  held-out scores (`cli.emit_scores`, rep=z) written per family per layer, concatenated
  into `outputs/displacement.csv` and `outputs/scores.csv`.

## Reuse

`experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/attacks/attacks/{clean,fgsm}`
— **only** to measure the FGSM ‖Δx‖ calibration target (paired images). The run's own
clean/fgsm/benign images are regenerated fresh (seed 42 → aligned to the reused clean).

## Run

```bash
# 0. SMOKE (validate calibration convergence + 6-layer chain + both CSVs)
sbatch --export=ALL,MAX_BATCHES=3,CALIB_BATCHES=3 experiments/2026-07-22_h2-matched-dx/sbatch/job.sh
# 1. FULL (after smoke produces the CSVs)
sbatch experiments/2026-07-22_h2-matched-dx/sbatch/job.sh
```

Outputs → `outputs/`: `decomposition_metrics.csv`, `displacement.csv`, `scores.csv`,
`h2_matched_dx_summary.json`, `calib/dx_calibration.json`. Heavy artifacts (attacks,
activations, latents, SAEs) land in `outputs/runs/` (gitignored).

## Status

- [ ] smoke (MAX_BATCHES=3, CALIB_BATCHES=3) → calibration converges + displacement.csv + scores.csv
- [ ] full (MAX_BATCHES=50) → 6-layer AUC table + realized ‖Δx‖ ≈2.0 + both keystone CSVs

## Results

| layer | FVE | z trusted? | gap_x | gap_z | AUC(fgsm) x |
|---|---|---|---|---|---|
| _(filled from `h2_matched_dx_summary.json` after the run)_ | | | | | |

Realized per-family mean ‖Δx‖ @ mlp_10 (target ≈2.0) and calibration params:
`outputs/calib/dx_calibration.json` + `h2_matched_dx_summary.json`.

Narrative/interpretation = advisor call (report + archive; do not interpret).
