# 2026-07-23_h2-matched-dx-multiseed — multi-seed replication of E1 (matched-‖Δx‖ H2)

**Question.** Is the E1 result — H2 specificity gap ≤ 0 at every layer when the four
benign families are calibrated to match FGSM ε=0.004's activation displacement ‖Δx‖
at mlp_10 — stable across seeds, or a single-seed accident? E1
(`2026-07-22_h2-matched-dx`, seed 42) is currently the hinge result of the paper and
ran with **one** seed, while the matched-L2 gap it overturns (gap_z = 0.199) has 5
seeds + bootstrap CI (`2026-07-02_gap-robustness`). This run closes that statistical
asymmetry.

**[EXPLORATORY / additive].** No frozen gate is re-evaluated (CLAUDE.md guardrail 3).
Every AUC comes from `grouped_cv_auc` via the frozen E1 driver
(`experiments/2026-07-22_h2-matched-dx/decomp_driver.py`, reused by path).

## Pre-registered expectation (written BEFORE running)

Evaluated at **mlp_10 AND mlp_11** (the two layers with healthy SAE in E1), over
seeds {42..46}, std = population std (ddof=0, same as gap-robustness):

- **REPLICA** if, in BOTH layers: `mean(gap_z) + 2·std < 0.05` (the G5.3 existence
  bar, now against the residual) **and** `mean(gap_x) + 2·std < 0.05`.
- **REVERTE** if `mean(gap_z) − 2·std > 0.05` in EITHER layer (the specific residual
  reappears). This changes the paper's conclusion — flag with maximum prominence.
- Any other combination = **AMBÍGUO**; report without interpreting (guardrail 4).

A z cell (layer × seed) is only valid if that seed's retrained SAE passes FVE ≥ 0.9
at that layer; invalid cells are reported explicitly and excluded from mean/std
(n_seeds column reflects the valid count). If fewer than 2 valid z seeds remain at a
gate layer, the z part of the expectation is not evaluable → AMBÍGUO.

## What changed vs E1 (`2026-07-22_h2-matched-dx`)

- **5 seeds {42,43,44,45,46}**, one Slurm array task each. Per project multi-seed
  convention (D3.b / gap-robustness): each seed regenerates the benign random draws
  and retrains the clean-only SAE per layer; detection re-run end-to-end.
- **Calibration is NOT redone per seed.** The benign `_dx.yaml` params calibrated in
  E1 (archived at `experiments/2026-07-22_h2-matched-dx/outputs/calib/`) are reused
  verbatim; each seed instead **verifies** the realized mean ‖Δx‖ @ mlp_10 per family
  is within ±20% of the E1 target (1.9941…, read from `dx_calibration.json` at run
  time) and emits `within_tol` per family (`matched_dx_ok`). If a family drifts out
  of tolerance in some seed, that is recorded and only that family, only in that
  seed, gets recalibrated — documented here if it happens.
- E5 keystone stages (per-example displacement.csv / scores.csv over all layers) are
  **not** re-emitted — out of scope; only mlp_10 displacement is computed (sanity).

## Sources of cross-seed variance (honesty notes)

- `generate_attacks` seeds from `config/base.yaml` (sed'd per seed) → **gaussian_noise
  and random_dropout draws differ per seed**. Blur and JPEG are deterministic given
  the image, and the CIFAR-10 test loader is unshuffled → their perturbed images are
  identical across seeds; their cross-seed variance comes only from the retrained SAE
  and the detector, not from the perturbations.
- FGSM is deterministic given model + image → same property as blur/JPEG.
- `train_sae` does not consume the config seed (verified: no `set_seed` in
  `cli/train_sae.py`) → SAE init/shuffle is fresh process randomness each run. This
  is the same convention as `2026-05-28_fgsm-multiseed-mlp11` and
  `2026-07-02_gap-robustness`, and is exactly the run-to-run variance we want to
  measure; it does mean "seed s" labels the attack draws, not the SAE init.
- CV folds: `GroupKFold` is deterministic given groups (no shuffle) → folds are
  identical across seeds (same as gap-robustness).

## Protocol (per seed)

ViT-B/16 (May head, val_acc 0.952). FGSM ε=0.004 + 4 benigns from the reused E1
`_dx.yaml` configs. n=3200/task (1600 clean + 1600 perturbed), MAX_BATCHES=50.
Collect 6 layers {mlp_0,3,6,9,10,11} in one forward (`vit_b16_6layer.yaml`,
committed at the pinned SHA). Clean-only SAE per layer (FVE/L0/dead reported, gate
not relaxed). AUC via `grouped_cv_auc` (GroupKFold k=5 keyed to source image,
standardize on train fold only), reps x and z, per family. H2 gap per layer/rep =
AUC(fgsm) − max AUC(benign). Decomposition runs **mlp_10 and mlp_11 first** (driver
flushes per task, so a walltime cut still yields the gate layers). Sanity per seed:
`matched_dx_ok`, `clean_alignment_ok`, `labels_align_ok`, FVE per layer, FGSM ASR.

## Reuse

- `experiments/2026-07-22_h2-matched-dx/outputs/calib/benign_*_dx.yaml` +
  `dx_calibration.json` — calibrated benign params + the ‖Δx‖ target (tracked files).
- `experiments/2026-07-22_h2-matched-dx/decomp_driver.py` — frozen driver, by path.
- Everything else (clean/fgsm/benign images, activations, SAEs, latents) regenerated
  fresh per seed.

## Run

```bash
# 0. SMOKE (1 seed, tiny): validates reuse plumbing + alignment + metrics.json + aggregate
sbatch --array=0 --export=ALL,MAX_BATCHES=3 experiments/2026-07-23_h2-matched-dx-multiseed/sbatch/array.sh
# 1. FULL (5 seeds, ~45 min each, ≤1h walltime per task)
sbatch experiments/2026-07-23_h2-matched-dx-multiseed/sbatch/array.sh
# 2. Aggregate (cheap, reads only per-seed metrics.json)
python experiments/2026-07-23_h2-matched-dx-multiseed/aggregate.py
```

Outputs: `outputs/runs/seed<s>/metrics.json` (per-seed, E1 summary format + sanity),
`outputs/runs/seed<s>/decomp/decomposition_metrics.csv`, `outputs/multiseed_summary.csv`,
`outputs/multiseed_verdict.json`. Heavy artifacts land in `outputs/runs/seed<s>/work/`
(gitignored).

## Status

- [ ] smoke (array=0, MAX_BATCHES=3) → chain OK end-to-end, metrics.json + aggregate run
- [ ] full array 0–4 (MAX_BATCHES=50) → 5 × metrics.json
- [ ] aggregate → multiseed_summary.csv + verdict vs pre-registered expectation

## Results

| layer | rep | n_seeds | gap_mean | gap_std | mean+2std | mean−2std | verdict input |
|---|---|---|---|---|---|---|---|
| _(filled from `outputs/multiseed_summary.csv` after the run)_ | | | | | | | |

Realized ‖Δx‖ @ mlp_10 per family per seed (`within_tol` min/max): filled from
per-seed `metrics.json` after the run.

**Verdict vs pre-registered expectation:** _(from `outputs/multiseed_verdict.json`)_

Narrative/interpretation = advisor call (report + archive; do not interpret).
