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

- **[CORRECTED 2026-07-23 post-run]** `generate_attacks` iterates the **train loader
  with `shuffle=True`**, seeded by `set_seed(cfg.seed)` (verified in
  `cli/generate_attacks.py:147,155` + `data/datamodules.py:63`) → **each seed samples
  a different 1600-image CIFAR-10 subset**, for every family. The scaffold-time note
  here claimed blur/JPEG images were identical across seeds (assuming the unshuffled
  test loader); that was wrong — evidence: realized blur ‖Δx‖ varies across seeds
  (1.7597–1.8201) while seed 42 reproduces E1 exactly (1.7808). Blur/JPEG remain
  deterministic *given the image* (no added perturbation randomness); gaussian_noise
  and random_dropout additionally redraw their perturbations. Net effect: cross-seed
  variance includes image-sampling + (where applicable) perturbation draws + SAE
  retraining — a stronger replication than the scaffold note assumed.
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

- [x] smoke (array=0, MAX_BATCHES=3) → job 806936_0 COMPLETED 3:40, chain OK, smoke
      artifacts wiped before the full run
- [x] full array 0–4 (MAX_BATCHES=50) → job 806937_[0-4], 5/5 COMPLETED (24–42 min
      each, exit 0:0, tupi3/cidia), 5 × `outputs/runs/seed<s>/metrics.json`
- [x] aggregate → `outputs/multiseed_summary.csv` + `outputs/multiseed_verdict.json`

## Results

Source: `outputs/multiseed_summary.csv` (gate layers; std = population, n=5):

| layer | rep | n_seeds | gap_mean | gap_std | mean+2std | mean−2std | verdict input |
|---|---|---|---|---|---|---|---|
| mlp_10 | x | 5 | −0.0128 | 0.0021 | −0.0086 | −0.0169 | replica-part |
| mlp_10 | z | 5 | −0.0627 | 0.0028 | −0.0570 | −0.0683 | replica-part |
| mlp_11 | x | 5 | −0.0118 | 0.0010 | −0.0098 | −0.0138 | replica-part |
| mlp_11 | z | 5 | −0.0760 | 0.0049 | −0.0662 | −0.0858 | replica-part |

Non-gate layers: gap_x ∈ [−0.0317 (mlp_9), 0.0 (mlp_3)]; all z cells at
mlp_0/3/6/9 invalid in all 5 seeds (FVE < 0.9, same pattern as E1/E2).

**Verdict vs pre-registered expectation: REPLICA** (`outputs/multiseed_verdict.json`).
Both gate layers, both representations: mean+2std < 0.05; the E1 gap ≤ 0 result is
stable across 5 seeds.

Realized mean ‖Δx‖ @ mlp_10 per family (min–max over seeds; target 1.9941, ±20%;
**within_tol 25/25 cells, `matched_dx_ok` = True in all seeds** — no per-seed
recalibration was needed): fgsm 1.9626–2.0076; gaussian_noise 2.0058–2.0715;
gaussian_blur 1.7597–1.8201; jpeg_compression 2.0180–2.0780; random_dropout
2.0545–2.1091. Per-seed values in `outputs/runs/seed<s>/metrics.json`.

Sanity, all 5 seeds: `clean_alignment_ok` = `labels_align_ok` = True; FGSM ASR
0.762–0.785; FVE @ mlp_10 0.9368–0.9388, @ mlp_11 0.9475–0.9487 (all ≥ 0.9).

**Caveat (reported, not relaxed):** SAE `dead_feature_fraction` @ mlp_11 exceeds the
0.30 health bound in seed 44 (0.349) and seed 45 (0.311); FVE passes in both. The
pre-registered z-validity rule for this run was FVE ≥ 0.9 (per the commissioning
spec), so these cells count as valid above. Robustness: excluding both seeds' z cells
at mlp_11 leaves n=3, gap_z mean −0.0791 — verdict unchanged. Flagged for
Breno/advisor; whether the dead-fraction bound should also gate z here is their call.

Narrative/interpretation = advisor call (report + archive; do not interpret).
