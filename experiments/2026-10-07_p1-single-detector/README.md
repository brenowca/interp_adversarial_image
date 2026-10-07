# 2026-10-07 — P1 single detector across layers × seeds (JOURNAL_V3 §3)

**Status (2026-10-07 evening): confirmatory cells for seeds 42/44/46 done (job 829461, poti3);
gate not reached until seeds 43/45 exist.** P1 was FROZEN 2026-10-07 (x and z confirmatory) with a
pre-results amendment (JOURNAL_V3 §3). Earlier text below documents the outcome-blind prep, when P1
was `[TO FREEZE]`. Nothing here crosses a detector score with a family outside the
calibration cell. `collapse_driver.py` enforces this: it refuses to score any other
cell until the P1 `Freeze:` line reads `[FROZEN …]` (verified: refusal message in the
session log, cell mlp_10/z/42/iqr).

## What is here

| File | Role |
|---|---|
| `../2026-07-22_collapse-e5/collapse_driver.py` | P1 driver, generalized **in place** (`--layer --rep {x,z} --seed --band {fixed,iqr}`, `--outcome-blind`, freeze guard, P1 cell stats + `p1_cell.csv`). E5 behaviour = default cell; pre-generalization version at `a48b3fb`. |
| `reduce_acts.py` | One pass over 6-layer acts → per layer: `x` (mean-pooled acts), `z` (SAE latents, `encode_latents` arithmetic), labels, labelled per-example ‖Δx‖ (`compute_displacement` arithmetic, + `label`). |
| `step0_equivalence.py` | Step 0: playground (multiseed seed 42) vs E1 seed 42 — labels, ‖Δx‖ (6 layers), z re-encoded with E1 SAEs. |
| `sbatch/calib_repro.sh` | Calibration-cell reproduction on a pinned node. |
| `sbatch/regen_seeds.sh` | Regenerate one seed (attacks + acts in `$SCRATCH`) → `reduce_acts` → fidelity vs the seed's reference run. |

Outputs: `outputs/step0_equivalence.json`, `outputs/calib_repro*/`, `outputs/runs/seed*/`
(`displacement.csv`, `reduce_meta.json`, `alignment.json`, `regen_fidelity.json`
tracked; `reps_*.pt` gitignored), `outputs/smoke/` (3-batch smokes, not citable).

## Step 0 results (source: `outputs/step0_equivalence.json`)

Playground = `2026-07-23_h2-matched-dx-multiseed/outputs/runs/seed42/work/acts` (tupi3,
RTX 4090). E1 = `2026-07-22_h2-matched-dx` (poti5, RTX 4070).

- Labels: identical, every family × layer.
- ‖Δx‖ blur / jpeg: max |Δ| ≤ 9.5e-7 (all layers) → same source images, same forward.
- ‖Δx‖ FGSM: max |Δ| 3.7e-3 @ mlp_10, 9.7e-3 @ mlp_11 (GPU numerics).
- ‖Δx‖ **gaussian noise / random dropout: different realizations** — max |Δ| 3.56 / 3.52
  @ mlp_10. **The playground is NOT the same data as E1 for these two families.**
- z (playground re-encoded with E1 SAEs) vs E1 latents: max |Δ| 0.65 @ mlp_10 (driven by
  noise/dropout).
- reduce_acts vs the multiseed run's own `disp/` @ mlp_10: ≤ 9.5e-7 (float summation order).

**Cause (verified by smoke):** the benign random draws depend on the GPU model (CUDA RNG).
Regenerating seed 42 on poti (RTX 4070, = E1) reproduces E1's noise / dropout / blur /
jpeg ‖Δx‖ **exactly** (|Δ| = 0, rows 0–63, mlp_0 and mlp_10) and FGSM to ≤ 4.4e-4
(`outputs/smoke/seed42`, job 829400). Seed 43 regenerated on poti (RTX 4070) vs the
archive (cidia, RTX 2080 Ti): noise/dropout differ (median |Δ| 0.20 / 0.30), others ≤ ~1e-2
(job 829399).

Consequence: each seed is regenerated on its **original GPU model** — 42 → poti (4070),
44, 46 → tupi (4090), 43, 45 → cidia (2080 Ti; reserved for another user until
2026-10-12). Seed 42 `x` comes from the poti regeneration, not the playground.
(`outputs/step0_equivalence.json` was computed on the playground reduction, now at
`outputs/runs/seed42_playground_tupi3/`.)

**Seed 42 regenerated on poti3 (job 829402) vs E1** (`outputs/step0_regen42_vs_e1.json`,
`outputs/runs/seed42/regen_fidelity.json`, `alignment.json`):
- ‖Δx‖ noise / blur / jpeg / dropout: **bit-exact at all 6 layers**.
- z (re-encoded with E1 SAEs) for clean + 4 benigns: **bit-exact at all 6 layers**.
- FGSM: ‖Δx‖ max |Δ| 1.29e-3 @ mlp_10 (1.95e-3 @ mlp_11); z max |Δ| 4.2e-4.
- labels + clean images aligned across family runs.

So seed 42 `x` (`outputs/runs/seed42/reps_<layer>.pt`) is E1-consistent. The driver's
seed-42 defaults keep E1's z latents and E1's `displacement.csv` (the published cell),
so FGSM `x` rows carry ≤ 1.3e-3 ‖Δx‖ discrepancy against the band variable.

## Outcome-blind band diagnostics, seed 42 (source: `outputs/band_diag/seed42_<layer>/band_diagnostics.json`)

Proposed P1 band = FGSM IQR of ‖Δx‖ per layer; n per family in the band (min n = 100):

| Layer | band | fgsm | noise | blur | jpeg | dropout | insufficient |
|---|---|---|---|---|---|---|---|
| mlp_0 | [0.064, 0.103] | 800 | 0 | 63 | 1 | 1 | all 4 benigns |
| mlp_3 | [0.704, 1.170] | 800 | 3 | 1137 | 56 | 23 | noise, jpeg, dropout |
| mlp_6 | [1.048, 1.528] | 800 | 988 | 1031 | 161 | 887 | — |
| mlp_9 | [1.145, 1.709] | 800 | 421 | 303 | 726 | 375 | — |
| mlp_10 | [1.210, 2.400] | 800 | 944 | 738 | 833 | 920 | — |
| mlp_11 | [0.583, 1.372] | 800 | 838 | 752 | 889 | 821 | — |

SAE health, seed 42 (E1 SAEs, `sae_health.json`): FVE < 0.9 at mlp_0/3/6/9
(0.753 / 0.779 / 0.720 / 0.697); mlp_11 dead 0.366 > 0.30; only mlp_10 passes both.

Regenerating one seed: `sbatch --array=<seed-43> --partition=<gpu-model partition>
--export=ALL,SOURCE_SHA=<sha> sbatch/regen_seeds.sh` (seed 42: `--array=0` +
`SEED=42`). ≈ 15–20 min on 1 GPU, 8 CPU, 32G; ~40 GB transient in node-local `$SCRATCH`.

## P1 step 2 — calibration-cell reproduction

Cell mlp_10 / z / seed 42 / fixed [1.8, 2.2]; reference
`../2026-10-07_p1-calibration-cell/outputs/metrics.json` (scores from
`../2026-07-22_collapse-e5/outputs/collapse_table.csv`, job 806642 on tupi1).

| Where | per-example scores vs published | cell numbers vs published |
|---|---|---|
| stats path fed the published scores | (same input) | **bit-exact**, all 4 families (auc, CI, null, n) |
| poti3 (job 829398; `outputs/calib_repro_poti3`) | max \|Δ\| 0.105, not bit-identical | AUC equal to 3 d.p.: noise 0.5114 vs 0.5115, blur 0.9096 vs 0.9096, jpeg 0.8611 vs 0.8611, dropout 0.7737 vs 0.7735; held-out AUC 0.9325 vs 0.9325 |
| draco6 (Xeon E5-2640 v2, local; `outputs/calib_repro_draco6`) | max \|Δ\| ≈ 1.0 | noise 0.521, blur 0.902, jpeg 0.855, dropout 0.768; held-out 0.9321 |
| tupi1 (job 829397, original node) | cancelled 2026-10-07 (Breno: confirmatory pinned to poti3) | — |

Reading (operational): the AUC/CI/null code path is exact; the divergence is in the
logistic fit. LBFGS converges (~115 iterations, no warnings) but the clean-vs-FGSM train
fold is perfectly separable (train acc 1.0), so the solution at tol 1e-4 is weakly
determined and examples with extreme standardized features flip under BLAS/CPU-dependent
rounding. Not a code bug; a numerical-environment dependence of the scores.

## Status

- [x] Step 0 inventory + playground-vs-E1 equivalence (not equivalent for noise/dropout; cause found)
- [x] Step 2: driver generalized in place; freeze guard; stats path bit-exact; full cell reproduced to 3 d.p. on poti3
- [x] Step 2: reference node for P1 detector fits = poti3 (Breno 2026-10-07); tupi1 test 829397 cancelled
- [x] Step 3: seed 42 E1-consistent regen on poti (job 829402) — ‖Δx‖ at 6 layers, x, z
- [x] Step 3: seeds 44, 46 on tupi2 (job 829403) — ‖Δx‖ @ mlp_10 bit-exact vs archive, 5 families
- [ ] Step 3: seeds 43, 45 — need cidia (reserved to 2026-10-12) or Breno's OK for fresh draws
- [x] Step 4 (partial): seeds 42/44/46 × 6 layers × {x,z} (job 829461, poti3, SHA 42855e5)
- [ ] Step 4: seeds 43, 45 (after cidia regen) → resubmit `p1_run.sh` with `SEEDS="43 45"`
- [ ] Step 5: branch (needs all 5 seeds); plots (`p1_heatmap_{x,z}`, `p1_seeds`, `p1_score_grid_{x,z}`, `p1_alarm`) not yet implemented

## P1 confirmatory — partial (seeds 42, 44, 46; source: `outputs/confirm/`)

Job 829461 on poti3 (i7-14700KF), SHA 42855e5. Driver `collapse_driver.py` (amendment (i),(iii));
aggregation `p1_aggregate.py` (amendment (ii), consistency, branches, reading table).

Sanity (all from `outputs/confirm/`):
- `calib_stats_check.json`: stats path on the published scores bit-exact (all families, auc/CI/null/n).
- `calib_node_check.json`: calibration re-fit on poti3 identical to the earlier poti3 re-fit (max |Δscore| 0.0).
- 36/36 cells: label_alignment_ok, fold_replication_ok; dx_label_join_ok True for seeds 44/46 (seed 42 dx CSV has no label column → None).
- Held-out single-detector AUC per cell (`cells/*/metrics.json`): x 0.9673–1.0, z 0.8856–0.9999.

Per-cell table: `p1_cells.csv` (one row per layer × seed × rep × family). Seed-aggregated
(3 seeds, `p1_layer_agg.csv`), x: noise no-premium at mlp_6/9/10/11 (seed-mean AUC 0.378 / 0.261 /
0.296 / 0.296); blur, jpeg, dropout premium at mlp_6/9/10/11; mlp_0 insufficient for all four
families, mlp_3 insufficient except blur (premium). z (gated at mlp_10 only): noise 0.490
[0.46, 0.52] no-premium; blur 0.903, jpeg 0.846, dropout 0.744, premium.

Gate (`p1_gate.json`): **not reached (incomplete)** — x misses 12 gated cells (seeds 43, 45 × 6
layers), z misses 2 (seeds 43, 45 @ mlp_10). No consistency verdict exists yet (mlp_10 criterion
needs ≥ 4/5 seeds).
