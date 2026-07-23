# 2026-07-23 — jpeg-matched-l2-dx: ‖Δx‖ @ mlp_10 for benign_jpeg_compression (matched-L2, ε=0.004)

## Question

The attack-lib smoke (`experiments/2026-07-21_attack-lib-smoke/outputs/smoke_results.json`)
measured the mean activation displacement ‖Δx‖ @ mlp_10 for only 3 of the 4 matched-L2
benign families — noise 0.190, dropout 0.215, blur 0.586 — plus FGSM 2.001. JPEG was left
out, and the paper (`interp_adversarial_image_paper`, fig_amplification) currently carries
the caveat "JPEG's displacement was not measured in this run". **This run closes that
measurement cell**: per-image ‖Δx‖ @ mlp_10 for `benign_jpeg_compression` under matched
input-L2 calibration (target L2 ≈ 6.9, the ε=0.004 FGSM budget).

Scope addition (Breno, 2026-07-23, mid-session): also measure ‖Δx‖ for **stego**
(perturbation control, input L2 = 2.24, NOT matched-L2, ASR ≈ 0 — reported with that
qualification, never as an attack).

## Pre-declared expectation [EXPLORATORY]

- **jpeg**: mean ‖Δx‖ @ mlp_10 in the same order as the other matched benigns
  (~0.2–0.6). If instead it lands at attack scale (~2), that is a FINDING to report
  prominently, not an error to hide.
- **stego**: no pre-declared range (added mid-scope); reported as measured, with the
  caveat that its input L2 (2.24) is ~3× below the matched budget.

This is measurement, not gate evaluation — no frozen gate is touched.

## Protocol

1. Reuse frozen activations (no re-attack, no re-collect — see `reuse:` in `params.yaml`):
   - **mlp_10 (canonical)**: `2026-06-30_decomp-eps0004/outputs/acts_mlp10/`
     (`clean/`, `benign_jpeg_compression/`, `stego/`; 50 batches × 32 = 1600 imgs) —
     the SAME base the smoke used for the reference families, so numbers are 1:1
     comparable.
   - **mlp_11 (secondary)**: jpeg from
     `2026-06-29_h2-v2-eps0004/outputs/h2_crossval/matched/jpeg_compression/activations/activations/`
     (own co-located `clean/`); stego from
     `2026-06-23_corrected-rerun/outputs/h1_sweep/0004/activations/activations/`.
   - **mlp_0/3/6/9: activations do NOT exist on disk** for these families (hooks were
     registered for encoder_layer_10/11 only — see the `collect_activations.log` of each
     source run). Not regenerated: out of scope for this cell.
2. `python -m adv_interp.cli.compute_displacement` per (family, layer):
   mean-pool over tokens then per-image ‖Δx‖₂, paired by source image
   (`analysis.displacement.mean_pool_displacement`). `TARGET_LAYER` explicit (env + `--layer`).
3. Sanity checks (CLAUDE.md §5), emitted into `displacement_summary.json`, job FAILS if
   any fails:
   - **Input-L2 vs theory**: recompute per-image input L2 (normalized space, same code
     path as `scripts/cross_validation.sh` l2_report) from the frozen attack images;
     must reproduce jpeg 6.907 (ratio 1.008 to FGSM) and stego 2.239 from
     `2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json` `l2_report`.
   - **Clean-alignment guard**: labels identical batch-for-batch across all activation
     sources used, and clean activations (mlp_10) allclose between `acts_mlp10/clean`
     and the co-located cleans of the 06-29/06-23 source runs.
   - **Layer provenance**: layer recorded per-row in every CSV.
4. Runs on a compute node via sbatch (login node is ~2GB — never load a full activation
   family there). CPU-only, code materialized at the recorded `SOURCE_SHA` via
   `git worktree`.

## Run

```bash
sbatch experiments/2026-07-23_jpeg-matched-l2-dx/sbatch/job.sh
```

## Outputs (the only citable artifacts)

- `outputs/displacement_jpeg_mlp_10.csv` — per-image (n=1600): source_idx, family, eps,
  layer, dx_norm, x_clean_norm. **The cell this run exists for.**
- `outputs/displacement_stego_mlp_10.csv` — same, stego @ mlp_10.
- `outputs/displacement_jpeg_mlp_11.csv`, `outputs/displacement_stego_mlp_11.csv` —
  secondary layer.
- `outputs/displacement_summary.json` — mean/std/min/max per (family, layer),
  x_clean_norm_mean, measured input-L2 (with source citation), smoke reference values,
  sanity-check booleans.

## Status

- [x] Scaffold committed (SHA-pinned job @ dbd9072, commit 47223f0)
- [x] Job submitted (job 806927, 2026-07-23)
- [x] Job COMPLETED (2:01 wall, cidia, exit 0:0)
- [x] Sanity checks pass (l2_match_ok, clean_alignment_ok, labels_align_ok — all true)
- [x] Results table filled from `outputs/`
- [x] CLUSTER_NOTES.md + RESEARCH_LOG.md updated

## Results

Source: `outputs/displacement_summary.json` (per-image CSVs alongside, n=1600 each).
Input-L2 recomputed from frozen attack images reproduces the
`2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json` `l2_report` exactly
(rel_err 0.0 for jpeg, stego, fgsm).

| family | layer | ‖Δx‖ mean ± std | min / max | x_clean_norm mean | input L2 (measured / ref) |
|---|---|---|---|---|---|
| benign_jpeg_compression | mlp_10 | 0.2836 ± 0.1649 | 0.0603 / 1.9210 | 10.0005 | 6.9072 / 6.9072 (ratio 1.008 FGSM) |
| stego | mlp_10 | 0.0897 ± 0.0920 | 0.0029 / 1.2627 | 10.0005 | 2.2392 / 2.2392 (NOT matched) |
| benign_jpeg_compression | mlp_11 | 0.1964 ± 0.1257 | 0.0325 / 1.2269 | 8.4004 | (same images as mlp_10) |
| stego | mlp_11 | 0.0664 ± 0.0683 | 0.0014 / 0.6656 | 8.4004 | (same images as mlp_10) |

Smoke reference @ mlp_10 (same clean base): noise 0.190 · dropout 0.215 · **jpeg 0.284**
· blur 0.586 · fgsm 2.001.

**Reading (factual)**: jpeg lands inside the pre-declared benign band (~0.2–0.6), between
dropout and blur — ~7× below FGSM at matched input-L2 (ratio 1.008). Expectation met; the
fig_amplification caveat can be removed (paper-repo edit pending, not done here). Stego
(0.090 @ mlp_10) sits below all benigns, consistent with its ~3×-smaller input budget;
it remains a perturbation control, not an attack. Note the jpeg per-image tail reaches
1.92 (≈ FGSM mean) — visible in the CSV, mean/std unaffected.
