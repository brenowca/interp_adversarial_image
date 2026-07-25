# 2026-07-25 — Minimal-**displacement** attack (design matrix §0 empty cell)

**Plan:** `EXPERIMENT_PLAN_ATTACKS.md` §0 (design matrix) + §E7 lineage.
**Label:** [EXPLORATORY] — additive. **No frozen gate is defined, relaxed or re-evaluated here.**

## Question

The design matrix has one cell occupied only by a *candidate*: **adversarial meaning
at benign displacement scale**. E7 tested the candidate (CW-L2, minimal *input* norm)
and it landed at ‖Δx‖ = 1.811 @ mlp_10 — the FGSM scale (2.001), not the benign scale
(jpeg matched-L2 0.284). Minimal input norm does not buy minimal activation
displacement.

So we occupy the cell **by construction**: for each image, find the **smallest
activation displacement ‖Δx‖ at mlp_10 we can find that still flips top-1** — the
*displacement floor* — and ask what the detector does on the floor set.

## The attack (new code, not a reuse of torchattacks.CW)

`src/adv_interp/attacks/cw_min_displacement.py`. Per image, minimize

    L(w) = ‖h_L(x(w)) − h_L(x_clean)‖₂²  +  c · max( margin(x(w)), −κ )

* `x(w) = ½(tanh(w)+1)` — CW change of variables in **pixel [0,1] space**; the box
  holds by construction and nothing is ever clamped in normalized space (bug nº1).
* `h_L` = mean-pooled activation at `encoder.layers.encoder_layer_10.mlp` — the SAME
  representation the detector reads (strongest form of the question).
* `margin` = `logit_true − max_{i≠true} logit_i` (CW f6); success ⟺ top-1 flips and
  `margin ≤ −κ`; **κ = 0** in the main run.
* Adam inside (`STEPS`), **binary search on c outside** (`BSS`: halve on success,
  ×10 while unbounded) → converge on the smallest attack weight that still succeeds.
* Floor(image) = the **smallest realized ‖Δx‖ among all steps that succeeded**.

Why `torchattacks.CW` cannot answer this: it minimizes the **input** L2, a different
objective (E7 is exactly that experiment).

Contract tests: `tests/test_cw_min_displacement.py` — (a) `success` ⟹ top-1 ≠ true
label; (b) realized ‖Δh‖ shrinks monotonically as c falls, until success stops
(sanity of the binary search); (c) every iterate is a valid image in [0,1] pixels;
(d) the reported ‖Δx‖ equals a fresh recomputation (the quantity
`cli/compute_displacement` measures downstream).

## Pre-registration (fixed BEFORE the full run — not tuned post hoc)

- **"Benign scale"** ≡ ‖Δx‖ ≤ **0.30** @ mlp_10 (anchored on jpeg matched-L2 = 0.2836,
  `2026-07-23_jpeg-matched-l2-dx/outputs/displacement_summary.json`).
- **Success** ≡ top-1 misclassification, κ = 0.
- **Floor(image)** = smallest realized ‖Δx‖ among successful steps.
  **ASR** = fraction of images with ≥1 successful step in the search.
- **Primary reading** = the distribution of the floor (median, IQR, fraction ≤ 0.30)
  and the detection AUC on the **floor set vs clean** (reps `x` and `z`, layers
  `mlp_10` and `mlp_11`, grouped-CV k=5).
- **Interpretation guardrail (binding):** the floor is an **UPPER BOUND on the true
  minimum** — a successful attack was found there, so the minimum is ≤ it. It is
  never evidence that no smaller displacement exists. "Impossible below X" is a
  sentence this experiment cannot write; the honest form is "we did not find success
  below X under this attack".

### The three outcomes, stated in advance (reported neutrally, whichever lands)

1. **Floor in the benign band (median ≤ 0.30)** → the cell is occupiable: a genuine
   attack at benign displacement scale; the displacement detector is blind to it.
2. **Floor stays high (~1.5–2.0)** → "we did not find success below X under this
   attack" — hedged, possibly an optimizer limit, not a fundamental one.
3. **Gradual trade-off** → sketch the frontier (‖Δx‖, ASR, AUC) from the binary-search
   steps, which `pareto_trace.csv` records for free.

## Reuse (nothing regenerated)

| Artifact | Path | Why |
|---|---|---|
| Clean source images (1600) | `experiments/2026-07-21_cw-attack/outputs/full/gen/attacks/clean` | same images as E7 ⇒ paired comparison; symlinked under `outputs/<tag>/gen/attacks/clean` with identical file names so every `sorted(glob)` downstream pairs row-for-row |
| SAE @ mlp_10 | `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/sae/sae/sae.pt` | clean-only, encode-only (cross-eval contract). FVE 0.938, dead 0.030 |
| SAE @ mlp_11 | `experiments/2026-07-22_h2-matched-dx/outputs/runs/sae_mlp_11/sae/sae.pt` | clean-only, encode-only. FVE 0.947, **dead 0.366 > 0.30 gate** → `z@mlp_11` is reported with that gate marked FAILED, not relaxed |
| Model | `config/model/vit_b16.yaml` + `outputs/checkpoints/vit_b16_cifar10.pt` (May head, val_acc 0.952) | canonical |
| AUC / ‖Δx‖ / ⊥∥ | `detection.evaluation.grouped_cv_auc`, `cli/compute_displacement`, `analysis/jspace` + `cli/compute_jacobian` | single sources of truth |

## Protocol (`sbatch/job.sh`, SHA-pinned worktree, `PYTHONPATH` → worktree)

pytest → `run_attack.py` → `collect_activations` (mlp_10+mlp_11) → `compute_asr` →
`compute_displacement` ×2 layers → `encode_latents` ×2 SAEs → `jspace_floor.py` →
`analyze.py`.

## Run

```bash
# SMOKE (96 imgs, short search) — validates the chain and measures throughput
sbatch --time=01:00:00 --export=ALL,RUN_TAG=smoke,MAX_BATCHES=3,STEPS=50,BSS=4,E12B_MAX=32 \
  experiments/2026-07-25_min-displacement-cw/sbatch/job.sh
# FULL (1600 imgs) — STEPS/BSS set from the smoke's measured throughput
sbatch experiments/2026-07-25_min-displacement-cw/sbatch/job.sh
```

## Deliverables (`outputs/<tag>/`)

| File | Content |
|---|---|
| `min_displacement_floor.csv` | per image: floor ‖Δx‖ @ mlp_10 and mlp_11, best c, success, input L2 (pixel + normalized), final margin |
| `floor_summary.json` | n, ASR, median/IQR/mean/std, fraction ≤ 0.30, comparison anchors with their source files |
| `detection_auc.json` | AUC(x), AUC(z) @ mlp_10/mlp_11, floor set and all images, + SAE health (gates reported, not relaxed) |
| `perp_parallel.json` | ⊥/∥ decomposition of the floor displacement: E12a (exact, head rep) + E12b (local, mlp_10), energy fractions + projection ablation |
| `pareto_trace.csv` | (‖Δx‖, ASR, AUC) at each binary-search step — the frontier, free |
| `sanity.json` | CLAUDE.md §5 checks |
| `attack_records.csv`, `attack_meta.json` | raw per-image bookkeeping + timing/throughput |

## Status

- [x] smoke (job **807618**, `RUN_TAG=smoke`, MAX_BATCHES=3, STEPS=50, BSS=4) —
      COMPLETED 4:32 on poti5 (RTX 4070), exit 0. Chain end-to-end; all deliverables
      written; sanity all green (`clean_alignment_ok` true, attacker ‖Δx‖ vs
      `compute_displacement` max diff 3.7e-6, pixel box [3.9e-7, 1.0], ASR 1.000 both
      ways). Throughput **9.78 s/image/1000 fwd+bwd steps**. Diagnostics only, not
      citable: floor median 0.424 @ mlp_10, 13.5% ≤ 0.30, and ‖Δx‖ still falling at
      the last search step ⇒ full run gets more outer steps from a lower `c_init`
      (see `params.yaml: attack.search_budget_rationale`).
- [ ] full (job **807621**, MAX_BATCHES=50, STEPS=112, BSS=8, c_init=0.1 → 896
      fwd+bwd per image ≈ 3.9 GPU-h)
- [ ] README VERDICT + honest reading paragraph; `RESEARCH_LOG.md` entry drafted
      (interpretation advisor-pending)

## Results (fill from files under `outputs/full/`)

| Metric | Value | Source |
|---|---|---|
| n / floor set (successes) | — | `floor_summary.json` |
| ASR (internal / compute_asr) | — | `floor_summary.json`, `asr_cw_mindisp.json` |
| Floor ‖Δx‖ @ mlp_10 (median, IQR) | — | `floor_summary.json` |
| Fraction of floors ≤ 0.30 | — | `floor_summary.json` |
| Floor ‖Δx‖ @ mlp_11 (median) | — | `floor_summary.json` |
| Input L2 (pixel / normalized, mean) | — | `floor_summary.json` |
| AUC x @ mlp_10 / mlp_11 (floor set) | — | `detection_auc.json` |
| AUC z @ mlp_10 / mlp_11 (floor set) | — | `detection_auc.json` |
| ⊥ energy fraction / AUC full-⊥-∥ | — | `perp_parallel.json` |
| **VERDICT (branch 1 / 2 / 3)** | — | `verdict.json` + reading below |

Anchors for placement: jpeg matched-L2 0.2836 · stego 0.0897 · CW input-L2 1.8109 ·
FGSM ε=0.004 2.0011 (all ‖Δx‖ @ mlp_10; sources in `floor_summary.json`).
