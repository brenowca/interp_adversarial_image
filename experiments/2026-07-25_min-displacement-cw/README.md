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
- [x] full (job **807621**, MAX_BATCHES=50, STEPS=112, BSS=8, c_init=0.1 → 896
      fwd+bwd per image). COMPLETED 04:40:52 on poti5, exit 0.
- [x] **re-analysis (job 807686, COMPLETED 09:23, exit 0)** — the full run's own sanity
      checks FAILED and were fixed downstream. **The attack was not re-run**: the images,
      activations and latents on disk were always correct; only the row *join* was wrong.
      1. **Row order.** `collect_activations` renumbers its output `batch_{enumeration
         index}` over `sorted(glob)`, so reading it back sorted permutes the source blocks
         once there are ≥11 files (`batch_10` sorts before `batch_2`): activation file
         `batch_10` held records block `batch_18`. `analyze.py` now maps every
         activation-derived array back to `attack_records` order by matching label vectors
         block-by-block (a *verified* bijection, not an assumed renumbering). The
         cross-check validates the fix: attacker ‖Δx‖ vs `compute_displacement` went
         **0.548 → 6.66e-07**. **A 3-batch smoke cannot catch this** — with 3 files the
         permutation is the identity. Latent hazard for any per-example join, not just here.
      2. **Clean-correct conditioning.** 64 images (exactly 1 − clean_acc 0.96) are already
         misclassified, so the search "succeeds" at step 0 with **zero** displacement.
         Those are not attacks. `clean_predictions.py` flags them per image and the floor
         set now conditions on clean-correct — which removes 64 zeros and therefore moves
         the headline **up** (0.2932 → 0.2980), the conservative direction. Two independent
         counts agree (64 clean-wrong == 64 zero-displacement rows).
- [x] README VERDICT + honest reading; `RESEARCH_LOG.md` entry drafted
      (interpretation advisor-pending)

> ⚠️ `outputs/smoke/` predates both fixes below (old schema, unconditioned floor set) and
> its heavy dirs were deleted. It is a plumbing record only — **do not cite it**.

## Results (all read from files under `outputs/full/`)

| Metric | Value | Source |
|---|---|---|
| n / clean-correct / floor set | 1600 / 1536 / **1536** | `floor_summary.json` |
| ASR on clean-correct / `compute_asr` | **1.0000** / 1.000 (clean acc 0.96) | `floor_summary.json`, `asr_cw_mindisp.json` |
| **Floor ‖Δx‖ @ mlp_10 (median, IQR)** | **0.2980**, [0.2353, 0.3679] (mean 0.3048 ± 0.0926, min 0.0800) | `floor_summary.json` |
| **Fraction of floors ≤ 0.30** | **0.5072** | `floor_summary.json` |
| Floor ‖Δx‖ @ mlp_11 (median) | 0.5787 (frac ≤ 0.30 = 0.0690) | `floor_summary.json` |
| Input L2 pixel / normalized (median) | 8.3882 / 37.1084 — **L∞ pixel 0.1369** | `floor_summary.json` |
| AUC **x** @ mlp_10 / mlp_11 (floor set) | 0.9992 ± 0.0007 / 0.9998 ± 0.0002 | `detection_auc.json` |
| AUC **z** @ mlp_10 / mlp_11 (floor set) | 0.9897 ± 0.0029 / 0.9859 ± 0.0042 | `detection_auc.json` |
| ⊥ energy / AUC full-⊥-∥ (E12a, n=1536) | 92.40% / 0.9996-0.9997-**0.7804** | `perp_parallel.json` |
| ⊥ energy / AUC full-⊥-∥ (E12b local mlp_10, n=256) | 98.66% / 0.9967-0.9940-**0.5179** | `perp_parallel.json` |
| SAE health mlp_10 / mlp_11 | FVE 0.938 dead 0.030 (pass) / FVE 0.947 **dead 0.366 FAIL** | `detection_auc.json` |
| Attack wall / throughput | 14 038 s; 9.79 s/img/1000 steps | `floor_summary.json` |
| **VERDICT** | **branch 1 — floor lands in the benign band (≤0.30), marginally** | `verdict.json` |

Anchors for placement: jpeg matched-L2 **0.2836** (AUC z **0.6038**) · stego 0.0897 ·
CW input-L2 1.8109 · FGSM ε=0.004 2.0011 (all ‖Δx‖ @ mlp_10; sources in
`floor_summary.json` / `verdict.json`).

## Honest reading

**Branch 1, but by a hair — the right description is that the floor distribution
*straddles* the benign anchor rather than sitting below it.** The median floor is
0.2980 against a pre-registered benign band of 0.30, and 50.7% of the floor set is at
or below it. What is solid is the existence claim the cell was about: on every one of
the 1536 images the model classifies correctly when clean, an attack that flips top-1
exists at an activation displacement of order 0.3 at mlp_10 — the jpeg-matched-L2 scale
(0.2836), an order of magnitude below FGSM ε=0.004 (2.0011) and 6× below E7's
input-L2-minimal CW (1.8109). The empty cell of the design matrix is occupiable, and it
took an attack that optimizes the right objective to occupy it: minimizing *input* norm
(E7) does not get you there.

**The floor is an upper bound and must be quoted as one.** We found success at that
displacement, so the true minimum is ≤ it; nothing here says a smaller one does not
exist. Two facts bear on how tight the bound is, and they point in opposite directions:
`pareto_trace.csv` shows the median successful displacement flat at ≈0.307–0.315 from
c=0.1 down to c=0.0125 before ASR starts degrading, which reads as the search bottoming
out rather than running out of budget; but the run also spent 112 inner steps instead of
the ~200 the brief sketched (a throughput-driven reallocation, `params.yaml:
attack.search_budget_rationale`), and a less-converged search can only *overstate* a
floor. The safe sentence is "we did not find success below ≈0.24 (Q1) under this
attack", never "it is impossible below".

**The cost is paid in input space, and it is not subtle.** To hold the activation nearly
still while flipping the label, the attack spends a median pixel-space L∞ of 0.1369 —
34× the ε of FGSM@0.004 — and a pixel L2 of 8.39. These are visibly perturbed images.
That is not a defect of the run, it is the §0 (C-1) point in its sharpest form: input
norm and activation displacement are not merely distinct axes, they trade off against
each other, and an attacker who wants invisibility to a displacement detector buys it
with visibility to the eye.

**One result needs Breno before it goes anywhere near the paper.** At essentially matched
displacement — floor median 0.2980 vs jpeg matched-L2 0.2836 — the detector's z-AUC is
0.9897 here against 0.6038 for jpeg (`2026-06-29_h2-v2-eps0004/outputs/h2_crossval/
metrics.json`). Under the reading that detectability is a function of ‖Δx‖ alone those two
should coincide; they differ by ~0.39 AUC. This has the shape of E7's pre-stated
**branch (b)** ("‖Δx‖ small AND detection AUC ≥ ~0.8 → adversarial structure is visible to
the probe beyond displacement; the paper's conclusion changes, not the criterion"). It is
reported, not interpreted, and there is a live alternative explanation this run cannot
exclude: the input perturbation is enormous compared to jpeg's, so the displacement —
small in norm — may simply point somewhere far off the data manifold, which a linear probe
on 768 dimensions can read as *direction* without reading magnitude. Distinguishing
"adversarial structure" from "input-driven OOD direction" needs a control this run does
not contain (e.g. a benign family matched to the floor's input L∞, or the same attack
constrained to jpeg-like input norm). **Scope call is Breno's.**

**The mechanism axis is consistent with E12 and, if anything, sharper.** 92.40% of the
floor displacement is orthogonal to the functional subspace at the head rep (FGSM: 87.75%),
and the detector's signal lives entirely there: AUC ⊥ 0.9997 ≈ AUC full 0.9996, while the
∥ component alone gives 0.7804. Locally at mlp_10 the split is starker — 98.66% ⊥, and ∥
alone is 0.5179, i.e. chance. So even for an attack explicitly optimized to move the
activation as little as possible, what the detector reads is the part of the displacement
that is *not* the attack.

**Caveat on `z@mlp_11`:** its SAE has `dead_feature_fraction` 0.366, failing the 0.30 gate
(FVE 0.947 passes). Reported as measured, not relaxed — same pendency already open from
2026-07-23. The `x` readings at mlp_11 are unaffected.
