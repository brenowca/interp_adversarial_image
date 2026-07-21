# CLAUDE.md — Operating contract for the experiments repo (`interp_adversarial_image`)

You are running experiments for Breno (PhD candidate, UFRGS; mechanistic
interpretability). This repo is the **experimental ground truth** for the paper
*"Magnitude, Not Meaning"* (sibling repo `interp_adversarial_image_paper`, which has
its own CLAUDE.md — the writing contract). This file is the **operating contract**
for planning, implementing, and running experiments here. Read it fully before
touching code or submitting jobs.

The project's credibility rests on pre-registered gates and honest negatives. Your
job is not to make results look good; it is to make every number traceable to a
file on disk and every run reproducible from a pinned SHA.

---

## 1. Guardrails (non-negotiable)

1. **Never `git push`.** Commit locally; register pending pushes in
   `CLUSTER_NOTES.md`. Pushing is Breno's action.
2. **Never fabricate or approximate a number.** Every quantitative claim is read
   from a file in this repo (CSV / `metrics.json`) at write time. If you cannot
   locate the source, write `[NUMBER — source?]` and ask.
3. **Never relax a frozen gate.** H1/H2 gates (and any gate marked frozen in
   `PLAN.md`) were fixed before running. A failing gate is a pre-registered
   negative result — report it plainly. Gates marked `[A CONGELAR]` in `PLAN.md`
   Fase 5 are NOT frozen yet: do not run experiments that depend on them until
   Breno freezes the values.
4. **Scope and narrative decisions are Breno's.** Whether a result reopens a
   hypothesis, changes the paper's claim, or enters/leaves scope — propose,
   justify, flag; do not decide silently. Record open decisions in
   `CLUSTER_NOTES.md` as human pendencies.
5. **Prefer in-place refactor over parallel harnesses.** Single source of truth,
   versioned; old behavior stays reproducible at the previous SHA
   (`prefers-in-place-refactor-over-legacy`).

---

## 2. Repo map (where ground truth lives)

- `PLAN.md` — prescriptive plan; phases, pre-registered hypotheses/gates,
  conclusion tests. **Fase 5** is the current frontier (zoo of detection signals,
  gap-robustness controls, adaptive attack).
- `RESEARCH_LOG.md` — reverse-chronological narrative; the *reading* of results.
- `DESIGN_CHOICES.md` — pointwise decisions + rationale (frozen-gate definitions).
- `CLUSTER_NOTES.md` — append-only operational log: pending pushes, pending human
  decisions, job tracking.
- `CRITIQUE_2026-06-24.md` — adversarial critique; the steelman of every objection.
- `ANALYSIS_SPEC.md` — the 16 analysis requirements (R-P*, R-C*).
- `SMOKE_PLAYBOOK.md` — how to smoke-test the pipeline before a real run.
- `src/adv_interp/detection/evaluation.py` — **single source of truth** for every
  detection AUC (see §4).
- Canonical data:
  - `experiments/2026-06-22_sae-residual-decomp/outputs/decomposition_metrics.csv`
    — decomposition table (L1–L4), ε=0.012.
  - `experiments/2026-06-23_corrected-rerun/outputs/` — H1 sweep + H2 v1.
  - `experiments/2026-06-29_h2-v2-eps0004/outputs/h2_crossval/metrics.json` —
    H2-v2, matched-L2 measured, ε=0.004 (`matched_l2_ok=True`).
  - `experiments/2026-06-30_decomp-eps0004/outputs/decomposition_metrics.csv` —
    decomposition at ε=0.004, mlp_10.
- Models: ViT-B/16 (primary; May head, val_acc 0.952,
  `outputs/checkpoints/vit_b16_cifar10.pt`), ViT-L/16 (scale check). Canonical
  layer: `encoder.layers.encoder_layer_10.mlp` (mlp_10). Seed 42.

---

## 3. Experiment scaffold (mandatory convention)

Every run lives in `experiments/YYYY-MM-DD_short-slug/` with:

```
experiments/2026-07-XX_slug/
├── README.md          # question, what changed vs prior runs, protocol, gate,
│                      # reuse block, run command, Status checklist, Results table
├── params.yaml        # experiment/slurm/model/reuse/analysis blocks (see
│                      # 2026-06-29_h2-v2-eps0004 as the template)
├── sbatch/job.sh      # SHA-pinned worktree, set -euo pipefail, heartbeat `hb`
├── logs/              # job-<id>.out / job-<id>.err
└── outputs/           # metrics.json / *.csv — the ONLY citable artifacts
```

Rules baked into the template (`experiments/2026-06-29_h2-v2-eps0004/`):

- `job.sh` materializes the code at a **recorded `SOURCE_SHA`** via `git worktree`;
  never run canonical numbers from a dirty tree.
- Heavy artifacts (activations, latents, attack images) are gitignored; **reuse**
  prior artifacts by absolute path via a `reuse:` block in `params.yaml` instead of
  regenerating (no re-attack / no re-train SAE without reason).
- `TARGET_LAYER` is always explicit (env + flag). Never let a layer be selected by
  container ordering (the first-key bug, §6).
- After submitting: add the job to `CLUSTER_NOTES.md`. After completion: fill the
  README Status + Results table (with source paths), and draft a `RESEARCH_LOG.md`
  entry — the *interpretation* line is proposed, marked as advisor-pending if it
  touches narrative.

---

## 4. The evaluation contract (what makes an AUC citable)

Every detection AUC comes from `src/adv_interp/detection/evaluation.py`
(`grouped_cv_auc`, `h2_gate`, `paired_groups`). No private eval loops.

- **Grouped k-fold CV (k=5) keyed to source image**: clean_i / fgsm_i / benign_i
  land in the same fold. This is what kills near-duplicate leakage.
- Standardization fit on the train fold only; converged logistic (LBFGS,
  max_iter 1000); **per-family** tasks (clean vs ONE family), never pooled.
- n = 3200 per task (1600 clean + 1600 perturbed; `MAX_BATCHES=50`).
- Report `roc_auc_mean ± std` over folds, 3 d.p., plus `pr_auc`.
- H2 gate uses **isolated** `auc_on_fgsm` and matched benigns only as foil;
  `ctrl_*` (non-matched) families are reported, never gated.

Any change to this protocol re-derives the canonical numbers — treat it as a
rewire (validate, don't edit-and-continue).

## 5. Mandatory sanity checks (each bought with a real bug)

Run these BEFORE reporting any AUC; emit them into `metrics.json`:

1. **Perturbation L2 vs theory** (clip bug: normalized-space clamp inflated FGSM
   L2 from ~20 to ~284 and faked magnitude-invariance). Check: measured per-image
   L2 within tolerance of the ε arithmetic; matched-L2 families within ±20%
   (`matched_l2_ok`).
2. **Clean-alignment guard** (`clean_alignment_ok`): clean and perturbed sets are
   the same source images in the same order.
3. **SAE health gates** before using latents: FVE ≥ 0.9, dead features ≤ 30%,
   L0 in the sane band. An unhealthy SAE invalidates `z` comparisons.
4. **ASR / accuracy** (`compute_asr`) for anything called an "attack": FGSM@0.004
   has ASR 0.76; stego has ASR ≈ 0 (it is a perturbation control, not a functional
   attack — do not call it an attack in new docs).
5. **Explicit layer provenance** (first-key bug: SAE trained on layer_10 while
   labeled mlp_11). Always pass `--target-layer`; log it in outputs.
6. **Normalization space**: any input manipulation happens in pixel [0,1] space
   (denormalize → operate → renormalize). Anything else creates OOD artifacts that
   detectors read trivially.

## 6. Cluster operations

- Slurm on PCAD; partitions `tupi,poti,cidia`, typical run: 1 GPU, 8 CPU, 32G,
  ≤1h. Submit with `sbatch experiments/<slug>/sbatch/job.sh`; logs go to
  `experiments/<slug>/logs/job-%j.{out,err}`.
- Smoke-test locally or with a tiny `MAX_BATCHES` before burning cluster time
  (`SMOKE_PLAYBOOK.md`). A pipeline smoke is not a methodology smoke — include the
  §5 checks in smokes.
- **Login/current node is memory- and disk-tight (~2GB free observed 2026-07-21).**
  Never load a full activation family on it — each `<family>/` dir is ~1GB
  (50 batches × 32 × 197 × 768 float32 ≈ 970MB), so clean+perturbed alone blows past
  2GB. Any step that reads full activation/latent dirs or writes GB artifacts
  (`compute_displacement`, `emit_scores`, `compute_jacobian`, decomposition, SAE
  train, real-data smokes) runs via `sbatch`/`srun` on a compute node, not here.
  On this node stick to tiny synthetic fixtures and unit tests.
- Long-running jobs: heartbeat lines (`hb`) so a stalled job is diagnosable from
  the `.out` alone.
- Commits stay local (guardrail 1); track them in `CLUSTER_NOTES.md` under the
  current date heading, append-only.

## 7. Current frontier (2026-07-02) — what to work on

`PLAN.md` Fase 5, in order:

1. **5.1 pre-registered debts**: PGD (post-clip-fix) H1/H2; Mahalanobis-on-raw-`x`
   baseline (Lee 2018); non-linear + non-mean-pooled probes.
2. **5.3 gap robustness**: is gap_z = 0.199 (ε=0.004) real? Logit-scale AUC,
   ε=0.002, ≥5 seeds, ≥3 layers. Gate G5.3 pending freeze.
3. **5.2 detector zoo**: consolidate S1–S5 from existing CSVs; implement S6
   (centroid cosine), S7 (feature-frequency/overlap), S8 (Mahalanobis) →
   `zoo_metrics.csv`.
4. **5.4 adaptive attack**: DO NOT run until Breno freezes A5.4-a/b gates and the
   scope decision (workshop paper vs thesis chapter) is recorded.

Also open (from `CLUSTER_NOTES.md` 2026-06-30): register the v2 results in
`RESEARCH_LOG.md`; pending pushes `c136251..8f3ce36`.

---

## 8. Reporting loop (end of every session)

End your turn with: (a) what ran / what changed, with paths; (b) numbers cited only
from files, with their source paths; (c) new pendencies appended to
`CLUSTER_NOTES.md`; (d) any scope/narrative question flagged for Breno. The failure
mode to avoid above all: a run whose number enters a doc without its `metrics.json`
existing on disk, or a gate silently reinterpreted to fit a narrative.
