# 2026-07-21_jacobian — E12: head-subspace (j-space) Jacobian decomposition

**Question.** Does the detector read the part of the activation displacement Δx
that actually moves the classifier? Decompose Δx into the row-space of
J = ∂logits/∂x (≤9-dim "functional" subspace; softmax shift invariance) and its
orthogonal complement, then projection-ablate the detector: features = full rep,
⊥-projected rep, ∥-projected rep.

**Pre-stated prediction** (EXPERIMENT_PLAN_ATTACKS.md §E12, promoted to paper
scope 2026-07-21): AUC(⊥) ≈ AUC(full) and AUC(∥) ≈ chance — the detector is
blind to the direction that constitutes the attack.

**What is new / what this validates.** FIRST real-data run of
`src/adv_interp/cli/compute_jacobian.py` (previously import-checked only).
`analysis/jspace.py` (`decompose`, `projection_ablation`) is unit-tested and
frozen. Two regimes:

- **E12a (exact):** at the head-input rep (post-final-LN CLS token), J = W =
  `heads.head.weight` [10, 768] exactly. Primary result.
- **E12b (local, fragile):** per-example J at `encoder.layers.encoder_layer_10.mlp`
  via a differentiable forward (retain-grad hook, no `no_grad`, per-logit
  `autograd.grad`, ≤10 backwards/image). Run in ISOLATED invocations
  (`--e12b-max-images 0` disables it elsewhere) so a crash cannot destroy E12a.

## Protocol

- Model: ViT-B/16, May head (`outputs/checkpoints/vit_b16_cifar10.pt`, val_acc 0.952), seed 42.
- Data: reused attack IMAGES (paired clean/fgsm, same source order) from
  `experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/attacks/attacks/`
  (FGSM ε=0.004, L2/img ≈ 6.85, ASR 0.76 — measured in that run).
- AUCs: `jspace.projection_ablation` → canonical `grouped_cv_auc` (k=5, grouped by
  source image, standardized, converged logistic). No private eval loops.
- Stages: smoke_e12a (32 pairs) → e12a_full (1600 pairs, canonical n) →
  e12b_tiny (8 imgs, non-fatal) → e12b_64 (64 imgs, only if tiny passes).

## Run

```bash
sbatch experiments/2026-07-21_jacobian/sbatch/job.sh
```

Code pinned at `SOURCE_SHA=8740fea3a5deacef99fed70a7db40ffdc4eb5b65` via git worktree.

## Status

- [ ] job submitted
- [ ] smoke_e12a sane
- [ ] e12a_full metrics on disk
- [ ] e12b_tiny (differentiable forward) validated
- [ ] e12b_64 metrics on disk
- [ ] RESEARCH_LOG.md entry drafted

## Results

_To be filled from `outputs/*/jacobian_metrics.json` after the run._

| Stage | n | AUC_full | AUC_perp | AUC_par | frac energy ∥ | Source |
|---|---|---|---|---|---|---|
