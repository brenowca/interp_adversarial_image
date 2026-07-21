# Implementation Plan — library code for EXPERIMENT_PLAN_ATTACKS.md

Companion to `EXPERIMENT_PLAN_ATTACKS.md`. Covers the **reusable library/CLI code** the
experiments consume. Tests-first, distributed across parallel agents on disjoint files.

## Why

The 2026-07-21 attack plan re-centers the argument on **activation-space displacement
‖Δx‖** (perturbed − clean mean-pooled activation), not input-L2. Completed runs cover the
input-L2 half; the ‖Δx‖ axis, the E5 title figure, the E7 CW anchor, and the E12 Jacobian
mechanism test are greenfield. This plan builds that infrastructure.

## Decisions (Breno, 2026-07-21)

- **Distribution: per code-unit (A–F), collision-safe** (not 1 agent per experiment).
- **Layers: literal `mlp_{0,3,6,9,10,11}`** on every ‖Δx‖ / decomposition layer axis.
- **E7 attack: use `torchattacks`** (on PyPI — feasible, unlike the dropped `autoattack`;
  neither torchattacks nor foolbox is in the venv yet → Agent B adds the dep + installs).
- **Tests-first:** unit tests written + committed *before* launching agents; each agent
  implements to make its tests pass.

## Frozen (guardrail — nobody edits)

`detection/evaluation.py` (`grouped_cv_auc`, `h2_gate`), `detection/signals.py` (zoo
estimators). New estimators/analysis go in **new** files.

## Keystone interface (two per-example tables)

```
# analysis/displacement.py
displacement.parquet:  {source_idx, family, eps, layer, dx_norm, x_clean_norm}
    dx_norm = || mean_tok(act_perturbed) − mean_tok(act_clean) ||_2   (paired by source_idx)

# detection/scores.py
scores.parquet:        {source_idx, family, eps, layer, rep, score, y_true, fold}
```

No per-example score/flip-label artifact exists today (confirmed). Per-example held-out
scores are reconstructable by re-running the deterministic `GroupKFold` loop
(`evaluation.py:60-70`) and capturing test-fold `predict_proba` + `te` indices (row order
= dataset order = `source_idx`). Per-example flip labels come from
`attacks/{clean,<attack>}/batch_*.pt` (`{images,labels}`, same row order) via per-row
`argmax` comparison (un-reduced `compute_asr._accuracy_on_batches`).

## Work-units → file ownership (disjoint)

| Unit | Experiments | New files (owned) | Shared edit |
|---|---|---|---|
| **A · Displacement + scores** (keystone) | E1 → E5/E6/E7 | `analysis/displacement.py`, `cli/compute_displacement.py`, `detection/scores.py`, `cli/emit_scores.py` | none |
| **B · Minimal-norm attack** | E7 | `attacks/carlini_wagner.py`, `config/attack/cw*.yaml`, requirements entry | `cli/generate_attacks.py` `_build_attackers` (`:21-62`) — B owns it; add `cw` branch; CW in [0,1] → `_unnormalize`/`_renormalize` like benign |
| **C · Statistical package** | E3, E4 | `detection/uncertainty.py` (paired-bootstrap gap CI, label-perm null), `analysis/success_conditioning.py` (flip labels + subset AUC, n-per-band) | none |
| **D · Token-resolved probe** | E9 (+E8 reuse) | `analysis/token_probe.py` (CLS / max-over-tokens / per-token → reuse `grouped_cv_auc`) | none |
| **E · Jacobian j-space** | E12 | `analysis/jspace.py` (∥/⊥ split + projection-ablation via `grouped_cv_auc`), `cli/compute_jacobian.py` | none. **E12a**: `J = W = wrapper.model.heads.head.weight` `[10,768]`, exact at the head-input rep (post-final-LN CLS token, dim 768) — needs to collect that rep (not currently saved). **E12b**: hooks are `.detach()`ed under `no_grad` → write a NEW differentiable forward (retain-grad hook, no `no_grad`) + per-logit backward / `jacrev` for `∂logits/∂mlp_k`; `vision_models.forward_features` is a stub to fill |
| **F · Collapse test + figure** (kept in-house) | E5 | `analysis/collapse_test.py` (score ~ f(‖Δx‖) spline; nested-model test), plotting | none |

No new code for **E2** (decomp driver exists; run 6 layers), **E6** (PGD done; add ‖Δx‖
via A), **E8** (Mahalanobis in `signals.py`) → experiment scaffolds later.

## Execution

**Phase 0 (in-house, committed before agents):** write failing unit tests on synthetic
input for A–F under `tests/` (`test_displacement.py`, `test_scores.py`,
`test_carlini_wagner.py`, `test_uncertainty.py`, `test_success_conditioning.py`,
`test_token_probe.py`, `test_jspace.py`, `test_collapse_test.py`). Each pins the
interface + invariants (schema columns/dtypes; AUC≈1 on shifted Gaussians; jspace
`Δx∥+Δx⊥==Δx` and `‖Δx∥‖≤‖Δx‖`; CW flips a toy classifier; bootstrap CI covers a known
gap). Commit.

**Phase 1 (parallel agents):** launch A, B, C, D, E — each in its own worktree
(`isolation:"worktree"`), handed its owned files + failing tests + the keystone schemas,
told to make its tests pass and touch nothing else. Each **reports back** files added +
`pytest` result + interface notes. Library code only; no experiment runs.

**Phase 2 (in-house):** merge the worktree branches (disjoint → clean), run the full
suite, implement **F (E5)** against real A outputs.

## Verification

- Per unit: its `pytest` passes on synthetic input before merge.
- Frozen guard: `git diff` shows zero changes to `evaluation.py` / `signals.py`.
- End-to-end smoke (post-merge, CPU, minutes): `compute_displacement` + `emit_scores` on
  the frozen `2026-06-30_decomp-eps0004/outputs/acts_mlp10` → two parquets → `collapse_test`
  → overlap figure.
- E7: `torchattacks` imports; CW flips ≥95% of a small batch; realized L2 + ‖Δx‖ measured.

## Carried pendencies

- Push of ~32 local commits (`origin/main` at `01f7b04`) — Breno's action.
- `torchattacks` dependency add + install (one step).
