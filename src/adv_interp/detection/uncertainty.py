"""Unit C — honest variance for a negative-result paper.

For a detection AUC to carry an interval it has to respect the same source-image
grouping the point estimate does (near-duplicate leakage otherwise fakes tight CIs).
Three tools here:

- ``bootstrap_auc_ci`` — percentile CI for a single AUC, resampling UNIQUE source
  groups with replacement (all rows of a sampled group travel together).
- ``paired_gap_ci`` — CI for the gap AUC_A - AUC_B, applying the SAME group
  resample to both tasks so the paired structure (fgsm vs matched-benign on the
  same source images) is preserved.
- ``label_permutation_null`` — locates the observed grouped-CV AUC against a true
  chance distribution built by permuting labels.

The point AUC uses ``sklearn.metrics.roc_auc_score``; the null reuses the frozen
``grouped_cv_auc`` from ``adv_interp.detection.evaluation`` (never re-implemented).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from adv_interp.detection.evaluation import grouped_cv_auc


def _group_index(groups):
    """Map each unique group id to the array of row indices belonging to it."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    return uniq, {g: np.flatnonzero(groups == g) for g in uniq}


def _resampled_rows(uniq, index_of, rng):
    """Sample len(uniq) group ids with replacement; concat all their rows."""
    picked = rng.choice(uniq, size=len(uniq), replace=True)
    return np.concatenate([index_of[g] for g in picked])


def _safe_auc(y, score):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, score)


def bootstrap_auc_ci(y, score, groups, n_boot=1000, ci=0.95, seed=0) -> dict:
    """Percentile bootstrap CI for a single AUC, resampling by source group.

    Returns ``{"auc", "lo", "hi"}``. Point AUC via ``roc_auc_score``; each
    resample draws unique group ids with replacement (all rows per group).
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    rng = np.random.RandomState(seed)

    auc = float(_safe_auc(y, score))

    uniq, index_of = _group_index(groups)
    boot = []
    for _ in range(n_boot):
        rows = _resampled_rows(uniq, index_of, rng)
        a = _safe_auc(y[rows], score[rows])
        if not np.isnan(a):
            boot.append(a)

    boot = np.asarray(boot, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot, alpha)) if boot.size else float("nan")
    hi = float(np.quantile(boot, 1.0 - alpha)) if boot.size else float("nan")
    return {"auc": auc, "lo": lo, "hi": hi}


def paired_gap_ci(y1, s1, y2, s2, groups, n_boot=1000, ci=0.95, seed=0) -> dict:
    """Percentile CI for gap = AUC(y1,s1) - AUC(y2,s2), paired over shared groups.

    Both tasks share the same ``groups`` (same source images). Each resample draws
    one set of group ids and applies it to BOTH tasks, preserving pairing.
    Returns ``{"gap", "lo", "hi"}``.
    """
    y1 = np.asarray(y1).astype(int)
    y2 = np.asarray(y2).astype(int)
    s1 = np.asarray(s1, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    rng = np.random.RandomState(seed)

    gap = float(_safe_auc(y1, s1) - _safe_auc(y2, s2))

    uniq, index_of = _group_index(groups)
    boot = []
    for _ in range(n_boot):
        rows = _resampled_rows(uniq, index_of, rng)
        a1 = _safe_auc(y1[rows], s1[rows])
        a2 = _safe_auc(y2[rows], s2[rows])
        if not (np.isnan(a1) or np.isnan(a2)):
            boot.append(a1 - a2)

    boot = np.asarray(boot, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot, alpha)) if boot.size else float("nan")
    hi = float(np.quantile(boot, 1.0 - alpha)) if boot.size else float("nan")
    return {"gap": gap, "lo": lo, "hi": hi}


def label_permutation_null(X, y, groups, n_perm=200, n_splits=5, seed=0) -> dict:
    """Grouped-CV AUC against a label-permutation chance distribution.

    ``auc_observed`` is the frozen ``grouped_cv_auc`` roc_auc_mean. For each of
    ``n_perm`` permutations, labels are shuffled (seeded) and the grouped-CV AUC
    recomputed. p_value = (1 + #{null >= observed}) / (n_perm + 1).
    Returns ``{"auc_observed", "null_mean", "null_std", "p_value"}``.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.RandomState(seed)

    auc_observed = float(grouped_cv_auc(X, y, groups, n_splits=n_splits)["roc_auc_mean"])

    null = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        a = grouped_cv_auc(X, yp, groups, n_splits=n_splits)["roc_auc_mean"]
        if not np.isnan(a):
            null.append(a)
    null = np.asarray(null, dtype=np.float64)

    n_ge = int(np.sum(null >= auc_observed))
    p_value = (1.0 + n_ge) / (n_perm + 1.0)
    return {
        "auc_observed": auc_observed,
        "null_mean": float(null.mean()) if null.size else float("nan"),
        "null_std": float(null.std()) if null.size else float("nan"),
        "p_value": float(p_value),
    }
