"""Unit C — success-conditioned detection AUC (EXPERIMENT_PLAN_ATTACKS.md E3).

Detection AUC computed separately on the {successful, unsuccessful} adversarial
subsets at a fixed ε, each scored against the shared clean set. If success and
failure are equally detectable, the detector is reading magnitude, not the
attack's functional effect. The comparison only has power where both subsets
coexist with adequate n, hence the ``powered`` flag.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _auc_clean_vs(score, clean_mask, subset_mask):
    """AUC of clean (label 0) vs subset (label 1). NaN if either side empty."""
    if not clean_mask.any() or not subset_mask.any():
        return float("nan")
    sel = clean_mask | subset_mask
    y = subset_mask[sel].astype(int)  # clean→0, subset→1
    return float(roc_auc_score(y, np.asarray(score)[sel]))


def success_conditioned_auc(score, y, flipped, min_n=30) -> dict:
    """Detection AUC on successful vs unsuccessful adversarial subsets.

    Parameters
    ----------
    score : (N,) detector score (higher = more adversarial-like).
    y : (N,) 0 = clean, 1 = perturbed.
    flipped : (N,) bool; True where the perturbation flipped the model's argmax.
        Only meaningful on perturbed rows (False on clean rows).
    min_n : minimum per-subset perturbed count for the comparison to be powered.

    Returns ``{"auc_success", "n_success", "auc_fail", "n_fail", "powered"}``.
    The success subset is clean ∪ {perturbed & flipped}; the fail subset is
    clean ∪ {perturbed & ~flipped}. Each AUC is clean(0) vs subset(1).
    """
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y).astype(int)
    flipped = np.asarray(flipped).astype(bool)

    clean_mask = y == 0
    pert_mask = y == 1

    success_mask = pert_mask & flipped
    fail_mask = pert_mask & ~flipped

    n_success = int(success_mask.sum())
    n_fail = int(fail_mask.sum())

    auc_success = _auc_clean_vs(score, clean_mask, success_mask)
    auc_fail = _auc_clean_vs(score, clean_mask, fail_mask)

    powered = bool(n_success >= min_n and n_fail >= min_n)

    return {
        "auc_success": auc_success,
        "n_success": n_success,
        "auc_fail": auc_fail,
        "n_fail": n_fail,
        "powered": powered,
    }
