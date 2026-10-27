"""Canonical detection-evaluation protocol — single source of truth.

Used by both the pipeline CLIs (evaluate_detector / cross_validation) and the
analysis experiments (e.g. sae-residual-decomp). Centralizing it here means the
detector AUC is computed ONE way everywhere:

- **Grouped** k-fold CV: all perturbations of the same source image (clean_i,
  fgsm_i, stego_i, benign_i) stay in the same fold → no train/test leakage via
  image identity.
- **Standardized** features (z-score, fit on the train fold only).
- **Converged** logistic regression (LBFGS), not an under-trained SGD detector.
- Per-family by construction: the caller passes one adversarial family at a
  time, never pools fgsm+stego.

Replaces the previous in-sample, unstandardized, pooled path in
train_detector.py / evaluate_detector.py (recoverable via git history).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def grouped_cv_auc(
    X,
    y,
    groups,
    n_splits: int = 5,
    standardize: bool = True,
    max_iter: int = 1000,
    return_models: bool = False,
) -> dict:
    """ROC/PR-AUC of a logistic detector under grouped k-fold CV.

    Parameters
    ----------
    X : (N, D) features (any representation: latents, residual, raw activation, scalar).
    y : (N,) binary labels (0 = clean, 1 = adversarial/benign-of-one-family).
    groups : (N,) source-image id; rows sharing an id never split across folds.
    n_splits : folds (clamped to #unique groups).
    standardize : z-score features, scaler fit on the train fold only.

    Returns dict with roc_auc_mean/std, pr_auc_mean/std, per-fold ROC list, n.
    ``return_models=True`` adds ``models``: per scored fold, the held-out row indices
    and the fitted probe (scaler mean/scale, logistic coef/intercept), so the exact
    deployed detector can be re-used (JOURNAL_V3 P8). AUCs are unchanged.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    rocs, prs, models = [], [], []
    for tr, te in gkf.split(X, y, groups):
        # Guard: a fold needs both classes in train and test to score.
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        if standardize:
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        clf = LogisticRegression(max_iter=max_iter).fit(Xtr, y[tr])
        score = clf.predict_proba(Xte)[:, 1]
        rocs.append(roc_auc_score(y[te], score))
        prs.append(average_precision_score(y[te], score))
        if return_models:
            models.append({
                "test_idx": te,
                "mean": scaler.mean_ if standardize else np.zeros(X.shape[1]),
                "scale": scaler.scale_ if standardize else np.ones(X.shape[1]),
                "coef": clf.coef_.ravel().copy(),
                "intercept": float(clf.intercept_[0]),
            })

    rocs, prs = np.asarray(rocs), np.asarray(prs)
    out = {
        "roc_auc_mean": float(rocs.mean()) if rocs.size else float("nan"),
        "roc_auc_std": float(rocs.std()) if rocs.size else float("nan"),
        "pr_auc_mean": float(prs.mean()) if prs.size else float("nan"),
        "pr_auc_std": float(prs.std()) if prs.size else float("nan"),
        "roc_auc_folds": [float(x) for x in rocs],
        "n_splits": int(rocs.size),
        "n": int(len(y)),
    }
    if return_models:
        out["models"] = models
    return out


def h2_gate(
    fgsm_auc: float,
    benign_aucs: Sequence[float],
    gap_threshold: float = 0.3,
    max_benign_threshold: float = 0.7,
) -> dict:
    """Pre-registered H2 gate. fgsm_auc and benign_aucs must be measured the SAME
    way (isolated clean-vs-one-family) — this is what the old cross_validation.sh
    got wrong (auc_on_fgsm was pooled clean-vs-{fgsm,stego})."""
    benign_aucs = list(benign_aucs)
    max_b, min_b = max(benign_aucs), min(benign_aucs)
    gap = fgsm_auc - max_b
    return {
        "auc_on_fgsm": fgsm_auc,
        "max_auc_on_benign": max_b,
        "min_auc_on_benign": min_b,
        "gap": gap,
        "gap_threshold": gap_threshold,
        "gap_pass": gap > gap_threshold,
        "max_benign_threshold": max_benign_threshold,
        "max_benign_pass": max_b < max_benign_threshold,
        "H2_pass": (gap > gap_threshold) and (max_b < max_benign_threshold),
    }
