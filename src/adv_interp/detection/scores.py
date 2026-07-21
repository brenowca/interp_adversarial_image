"""Per-example held-out detector scores — the E5 substrate.

Same grouped k-fold CV protocol as the frozen ``grouped_cv_auc``
(``detection/evaluation.py``: ``GroupKFold`` → ``StandardScaler`` fit on the
train fold only → converged ``LogisticRegression``), but instead of reducing the
test fold to a scalar AUC and discarding the per-example probabilities
(``evaluation.py:70-72``), this CAPTURES the out-of-fold ``predict_proba[:, 1]``
for every example.

Because ``GroupKFold`` partitions the rows, each example lands in exactly one
test fold and is therefore predicted exactly once, always by a model that never
saw its source image (grouped by ``source_idx``). Row order is the caller's
dataset order, so a returned score pairs back to its clean baseline via the
shared group id.

The frozen evaluation module stays the single source of truth for any *AUC*;
this module only exposes the raw per-example scores it throws away.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def grouped_cv_scores(
    X,
    y,
    groups,
    n_splits: int = 5,
    standardize: bool = True,
    max_iter: int = 1000,
) -> dict:
    """Out-of-fold logistic-detector scores under grouped k-fold CV.

    Parameters
    ----------
    X : (N, D) features (any representation: latents, residual, activation, scalar).
    y : (N,) binary labels (0 = clean, 1 = adversarial/benign-of-one-family).
    groups : (N,) source-image id; rows sharing an id never split across folds.
    n_splits : folds (clamped to #unique groups).
    standardize : z-score features, scaler fit on the train fold only.

    Returns
    -------
    dict of numpy arrays, one entry per predicted example (out-of-fold):
        - ``row_idx``    : index into the input ``X``/``y`` (dataset order).
        - ``source_idx`` : ``groups[row_idx]`` — shared clean/perturbed group id.
        - ``score``      : held-out ``predict_proba[:, 1]``.
        - ``y_true``     : the input label.
        - ``fold``       : test-fold index (0..n_splits-1) the row was held out in.
    Rows are ordered by ``row_idx`` (input order restored after the fold shuffle).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    rows, sources, scores, ys, folds = [], [], [], [], []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        # A logistic detector needs both classes in the train fold to fit; grouped
        # folds over paired clean/adv data always satisfy this in practice.
        if len(np.unique(y[tr])) < 2:
            continue
        if standardize:
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        clf = LogisticRegression(max_iter=max_iter).fit(Xtr, y[tr])
        proba = clf.predict_proba(Xte)[:, 1]
        for local, r in enumerate(te):
            rows.append(int(r))
            sources.append(groups[r])
            scores.append(float(proba[local]))
            ys.append(int(y[r]))
            folds.append(int(fold))

    order = np.argsort(rows, kind="stable")
    rows = np.asarray(rows)[order]
    return {
        "row_idx": rows,
        "source_idx": np.asarray(sources)[order],
        "score": np.asarray(scores, dtype=np.float64)[order],
        "y_true": np.asarray(ys, dtype=int)[order],
        "fold": np.asarray(folds, dtype=int)[order],
    }
