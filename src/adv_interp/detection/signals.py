"""Detection-signal zoo estimators (Fase 5.2) — same grouped-CV protocol as the
canonical `grouped_cv_auc`, extended to the non-logistic signals the SAE-detection
literature proposes or implies.

Every estimator here returns the SAME dict schema as
`adv_interp.detection.evaluation.grouped_cv_auc` (roc_auc_mean/std, pr_auc_mean/std,
roc_auc_folds, n_splits, n), so the zoo table stays apples-to-apples:

- **grouped_cv_mahalanobis** (S8, Lee et al. 2018): class-conditional Gaussian fit on
  the TRAIN-fold clean rows; score = Mahalanobis distance to the clean mean under a
  shared (clean) covariance. The reviewer's default OOD baseline.
- **grouped_cv_centroid_cosine** (S6, dense SAEgis baseline): cosine distance to the
  TRAIN-fold clean centroid.
- **grouped_cv_mlp** (5.1c non-linear probe): 1-hidden-layer MLP instead of logistic,
  to move "we don't see fine structure (linearly)" toward "it isn't there".

The canonical logistic (`grouped_cv_auc`) is left untouched in `evaluation.py` — it is
frozen (its numbers are cited); this module adds alongside it, never edits it.

All estimators fit ONLY on the train fold; unsupervised ones (mahalanobis, cosine) fit
on train-fold clean only, so the score never sees a test label. Grouping keeps all
perturbations of one source image in one fold (no identity leakage).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _package(rocs: list, prs: list, n: int) -> dict:
    rocs, prs = np.asarray(rocs), np.asarray(prs)
    return {
        "roc_auc_mean": float(rocs.mean()) if rocs.size else float("nan"),
        "roc_auc_std": float(rocs.std()) if rocs.size else float("nan"),
        "pr_auc_mean": float(prs.mean()) if prs.size else float("nan"),
        "pr_auc_std": float(prs.std()) if prs.size else float("nan"),
        "roc_auc_folds": [float(x) for x in rocs],
        "n_splits": int(rocs.size),
        "n": int(n),
    }


def _grouped_cv(
    X,
    y,
    groups,
    fit_score: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    n_splits: int = 5,
    standardize: bool = True,
) -> dict:
    """Grouped k-fold driver shared by all zoo estimators.

    `fit_score(Xtr, ytr, Xte) -> score_te` encapsulates the estimator: it fits on the
    train fold (using ytr, or only ytr==0 for unsupervised detectors) and returns a
    higher-is-more-adversarial score for the test rows. Standardization (train-fold
    fit) is applied before `fit_score`, matching `grouped_cv_auc`.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    rocs, prs = [], []
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        if standardize:
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        score = fit_score(Xtr, y[tr], Xte)
        rocs.append(roc_auc_score(y[te], score))
        prs.append(average_precision_score(y[te], score))
    return _package(rocs, prs, len(y))


def grouped_cv_mahalanobis(X, y, groups, n_splits: int = 5, shrinkage: float = 1e-3) -> dict:
    """S8 — Mahalanobis distance to the clean class (Lee et al. 2018).

    Fit mean + covariance on TRAIN-fold clean rows (y==0) only; score test rows by
    their Mahalanobis distance to that clean mean. Higher distance = more anomalous.
    `shrinkage` regularizes the covariance (added to the diagonal after scaling) so
    the inverse is stable in high dimension.
    """
    def fit_score(Xtr, ytr, Xte):
        clean = Xtr[ytr == 0]
        mu = clean.mean(axis=0)
        cov = np.cov(clean, rowvar=False)
        cov = np.atleast_2d(cov)
        cov.flat[:: cov.shape[0] + 1] += shrinkage * np.trace(cov) / cov.shape[0]
        prec = np.linalg.pinv(cov)
        d = Xte - mu
        return np.einsum("ij,jk,ik->i", d, prec, d)  # squared Mahalanobis distance

    return _grouped_cv(X, y, groups, fit_score, n_splits=n_splits)


def grouped_cv_centroid_cosine(X, y, groups, n_splits: int = 5) -> dict:
    """S6 — cosine distance to the clean centroid (dense SAEgis-style baseline).

    Fit the clean centroid on TRAIN-fold clean rows; score = 1 − cosine(sample,
    centroid). Higher = further from the clean prototype = more anomalous.
    """
    def fit_score(Xtr, ytr, Xte):
        centroid = Xtr[ytr == 0].mean(axis=0)
        cnorm = np.linalg.norm(centroid) + 1e-12
        xnorm = np.linalg.norm(Xte, axis=1) + 1e-12
        cos = (Xte @ centroid) / (xnorm * cnorm)
        return 1.0 - cos

    return _grouped_cv(X, y, groups, fit_score, n_splits=n_splits)


def grouped_cv_mlp(
    X,
    y,
    groups,
    n_splits: int = 5,
    hidden_layer_sizes=(256,),
    max_iter: int = 500,
    random_state: int = 42,
) -> dict:
    """5.1c — non-linear probe: 1-hidden-layer MLP under the same grouped-CV as the
    logistic. If the MLP beats the logistic, the linear detector was the bottleneck
    (D3.b already saw ~0.14 hidden by linearity on latents)."""
    def fit_score(Xtr, ytr, Xte):
        clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1]

    return _grouped_cv(X, y, groups, fit_score, n_splits=n_splits)
