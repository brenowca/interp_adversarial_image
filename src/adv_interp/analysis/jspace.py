"""Unit E — Jacobian j-space decomposition (EXPERIMENT_PLAN_ATTACKS.md E12).

Split the perturbation Δx into the row-space of the Jacobian J = ∂logits/∂x (the
≤C−1-dim "functional" subspace that actually moves the classifier) and its
orthogonal complement:

    P       = pinv(J) @ J        # D×D orthogonal projector onto row-space(J)
    dx_par  = dx @ P             # component that lives in the functional subspace
    dx_perp = dx - dx_par        # component the classifier is blind to

Thesis: the attack lives in Δx∥ but the detector reads Δx⊥. Projection-ablation
(detector AUC on full / ⊥ / ∥) is the test.

The AUC comes from the canonical `grouped_cv_auc` (imported, never re-implemented).
"""
from __future__ import annotations

import numpy as np

from adv_interp.detection.evaluation import grouped_cv_auc


def decompose(dx, J):
    """Split each row of ``dx`` into its row-space(J) and orthogonal components.

    Parameters
    ----------
    dx : (N, D) perturbations (clean → perturbed displacement).
    J  : (C, D) Jacobian ∂logits/∂x (C classes × D dims).

    Returns
    -------
    (dx_par, dx_perp) : numpy arrays, each (N, D), with
        dx_par + dx_perp == dx           (exact split),
        J @ dx_perp.T ≈ 0                (⊥ ⟂ row-space(J)),
        ‖dx_par‖ ≤ ‖dx‖                  (P is an orthogonal projector).
    """
    dx = np.asarray(dx, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)

    # Orthogonal projector onto row-space(J): P = J⁺ J (symmetric, idempotent).
    P = np.linalg.pinv(J) @ J
    dx_par = dx @ P
    dx_perp = dx - dx_par
    return dx_par, dx_perp


def projection_ablation(dx, y, groups, J, n_splits: int = 5) -> dict:
    """Grouped-CV detector AUC on the full Δx, its ⊥ part, and its ∥ part.

    A detector that reads the attack should keep its AUC in ``dx_par``; a detector
    blind to the functional direction keeps it in ``dx_perp``.

    Returns dict with ``auc_full`` / ``auc_perp`` / ``auc_par`` (roc_auc_mean each).
    """
    dx_par, dx_perp = decompose(dx, J)
    return {
        "auc_full": grouped_cv_auc(dx, y, groups, n_splits=n_splits)["roc_auc_mean"],
        "auc_perp": grouped_cv_auc(dx_perp, y, groups, n_splits=n_splits)["roc_auc_mean"],
        "auc_par": grouped_cv_auc(dx_par, y, groups, n_splits=n_splits)["roc_auc_mean"],
    }
