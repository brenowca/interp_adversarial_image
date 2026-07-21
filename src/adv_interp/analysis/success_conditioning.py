"""Unit C — success-conditioned detection AUC (EXPERIMENT_PLAN_ATTACKS.md E3).

Detection AUC computed separately on the {successful, unsuccessful} adversarial
subsets at a fixed ε, each scored against the shared clean set. If success and
failure are equally detectable, the detector is reading magnitude, not the
attack's functional effect. The comparison only has power where both subsets
coexist with adequate n, hence the ``powered`` flag.
"""
from __future__ import annotations

import numpy as np
import torch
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


@torch.no_grad()
def per_example_flips(model, clean_images, attack_images, labels, device=None) -> np.ndarray:
    """Per-image `flipped` label for E3: True where the model is CORRECT on the clean
    image and WRONG on the attacked image (the attack flipped this example).

    ``clean_images``/``attack_images`` are paired tensors ``(N, ...)`` in the model's input
    space (same source order); ``labels`` are the true labels. Returns a bool array ``(N,)``
    to feed ``success_conditioned_auc(..., flipped=...)``. This is the un-reduced form of
    ``compute_asr._accuracy_on_batches`` (per-row argmax instead of a summed accuracy).
    """
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    clean_pred = model(torch.as_tensor(clean_images).to(device)).argmax(1).cpu()
    adv_pred = model(torch.as_tensor(attack_images).to(device)).argmax(1).cpu()
    labels = torch.as_tensor(labels).cpu()
    if was_training:
        model.train()
    clean_correct = clean_pred == labels
    adv_wrong = adv_pred != labels
    return (clean_correct & adv_wrong).numpy().astype(bool)
