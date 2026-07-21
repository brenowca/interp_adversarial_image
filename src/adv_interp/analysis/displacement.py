"""Activation-space displacement — the ‖Δx‖ axis of the attack plan.

For a source image i with clean activation `clean_i` and perturbed activation
`pert_i` (both `(T, D)` token × feature), the displacement is

    ‖Δx‖_i = || mean_tok(pert_i) − mean_tok(clean_i) ||_2

computed AFTER mean-pooling over tokens, exactly like the detector's feature
representation (see 2026-06-30 residual_decomposition.build_representations:
`x = mean_tok(activation)`). Paired per source image — never averaged across
images.

This is THE axis EXPERIMENT_PLAN_ATTACKS.md §0 re-centers the argument on:
displacement in activation space, not input-L2.
"""
from __future__ import annotations

import numpy as np
import torch


def mean_pool_displacement(clean, pert) -> dict:
    """Per-image mean-pooled activation displacement.

    Parameters
    ----------
    clean, pert : torch.Tensor of shape (N, T, D)
        Clean and perturbed activations, paired row-for-row by source image
        (same dataset order). N images, T tokens, D features.

    Returns
    -------
    dict with numpy arrays, each of shape (N,):
        - ``dx_norm``     : ‖ mean_T(pert) − mean_T(clean) ‖_2  per image.
        - ``x_clean_norm``: ‖ mean_T(clean) ‖_2                 per image.
    """
    clean = torch.as_tensor(clean).float()
    pert = torch.as_tensor(pert).float()
    if clean.ndim != 3 or pert.ndim != 3:
        raise ValueError(
            f"expected (N, T, D) tensors, got clean={tuple(clean.shape)} "
            f"pert={tuple(pert.shape)}"
        )
    if clean.shape != pert.shape:
        raise ValueError(
            f"clean and pert must be paired same-shape, got {tuple(clean.shape)} "
            f"vs {tuple(pert.shape)}"
        )

    x_clean = clean.mean(dim=1)          # (N, D)
    x_pert = pert.mean(dim=1)            # (N, D)
    dx = x_pert - x_clean               # (N, D)
    return {
        "dx_norm": dx.norm(dim=1).cpu().numpy(),
        "x_clean_norm": x_clean.norm(dim=1).cpu().numpy(),
    }
