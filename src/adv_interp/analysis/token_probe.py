"""Unit D — token-resolved probe (EXPERIMENT_PLAN_ATTACKS.md E9).

Mean-pooling can erase a LOCALIZED perturbation (e.g. stego's watermark on a few
tokens) by construction: a shift confined to one of T tokens is diluted 1/T in the
mean. Probing without mean-pool — CLS token or max-over-tokens — tests whether
stego's chance-level detection AUC is a real signal-absence or a pooling artifact.

This module only builds per-image feature vectors from token-resolved activations
and (optionally) hands them to the FROZEN evaluation contract for scoring. It never
implements its own eval loop.
"""
from __future__ import annotations

import numpy as np
import torch

from adv_interp.detection.evaluation import grouped_cv_auc

_MODES = ("meanpool", "cls", "maxpool")


def token_features(acts: torch.Tensor, mode: str) -> torch.Tensor:
    """Collapse token-resolved activations (N, T, D) to per-image vectors (N, D).

    Parameters
    ----------
    acts : torch.Tensor of shape (N, T, D) — N images, T tokens, D features.
    mode : one of {"meanpool", "cls", "maxpool"}.
        - "meanpool" → mean over tokens (dilutes localized shifts by 1/T).
        - "cls"      → CLS token, which is token 0.
        - "maxpool"  → max over tokens (sees a localized shift undiluted).

    Returns
    -------
    torch.Tensor of shape (N, D).
    """
    if acts.ndim != 3:
        raise ValueError(f"acts must be (N, T, D); got shape {tuple(acts.shape)}")
    if mode == "meanpool":
        return acts.mean(dim=1)
    if mode == "cls":
        return acts[:, 0]
    if mode == "maxpool":
        return acts.max(dim=1).values
    raise ValueError(f"unknown mode {mode!r}; expected one of {_MODES}")


def token_resolved_auc(
    clean_acts: torch.Tensor,
    pert_acts: torch.Tensor,
    mode: str,
    groups=None,
    n_splits: int = 5,
) -> dict:
    """Detection AUC (clean vs perturbed) on token-collapsed features via `mode`.

    Builds features with `token_features` for both sets, stacks them with labels
    (0=clean, 1=perturbed), and defers scoring to the FROZEN `grouped_cv_auc`.
    `groups` keys rows to source images so clean_i / pert_i share a CV fold; if
    None, each source image i is assumed shared between the aligned clean/pert rows.
    """
    fc = np.asarray(token_features(clean_acts, mode).detach().cpu())
    fp = np.asarray(token_features(pert_acts, mode).detach().cpu())
    n_c, n_p = fc.shape[0], fp.shape[0]

    X = np.concatenate([fc, fp], axis=0)
    y = np.concatenate([np.zeros(n_c, dtype=int), np.ones(n_p, dtype=int)])

    if groups is None:
        groups = np.concatenate([np.arange(n_c), np.arange(n_p)])
    else:
        groups = np.asarray(groups)

    return grouped_cv_auc(X, y, groups, n_splits=n_splits)
