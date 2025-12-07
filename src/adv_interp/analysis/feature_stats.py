from __future__ import annotations

from typing import Dict, Tuple

import torch


def activation_statistics(
    clean: torch.Tensor, attacked: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Compute mean and variance for clean vs attacked activations."""
    return {
        "clean_mean": clean.mean(dim=0),
        "clean_var": clean.var(dim=0),
        "attacked_mean": attacked.mean(dim=0),
        "attacked_var": attacked.var(dim=0),
    }


def effect_sizes(
    clean: torch.Tensor, attacked: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Compute simple standardized effect sizes per feature."""
    mean_diff = attacked.mean(dim=0) - clean.mean(dim=0)
    pooled_std = (0.5 * (clean.var(dim=0) + attacked.var(dim=0)) + eps).sqrt()
    return mean_diff / pooled_std


def top_k_features(
    effect: torch.Tensor, k: int = 20
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return top-k feature indices and scores by absolute effect size."""
    values, indices = torch.topk(effect.abs(), k)
    return indices, values
