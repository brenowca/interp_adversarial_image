from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import torch


def plot_activation_histograms(
    clean: torch.Tensor,
    attacked: torch.Tensor,
    feature_indices: Iterable[int],
    save_path: Optional[Path] = None,
):
    """Plot histograms for selected features."""
    num_features = len(list(feature_indices))
    fig, axes = plt.subplots(1, num_features, figsize=(4 * num_features, 3))
    if num_features == 1:
        axes = [axes]
    for ax, idx in zip(axes, feature_indices):
        ax.hist(clean[:, idx].cpu().numpy(), bins=50, alpha=0.5, label="clean")
        ax.hist(attacked[:, idx].cpu().numpy(), bins=50, alpha=0.5, label="attacked")
        ax.set_title(f"Feature {idx}")
        ax.legend()
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def visualize_feature_examples(
    feature_idx: int, images: torch.Tensor, activations: torch.Tensor, top_k: int = 8
):
    """Placeholder for visualizing top-activating images for a feature."""
    # TODO: add actual image selection and grid plotting logic.
    scores = activations[:, feature_idx]
    _, top_indices = torch.topk(scores, top_k)
    return top_indices


def visualize_heatmap(image: torch.Tensor, attribution: torch.Tensor):
    """Stub for overlaying heatmaps on images."""
    # TODO: implement proper heatmap overlay (e.g., using matplotlib or torchvision.utils).
    return image, attribution
