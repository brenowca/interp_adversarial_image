from __future__ import annotations

import torch
import torch.nn.functional as F


def fgsm_attack(
    model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """Fast Gradient Sign Method attack."""
    images = images.clone().detach().requires_grad_(True)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    adv_images = images + epsilon * images.grad.sign()
    adv_images = torch.clamp(adv_images, 0.0, 1.0)
    return adv_images.detach()
