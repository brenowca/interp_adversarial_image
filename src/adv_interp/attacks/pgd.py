from __future__ import annotations

import torch
import torch.nn.functional as F


def pgd_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    steps: int,
    step_size: float,
    random_start: bool = True,
) -> torch.Tensor:
    """Projected Gradient Descent attack (untargeted by default)."""
    images = images.clone().detach()
    if random_start:
        images = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
        images = torch.clamp(images, 0.0, 1.0)

    adv = images.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(adv)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        with torch.no_grad():
            adv += step_size * adv.grad.sign()
            delta = torch.clamp(adv - images, min=-epsilon, max=epsilon)
            adv = torch.clamp(images + delta, 0.0, 1.0)
        adv.requires_grad_(True)
    return adv.detach()
