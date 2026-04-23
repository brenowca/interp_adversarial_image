from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def pgd_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    steps: int,
    step_size: float,
    random_start: bool = True,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
) -> torch.Tensor:
    """Projected Gradient Descent on ImageNet-normalized inputs.

    Same correction as `fgsm_attack`: the input tensor comes from a normalized
    dataloader, so the ε-ball projection and [0,1] clamp must operate in
    pixel-space, not normalized-space. ε and step_size are interpreted in
    [0,1] pixel space (standard convention).
    """
    device = images.device
    mean_t = torch.as_tensor(mean, device=device, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=device, dtype=images.dtype).view(1, -1, 1, 1)

    def to01(x):
        return x * std_t + mean_t

    def fromclip01(x01):
        return (torch.clamp(x01, 0.0, 1.0) - mean_t) / std_t

    x01_clean = to01(images.detach())

    if random_start:
        noise = torch.empty_like(x01_clean).uniform_(-epsilon, epsilon)
        adv = fromclip01(x01_clean + noise)
    else:
        adv = images.clone().detach()

    adv = adv.clone().detach().requires_grad_(True)

    for _ in range(steps):
        logits = model(adv)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        with torch.no_grad():
            grad_sign = adv.grad.sign()
            # step in [0,1] space
            x01_adv = to01(adv) + step_size * grad_sign
            # project to ε-ball around clean (L∞)
            delta01 = torch.clamp(x01_adv - x01_clean, min=-epsilon, max=epsilon)
            x01_adv = torch.clamp(x01_clean + delta01, 0.0, 1.0)
            adv = (x01_adv - mean_t) / std_t
        adv = adv.detach().requires_grad_(True)

    return adv.detach()
