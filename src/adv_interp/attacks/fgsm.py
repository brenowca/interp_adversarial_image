from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


# Default ImageNet normalization used by adv_interp.data.datamodules; kept here so the
# attack can unnormalize → clamp in [0,1] → renormalize without pulling config state.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def fgsm_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
) -> torch.Tensor:
    """Fast Gradient Sign Method on ImageNet-normalized inputs.

    The input tensor `images` is assumed to come from a dataloader that applied
    `transforms.Normalize(mean, std)`, so pixel values are **not** in [0,1].
    Previous implementation clipped the perturbed tensor to [0,1] directly,
    which crushed normalized values (range ~[-2.2, 2.6]) into a non-image
    subspace and made the "FGSM" output dominated by clip distortion instead
    of the intended ε-sized perturbation (see PLAN.md Fase 2 rerun).

    Correct behavior: ε is interpreted in the natural [0,1] pixel space
    (standard FGSM convention), the perturbation is applied with the
    sign-of-gradient direction (valid in either space), the result is clipped
    to [0,1] in pixel space, and re-normalized before returning.
    """
    device = images.device
    mean_t = torch.as_tensor(mean, device=device, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=device, dtype=images.dtype).view(1, -1, 1, 1)

    images = images.clone().detach().requires_grad_(True)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    # sign(∇_norm) == sign(∇_01) because chain rule only scales by std (positive).
    grad_sign = images.grad.sign()
    x01 = images.detach() * std_t + mean_t
    x01_adv = torch.clamp(x01 + epsilon * grad_sign, 0.0, 1.0)
    adv_images = (x01_adv - mean_t) / std_t
    return adv_images.detach()
