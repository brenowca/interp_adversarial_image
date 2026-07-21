from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class _Normalized01View(nn.Module):
    """Wrap a normalized-input model so it consumes [0,1] pixel-space inputs.

    torchattacks.CW operates in [0,1] and clamps there; the underlying model
    expects ImageNet-normalized inputs, so we renormalize inside the forward.
    """

    def __init__(self, model: nn.Module, mean_t: torch.Tensor, std_t: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("mean_t", mean_t)
        self.register_buffer("std_t", std_t)

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        return self.model((x01 - self.mean_t) / self.std_t)


def cw_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
    steps: int = 50,
    c: float = 1.0,
    kappa: float = 0.0,
    lr: float = 0.01,
) -> torch.Tensor:
    """Carlini-Wagner L2 (minimal-norm) attack on ImageNet-normalized inputs.

    Mirrors the `fgsm_attack` / `pgd_attack` contract: `images` are in
    NORMALIZED space and `model` consumes normalized inputs; the returned
    adversarial images are NORMALIZED, same shape/device. Internally the attack
    unnormalizes to [0,1] pixel space, wraps the model so a [0,1]→logits view
    exists (renormalizing inside the wrapper), runs torchattacks.CW, and
    renormalizes the result back to normalized space.

    CW-L2 is the successful low-input-norm adversarial anchor replacing stego in
    the design matrix (EXPERIMENT_PLAN_ATTACKS.md E7).
    """
    import torchattacks

    device = images.device
    mean_t = torch.as_tensor(mean, device=device, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=device, dtype=images.dtype).view(1, -1, 1, 1)

    # Unnormalize to [0,1] pixel space (CW works there and clamps to [0,1]).
    x01 = (images.detach() * std_t + mean_t).clamp(0.0, 1.0)

    wrapped = _Normalized01View(model, mean_t, std_t).to(device).eval()

    atk = torchattacks.CW(wrapped, c=c, kappa=kappa, steps=steps, lr=lr)
    adv01 = atk(x01, labels.to(device))

    # Renormalize back to the normalized space the caller/model expects.
    adv = (adv01 - mean_t) / std_t
    return adv.detach()
