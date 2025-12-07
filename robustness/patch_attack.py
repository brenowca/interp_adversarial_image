"""
Lightweight AdvPatch-style universal patch generator and applier.
Targeted mode tries to force a target class; untargeted maximizes loss on the true label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class PatchConfig:
    patch_frac: float = 0.1  # patch side as fraction of shorter image side
    steps: int = 200
    lr: float = 5e-2
    random_loc: bool = True
    targeted: bool = False
    target_class: Optional[int] = None
    device: str = "cuda"


def apply_patch(
    images: torch.Tensor, patch: torch.Tensor, xy: Optional[Tuple[int, int]] = None
) -> torch.Tensor:
    """Place patch at (x, y) for all images; if xy None, uses top-left."""
    b, c, h, w = images.shape
    ph, pw = patch.shape[-2:]
    x, y = xy if xy is not None else (0, 0)
    x = min(max(x, 0), w - pw)
    y = min(max(y, 0), h - ph)
    patched = images.clone()
    patched[:, :, y : y + ph, x : x + pw] = patch
    return patched


def optimize_universal_patch(
    model,
    dataloader,
    cfg: PatchConfig,
) -> torch.Tensor:
    """Optimize a universal patch over a dataloader of (image, label) pairs."""
    sample_images, _ = next(iter(dataloader))
    _, c, h, w = sample_images.shape
    side = int(cfg.patch_frac * min(h, w))
    side = max(4, side)
    patch = torch.zeros((1, c, side, side), device=cfg.device, requires_grad=True)
    opt = torch.optim.Adam([patch], lr=cfg.lr)

    for step in range(cfg.steps):
        for images, labels in dataloader:
            images = images.to(cfg.device)
            labels = labels.to(cfg.device)

            if cfg.random_loc:
                x = torch.randint(0, w - side + 1, (1,)).item()
                y = torch.randint(0, h - side + 1, (1,)).item()
                xy = (x, y)
            else:
                xy = (0, 0)

            patched = apply_patch(images, torch.clamp(patch, 0, 1), xy)
            logits = model.predict(patched)
            logp = torch.log_softmax(logits, dim=1)

            if cfg.targeted:
                target = cfg.target_class
                if target is None:
                    raise ValueError(
                        "target_class must be set for targeted patch attack"
                    )
                loss = -logp[:, target].mean()
            else:
                loss = logp.gather(1, labels.view(-1, 1)).mean()

            opt.zero_grad()
            (-loss).backward()
            opt.step()

        if step % max(1, cfg.steps // 5) == 0:
            print(f"[patch] step {step}/{cfg.steps}, loss={loss.item():.4f}")

    return torch.clamp(patch.detach(), 0, 1)


def evaluate_patch(
    model, dataloader, patch: torch.Tensor, random_loc: bool = True
) -> float:
    """Return attack success rate (classification flipped)."""
    side = patch.shape[-1]
    total, success = 0, 0
    for images, labels in dataloader:
        b, _, h, w = images.shape
        if random_loc:
            x = torch.randint(0, w - side + 1, (1,)).item()
            y = torch.randint(0, h - side + 1, (1,)).item()
            xy = (x, y)
        else:
            xy = (0, 0)
        patched = apply_patch(images.to(patch.device), patch, xy)
        preds = model.predict(patched).argmax(dim=1)
        success += int((preds != labels.to(preds.device)).sum())
        total += b
    return success / max(total, 1)
