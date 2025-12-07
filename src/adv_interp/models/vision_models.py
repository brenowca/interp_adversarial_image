from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn
from torchvision import models

try:
    import open_clip
except Exception:  # pragma: no cover - optional dependency
    open_clip = None


class VisionModelWrapper(nn.Module):
    """Thin wrapper to unify logits/features access."""

    def __init__(self, model: nn.Module, feature_layers: Iterable[str] | None = None):
        super().__init__()
        self.model = model
        self.feature_layers = list(feature_layers or [])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Default forward delegates to logits for nn.Module compatibility."""
        return self.forward_logits(images)

    def forward_logits(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass returning classification logits."""
        return self.model(images)

    def forward_features(self, images: torch.Tensor, layer_name: str | None = None) -> torch.Tensor:
        """Return activations from a specified layer (placeholder)."""
        # TODO: route through hooks or architecture-specific feature methods.
        raise NotImplementedError("Feature extraction requires hooks or model-specific logic.")


def _resolve_device(cfg_model: Any) -> torch.device:
    requested = getattr(cfg_model, "device", None)
    if requested and requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg_model: Any) -> VisionModelWrapper:
    """Instantiate a model based on config."""
    name = getattr(cfg_model, "name", "").lower()
    pretrained = getattr(cfg_model, "pretrained", True)
    feature_layers = getattr(cfg_model, "target_layers", [])
    device = _resolve_device(cfg_model)

    if name == "vit_b16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1 if pretrained else None
        base_model = models.vit_b_16(weights=weights)
    elif name == "clip_vit_b32":
        if open_clip is None:
            raise ImportError("open_clip_torch is required for CLIP models.")
        base_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained=str(pretrained))
    else:
        raise ValueError(f"Unsupported model: {name}")

    base_model.eval()
    wrapper = VisionModelWrapper(base_model, feature_layers=feature_layers)
    wrapper.to(device)
    return wrapper
