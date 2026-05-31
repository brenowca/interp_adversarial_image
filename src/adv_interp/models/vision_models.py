from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable
import warnings

import torch
from torch import nn
from torchvision import models

try:
    import open_clip
except Exception:  # pragma: no cover - optional dependency
    open_clip = None

_logger = logging.getLogger(__name__)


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

    def forward_features(
        self, images: torch.Tensor, layer_name: str | None = None
    ) -> torch.Tensor:
        """Return activations from a specified layer (placeholder)."""
        # TODO: route through hooks or architecture-specific feature methods.
        raise NotImplementedError(
            "Feature extraction requires hooks or model-specific logic."
        )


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
    image_size = getattr(cfg_model, "image_size", 224)
    num_classes = getattr(cfg_model, "num_classes", 1000)
    device = _resolve_device(cfg_model)

    if name == "vit_b16":
        if pretrained:
            # Use 224px weights by default; swap to SWAG (384px) if requested.
            weights = (
                models.ViT_B_16_Weights.IMAGENET1K_V1
                if image_size <= 224
                else models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
            )
        else:
            weights = None
        try:
            base_model = models.vit_b_16(weights=weights)
        except Exception as exc:  # pragma: no cover - offline/permission fallback
            warnings.warn(
                f"Falling back to randomly initialized ViT-B/16 (pretrained download failed: {exc})"
            )
            base_model = models.vit_b_16(weights=None)
        # If downstream tasks have different class counts, adjust the head.
        head_source = "imagenet1k_pretrained"
        if num_classes and getattr(base_model.heads, "head", None) is not None:
            in_features = base_model.heads.head.in_features
            if (
                in_features is not None
                and getattr(base_model.heads.head, "out_features", None) != num_classes
            ):
                base_model.heads.head = nn.Linear(in_features, num_classes)
                head_source = "random_init"

        # Optionally load a fine-tuned classification head (see DESIGN_CHOICES D1).
        finetuned_head_ckpt = getattr(cfg_model, "finetuned_head_ckpt", None)
        if finetuned_head_ckpt:
            ckpt_path = Path(finetuned_head_ckpt)
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"finetuned_head_ckpt={ckpt_path} does not exist. "
                    "Run `python -m adv_interp.cli.finetune_head` first."
                )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "head_state_dict" not in ckpt:
                raise KeyError(
                    f"Checkpoint {ckpt_path} missing 'head_state_dict'. Got keys: {list(ckpt.keys())}"
                )
            base_model.heads.head.load_state_dict(ckpt["head_state_dict"])
            head_source = f"finetuned:{ckpt_path} (val_accuracy={ckpt.get('val_accuracy')})"
        _logger.info("ViT-B/16 head source: %s", head_source)
    elif name == "vit_l16":
        if pretrained:
            weights = (
                models.ViT_L_16_Weights.IMAGENET1K_V1
                if image_size <= 224
                else models.ViT_L_16_Weights.IMAGENET1K_SWAG_E2E_V1
            )
        else:
            weights = None
        try:
            base_model = models.vit_l_16(weights=weights)
        except Exception as exc:  # pragma: no cover - offline/permission fallback
            warnings.warn(
                f"Falling back to randomly initialized ViT-L/16 (pretrained download failed: {exc})"
            )
            base_model = models.vit_l_16(weights=None)
        # If downstream tasks have different class counts, adjust the head.
        head_source = "imagenet1k_pretrained"
        if num_classes and getattr(base_model.heads, "head", None) is not None:
            in_features = base_model.heads.head.in_features
            if (
                in_features is not None
                and getattr(base_model.heads.head, "out_features", None) != num_classes
            ):
                base_model.heads.head = nn.Linear(in_features, num_classes)
                head_source = "random_init"

        # Optionally load a fine-tuned classification head (see DESIGN_CHOICES D1).
        finetuned_head_ckpt = getattr(cfg_model, "finetuned_head_ckpt", None)
        if finetuned_head_ckpt:
            ckpt_path = Path(finetuned_head_ckpt)
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"finetuned_head_ckpt={ckpt_path} does not exist. "
                    "Run `python -m adv_interp.cli.finetune_head` first."
                )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "head_state_dict" not in ckpt:
                raise KeyError(
                    f"Checkpoint {ckpt_path} missing 'head_state_dict'. Got keys: {list(ckpt.keys())}"
                )
            base_model.heads.head.load_state_dict(ckpt["head_state_dict"])
            head_source = f"finetuned:{ckpt_path} (val_accuracy={ckpt.get('val_accuracy')})"
        _logger.info("ViT-L/16 head source: %s", head_source)
    elif name == "clip_vit_b32":
        if open_clip is None:
            raise ImportError("open_clip_torch is required for CLIP models.")
        try:
            base_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained=str(pretrained)
            )
        except Exception as exc:  # pragma: no cover
            warnings.warn(
                f"Falling back to randomly initialized CLIP ViT-B/32 (download failed: {exc})"
            )
            base_model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained=None
            )
    else:
        raise ValueError(f"Unsupported model: {name}")

    base_model.eval()
    wrapper = VisionModelWrapper(base_model, feature_layers=feature_layers)
    wrapper.to(device)
    return wrapper
