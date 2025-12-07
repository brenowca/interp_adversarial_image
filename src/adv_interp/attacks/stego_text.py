from __future__ import annotations

from typing import Any, Mapping

import torch
from torchvision import transforms

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - pillow is expected but optional
    Image = None
    ImageDraw = None
    ImageFont = None


def _cfg_get(cfg: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def embed_hidden_text(
    images: torch.Tensor, cfg: Mapping[str, Any] | None = None
) -> torch.Tensor:
    """Overlay low-contrast text on images to simulate steganography."""
    if Image is None:
        # Fallback: return images untouched.
        return images

    cfg = cfg or {}
    text = _cfg_get(cfg, "text", "hidden")
    opacity = float(_cfg_get(cfg, "opacity", 0.08))
    font_size = int(_cfg_get(cfg, "font_size", 16))
    position = _cfg_get(cfg, "position", "bottom_right")
    color = tuple(_cfg_get(cfg, "color", (255, 255, 255)))

    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()
    out = []

    for image in images:
        pil_img = to_pil(image.cpu())
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        text_bbox = draw.textbbox((0, 0), text, font=font)
        width = text_bbox[2] - text_bbox[0]
        height = text_bbox[3] - text_bbox[1]
        x, y = _resolve_position(pil_img.size, (width, height), position)
        fill_color = tuple(color) + (int(255 * opacity),)
        draw.text((x, y), text, fill=fill_color, font=font)

        blended = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
        out.append(to_tensor(blended))

    return torch.stack(out)


def _resolve_position(
    image_size: tuple[int, int], text_size: tuple[int, int], position: str
) -> tuple[int, int]:
    w, h = image_size
    tw, th = text_size
    position = (position or "bottom_right").lower()
    if position == "center":
        return (w - tw) // 2, (h - th) // 2
    if position == "top_left":
        return 5, 5
    if position == "top_right":
        return max(w - tw - 5, 0), 5
    if position == "bottom_left":
        return 5, max(h - th - 5, 0)
    # default bottom right
    return max(w - tw - 5, 0), max(h - th - 5, 0)
