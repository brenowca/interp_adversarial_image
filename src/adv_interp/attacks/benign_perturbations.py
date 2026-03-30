"""Benign (non-adversarial) perturbations for validation experiments."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision import transforms
from typing import Any, Mapping


def _cfg_get(cfg: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    """Helper to get config values from dict or object."""
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class GaussianNoise:
    """Add Gaussian noise to images."""
    
    def __init__(self, sigma: float = 0.1):
        self.sigma = sigma
    
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian noise to images."""
        noise = torch.randn_like(images) * self.sigma
        perturbed = images + noise
        return torch.clamp(perturbed, 0.0, 1.0)


class GaussianBlur:
    """Apply Gaussian blur to images."""
    
    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        self.kernel_size = kernel_size
        self.sigma = sigma
        
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        
        # Create Gaussian blur transform
        self.blur_transform = transforms.GaussianBlur(kernel_size, sigma)
    
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian blur to images."""
        # Apply blur to each image individually
        blurred = []
        for img in images:
            blurred_img = self.blur_transform(img)
            blurred.append(blurred_img)
        return torch.stack(blurred)


class JPEGCompression:
    """Simulate JPEG compression artifacts."""
    
    def __init__(self, quality: int = 50):
        self.quality = max(1, min(100, quality))  # Clamp to valid range
    
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Apply JPEG compression to images."""
        try:
            from PIL import Image
            from torchvision.transforms import ToPILImage, ToTensor
            
            to_pil = ToPILImage()
            to_tensor = ToTensor()
            compressed = []
            
            for img in images:
                # Convert to PIL
                pil_img = to_pil(img.cpu())
                
                # Simulate JPEG compression by saving/loading with quality
                import io
                buffer = io.BytesIO()
                pil_img.save(buffer, format='JPEG', quality=self.quality)
                buffer.seek(0)
                compressed_pil = Image.open(buffer)
                
                # Convert back to tensor
                compressed_tensor = to_tensor(compressed_pil)
                compressed.append(compressed_tensor)
            
            return torch.stack(compressed).to(images.device)
            
        except ImportError:
            # Fallback: simple quantization to simulate compression artifacts
            # Reduce precision and add small noise
            quantized = (images * 255).round() / 255
            noise = torch.randn_like(images) * 0.01
            return torch.clamp(quantized + noise, 0.0, 1.0)


class RandomDropout:
    """Apply random pixel dropout (set random pixels to 0)."""
    
    def __init__(self, p: float = 0.1):
        self.p = p
    
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Apply random pixel dropout to images."""
        # Create binary mask for dropout
        mask = torch.rand_like(images) > self.p
        return images * mask.float()


def apply_benign_perturbation(
    images: torch.Tensor, 
    perturbation_type: str, 
    cfg: Mapping[str, Any] | None = None
) -> torch.Tensor:
    """
    Apply benign perturbations to images.
    
    Args:
        images: Input images tensor [B, C, H, W]
        perturbation_type: Type of perturbation ('gaussian_noise', 'gaussian_blur', 
                          'jpeg_compression', 'random_dropout')
        cfg: Configuration dict with parameters for the perturbation
    
    Returns:
        Perturbed images tensor
    """
    cfg = cfg or {}
    
    if perturbation_type == "gaussian_noise":
        sigma = _cfg_get(cfg, "sigma", 0.1)
        perturbator = GaussianNoise(sigma)
    elif perturbation_type == "gaussian_blur":
        kernel_size = _cfg_get(cfg, "kernel_size", 5)
        sigma = _cfg_get(cfg, "sigma", 1.0)
        perturbator = GaussianBlur(kernel_size, sigma)
    elif perturbation_type == "jpeg_compression":
        quality = _cfg_get(cfg, "quality", 50)
        perturbator = JPEGCompression(quality)
    elif perturbation_type == "random_dropout":
        p = _cfg_get(cfg, "p", 0.1)
        perturbator = RandomDropout(p)
    else:
        raise ValueError(f"Unknown perturbation type: {perturbation_type}")
    
    return perturbator(images)