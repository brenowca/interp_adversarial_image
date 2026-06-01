from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SparseAutoencoder(nn.Module):
    """Minimal sparse autoencoder with linear encoder/decoder."""

    def __init__(self, input_dim: int, latent_dim: int, sparsity_coeff: float = 1e-3):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)
        self.sparsity_coeff = sparsity_coeff

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        latent = F.relu(self.encoder(x))
        recon = self.decoder(latent)
        if return_latent:
            return recon, latent
        return recon

    def sparsity_loss(self, latent: torch.Tensor) -> torch.Tensor:
        """L1 sparsity prior on latent activations."""
        return self.sparsity_coeff * latent.abs().mean()


class TopKSparseAutoencoder(nn.Module):
    """SAE with structural top-k sparsity (Makhzani-style; cf. Gao et al. 2024).

    Keeps only the largest k pre-activations per sample and zeros the rest,
    then applies ReLU. No L1 penalty — sparsity is enforced by construction
    so `sparsity_loss` returns 0 (kept on interface for parity with the
    vanilla SAE so the trainer stays agnostic).

    Args:
        input_dim: dimension of the activations to encode.
        latent_dim: dimension of the dictionary.
        k: number of latents to keep active per sample (per-row top-k along
            the last dim of the encoded tensor).
    """

    def __init__(self, input_dim: int, latent_dim: int, k: int):
        super().__init__()
        if k <= 0 or k > latent_dim:
            raise ValueError(f"k must be in (0, latent_dim={latent_dim}], got {k}")
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)
        self.k = k

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        pre = self.encoder(x)
        # Per-sample top-k along the latent axis (last dim). Keep the actual
        # pre-activation values at those positions; zero the rest. ReLU after
        # forces non-negative latents (consistent with vanilla SAE convention).
        values, indices = torch.topk(pre, k=self.k, dim=-1)
        mask = torch.zeros_like(pre)
        mask.scatter_(-1, indices, values)
        latent = F.relu(mask)
        recon = self.decoder(latent)
        if return_latent:
            return recon, latent
        return recon

    def sparsity_loss(self, latent: torch.Tensor) -> torch.Tensor:
        """No-op for TopK (structural sparsity). Returns a 0 tensor on the
        same device/dtype as `latent` so the trainer can sum it without
        device/dtype complaints.
        """
        return torch.zeros((), device=latent.device, dtype=latent.dtype)
