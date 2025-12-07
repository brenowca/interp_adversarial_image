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
