from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .autoencoder import SparseAutoencoder


    class SAETrainer:
        """Lightweight trainer for sparse autoencoders (placeholder)."""

        def __init__(self, sae: SparseAutoencoder, cfg: Any, logger=None):
            self.sae = sae
            self.cfg = cfg
            self.logger = logger
            device_str = getattr(cfg, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = torch.device(device_str)
            self.sae.to(self.device)
            self.optimizer = torch.optim.Adam(
                self.sae.parameters(),
                lr=getattr(cfg, "lr", 1e-3),
                weight_decay=getattr(cfg, "weight_decay", 0.0),
            )

        def fit(self, activation_loader: DataLoader) -> dict[str, float]:
            epochs = getattr(self.cfg, "epochs", 1)
            last_recon = 0.0
            last_sparsity = 0.0
            for epoch in range(epochs):
                for batch in activation_loader:
                    acts = batch[0] if isinstance(batch, (tuple, list)) else batch
                    acts = acts.to(self.device)
                    self.optimizer.zero_grad()
                    recon, latent = self.sae(acts, return_latent=True)
                    recon_loss = F.mse_loss(recon, acts)
                    sparsity = self.sae.sparsity_loss(latent)
                    loss = recon_loss + sparsity
                    loss.backward()
                    self.optimizer.step()
                    last_recon = recon_loss.item()
                    last_sparsity = sparsity.item()
                if self.logger:
                    self.logger.info(
                        "Epoch %s | recon=%.4f sparsity=%.4f", epoch, last_recon, last_sparsity
                    )
            return {"reconstruction": last_recon, "sparsity": last_sparsity}
