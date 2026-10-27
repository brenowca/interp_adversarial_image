"""JOURNAL_V3 P8 — adaptive objective against a linear probe at one layer.

The probe is the deployed detector of CLAUDE.md §4: features of one hooked layer,
mean-pooled over tokens (rep ``x``) or SAE latents per token then mean-pooled (rep
``z``: ``relu(enc(a))``, the arithmetic of ``reduce_acts`` / ``encode_latents``),
standardized with the TRAIN-fold statistics, then a logistic layer. The score is the
probe LOGIT (pre-sigmoid), so the detector term does not saturate.

Objective (to maximize):  CE(f(x'), y) − λ · logit_probe(x')
Success per image:        argmax f(x') ≠ y  ∧  logit_probe(x') < τ

Used through ``apgd_attack(..., objective=ProbeObjective(...))``. Probe weights are
frozen (no grad); the activation hook does NOT detach, so the detector term reaches
the input.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from adv_interp.models.hooks import register_activation_hooks


class ProbeObjective:
    def __init__(
        self,
        model: torch.nn.Module,
        layer_name: str,
        weight: torch.Tensor,
        bias: float,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        lam: float,
        tau: float,
        sae: Optional[torch.nn.Module] = None,
    ):
        self.model = model
        self.layer_name = layer_name
        dev = next(model.parameters()).device
        self.w = torch.as_tensor(weight, dtype=torch.float32, device=dev).flatten()
        self.b = float(bias)
        self.mu = torch.as_tensor(feat_mean, dtype=torch.float32, device=dev).flatten()
        self.sd = torch.as_tensor(feat_std, dtype=torch.float32, device=dev).flatten()
        self.lam = float(lam)
        self.tau = float(tau)
        self.sae = sae
        if sae is not None:
            for p in sae.parameters():
                p.requires_grad_(False)
        self._acts, self._handles = register_activation_hooks(model, [layer_name], detach=False)
        if not self._handles:
            raise RuntimeError(f"no hook installed for {layer_name}")

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def features(self, acts: torch.Tensor) -> torch.Tensor:
        """(B, T, D) activations → (B, F) probe features (x or z), float32."""
        acts = acts.to(self.w.dtype)
        if self.sae is None:
            return acts.mean(dim=1)
        _, latent = self.sae(acts, return_latent=True)
        return latent.mean(dim=1)

    def score(self, feats: torch.Tensor) -> torch.Tensor:
        """Probe logit on standardized features."""
        return ((feats - self.mu) / self.sd) @ self.w + self.b

    def forward(self, xn: torch.Tensor):
        """Returns (logits, probe logit) for normalized images in ONE model forward."""
        self._acts.clear()
        logits = self.model(xn)
        if self.layer_name not in self._acts:
            raise RuntimeError(f"hook for {self.layer_name} did not fire")
        return logits, self.score(self.features(self._acts[self.layer_name]))

    def __call__(self, xn: torch.Tensor, labels: torch.Tensor):
        logits, s = self.forward(xn)
        loss = F.cross_entropy(logits, labels, reduction="none") - self.lam * s
        success = (logits.argmax(1) != labels) & (s < self.tau)
        return loss, success.detach()
