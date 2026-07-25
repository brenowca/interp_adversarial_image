"""Minimal-*displacement* Carlini-Wagner attack (E-mindisp, design matrix §0 empty cell).

`attacks/carlini_wagner.py` (torchattacks.CW) minimizes the **input** L2 subject to
misclassification. That is the wrong objective for the empty cell of the design
matrix: the thesis variable is ``‖Δx‖`` — the displacement of the *activation* the
detector reads. This module optimizes that quantity directly:

    L(w) = ‖h_L(x(w)) − h_L(x_clean)‖₂²  +  c · max( margin(x(w)), −κ )

with

* ``x(w) = ½(tanh(w) + 1)`` — the CW change of variables, in **pixel [0,1] space**,
  so the box constraint holds by construction (the project's bug nº1 was a clamp in
  *normalized* space; here nothing is ever clamped in normalized space);
* ``h_L`` = the mean-pooled activation of ``target_layer`` — the SAME representation
  the detector consumes (``analysis.displacement.mean_pool_displacement``), which
  makes this the strongest form of the question;
* ``margin`` = ``logit_true − max_{i≠true} logit_i`` (CW's f6); success ⟺ top-1 flips
  and ``margin ≤ −κ``;
* an **outer binary search on c** (standard CW schedule: halve on success, ×10 while
  no upper bound is known) so that we converge on the smallest attack weight that
  still succeeds — i.e. the smallest displacement we can find that still flips.

The returned ``dx_floor`` per image is the **smallest realized ‖Δh_L‖ among all steps
that succeeded**, over the whole search. It is an **upper bound on the true minimum**:
we found a successful attack there, so the minimum is ≤ that. It is never evidence
that a smaller displacement is impossible (that would confuse an optimizer failure
with a fundamental limit).

Contract mirrors ``fgsm_attack`` / ``pgd_attack`` / ``cw_attack``: ``images`` are
NORMALIZED and ``model`` consumes normalized inputs; adversarial images come back
NORMALIZED, same shape/device.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# Reuse the [0,1]→logits view used by the input-L2 CW (single definition of the
# "consume pixel space, renormalize inside" pattern).
from adv_interp.attacks.carlini_wagner import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _Normalized01View,
)

_TANH_EPS = 1e-6


def _resolve_module(model: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted module path, trying the wrapper's inner ``.model`` first.

    ``VisionModelWrapper`` holds the torchvision model in ``.model``, so the
    canonical layer name ``encoder.layers.encoder_layer_10.mlp`` resolves there;
    a bare ``nn.Module`` (tests) resolves directly.
    """
    roots = []
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        roots.append(inner)
    roots.append(model)
    for root in roots:
        node = root
        ok = True
        for attr in path.split("."):
            if not hasattr(node, attr):
                ok = False
                break
            node = getattr(node, attr)
        if ok and isinstance(node, nn.Module):
            return node
    raise AttributeError(
        f"target_layer '{path}' does not resolve to a module on {type(model).__name__}"
    )


class _GraphTap:
    """Forward hook that RETAINS the layer output as a live graph node.

    The project's standard activation hooks ``.detach()`` under ``no_grad``
    (models/hooks.py) — that kills the graph we need to differentiate ‖Δh‖ through.
    Same reasoning as ``cli/compute_jacobian.local_jacobian``.
    """

    def __init__(self, module: nn.Module):
        self._module = module
        self._handle = None
        self.output: torch.Tensor | None = None

    def __enter__(self) -> "_GraphTap":
        def _hook(_m, _inp, output):
            self.output = output

        self._handle = self._module.register_forward_hook(_hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
        self.output = None


def _pool(h: torch.Tensor) -> torch.Tensor:
    """Mean-pool over tokens, matching the detector's representation."""
    return h.mean(dim=1) if h.dim() == 3 else h


def _margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """CW f6 margin: logit_true − max_{i≠true} logit_i (≤ 0 ⟺ top-1 flipped)."""
    true_logit = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    masked = logits.scatter(1, labels.view(-1, 1), float("-inf"))
    other = masked.max(dim=1).values
    return true_logit - other


@torch.no_grad()
def _pooled_activation(
    view01: nn.Module, tap_module: nn.Module, x01: torch.Tensor
) -> torch.Tensor:
    with _GraphTap(tap_module) as tap:
        _ = view01(x01)
        return _pool(tap.output).detach()


def cw_min_displacement(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    target_layer: str,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
    steps: int = 200,
    binary_search_steps: int = 9,
    lr: float = 0.01,
    c_init: float = 1.0,
    kappa: float = 0.0,
    record_trace: bool = False,
) -> dict:
    """Per-image minimal-‖Δh_L‖ successful attack via CW-style binary search on c.

    Parameters
    ----------
    model : consumes NORMALIZED inputs (``VisionModelWrapper`` or bare module).
    images, labels : NORMALIZED images (B,C,H,W) and true labels (B,).
    target_layer : dotted path of the layer whose mean-pooled activation is the
        displacement objective (e.g. ``encoder.layers.encoder_layer_10.mlp``).
        Always passed explicitly — never inferred (first-key bug guard).
    steps : inner Adam steps per binary-search step.
    binary_search_steps : outer steps on c.
    kappa : confidence margin; success requires ``margin ≤ −κ``.
    record_trace : also return the per-outer-step realized (dx, success, pooled
        activation) — the raw material for a (‖Δx‖, ASR, AUC) frontier.

    Returns
    -------
    dict with, per image (all detached, on the input device):
        ``adv``        (B,C,H,W) NORMALIZED best candidate: the minimal-‖Δh‖
                       successful one; for images that never succeeded, the
                       lowest-margin (closest-to-success) candidate seen.
        ``dx_floor``   (B,) smallest successful ‖Δh_L‖ — NaN where no success.
                       UPPER BOUND on the true minimum (see module docstring).
        ``dx_returned``(B,) ‖Δh_L‖ of the returned candidate (finite everywhere).
        ``success``    (B,) bool — at least one step flipped top-1 with margin ≤ −κ.
        ``c_best``     (B,) the c that produced the returned candidate.
        ``margin_best``(B,) margin of the returned candidate.
        ``n_success_steps`` (B,) number of inner steps that succeeded.
        ``trace``      list (len = binary_search_steps) of per-outer-step dicts
                       ``{c, dx, success, h}`` (only if ``record_trace``).
    """
    device = images.device
    dtype = images.dtype
    b = images.shape[0]
    mean_t = torch.as_tensor(mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=device, dtype=dtype).view(1, -1, 1, 1)

    view01 = _Normalized01View(model, mean_t, std_t).to(device).eval()
    tap_module = _resolve_module(model, target_layer)

    # Only w carries gradient; freezing the weights avoids building/accumulating
    # parameter grads on every one of the (bss × steps) backward passes. The
    # original flags are restored before returning (the caller's model is shared).
    prev_requires_grad = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in prev_requires_grad:
        p.requires_grad_(False)
    try:
        return _search(
            model=model, view01=view01, tap_module=tap_module, images=images,
            labels=labels, mean_t=mean_t, std_t=std_t, steps=steps,
            binary_search_steps=binary_search_steps, lr=lr, c_init=c_init,
            kappa=kappa, record_trace=record_trace, device=device, b=b,
        )
    finally:
        for p, flag in prev_requires_grad:
            p.requires_grad_(flag)


def _search(
    *, model, view01, tap_module, images, labels, mean_t, std_t, steps,
    binary_search_steps, lr, c_init, kappa, record_trace, device, b,
) -> dict:
    """Inner driver of :func:`cw_min_displacement` (kept separate so the caller's
    parameter ``requires_grad`` flags are always restored)."""

    labels = labels.to(device)

    # Clean reference activation: taken from the images AS STORED (normalized), i.e.
    # exactly what the canonical pipeline hooks — so this ‖Δh‖ is comparable to
    # cli/compute_displacement's.
    with _GraphTap(tap_module) as tap, torch.no_grad():
        _ = model(images)
        h_clean = _pool(tap.output).detach()

    # Pixel-space [0,1] view of the clean images; the tanh change of variables makes
    # every iterate a valid image by construction (no clamp anywhere).
    x01_clean = (images.detach() * std_t + mean_t).clamp(0.0, 1.0)
    w0 = torch.atanh(
        (x01_clean * 2.0 - 1.0).clamp(-1.0 + _TANH_EPS, 1.0 - _TANH_EPS)
    )

    c = torch.full((b,), float(c_init), device=device, dtype=torch.float32)
    c_lower = torch.zeros(b, device=device, dtype=torch.float32)
    c_upper = torch.full((b,), 1e10, device=device, dtype=torch.float32)

    best_dx = torch.full((b,), float("inf"), device=device)
    best_adv01 = x01_clean.clone()
    best_c = torch.full((b,), float("nan"), device=device)
    best_margin = torch.full((b,), float("nan"), device=device)
    n_success_steps = torch.zeros(b, device=device, dtype=torch.long)

    # Fallback for images that never succeed: keep the closest-to-success candidate.
    fb_margin = torch.full((b,), float("inf"), device=device)
    fb_adv01 = x01_clean.clone()
    fb_c = torch.full((b,), float("nan"), device=device)

    trace: list[dict] = []

    for outer in range(binary_search_steps):
        w = w0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)

        outer_dx = torch.full((b,), float("inf"), device=device)
        outer_succ = torch.zeros(b, device=device, dtype=torch.bool)
        outer_h = torch.zeros_like(h_clean)

        for _step in range(steps):
            x01 = 0.5 * (torch.tanh(w) + 1.0)
            with _GraphTap(tap_module) as tap:
                logits = view01(x01)
                h = _pool(tap.output)

            dh = h - h_clean
            disp_sq = dh.pow(2).sum(dim=1)
            margin = _margin(logits, labels)
            loss = (disp_sq + c * torch.clamp(margin, min=-float(kappa))).sum()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            with torch.no_grad():
                dxn = disp_sq.detach().clamp_min(0).sqrt()
                marg = margin.detach()
                succ = (logits.detach().argmax(dim=1) != labels) & (marg <= -float(kappa))
                n_success_steps += succ.long()

                # global best = minimal successful displacement seen anywhere
                better = succ & (dxn < best_dx)
                best_dx = torch.where(better, dxn, best_dx)
                best_adv01 = torch.where(better.view(-1, 1, 1, 1), x01.detach(), best_adv01)
                best_c = torch.where(better, c, best_c)
                best_margin = torch.where(better, marg, best_margin)

                # per-outer-step best (frontier trace)
                o_better = succ & (dxn < outer_dx)
                outer_dx = torch.where(o_better, dxn, outer_dx)
                outer_succ |= succ
                if record_trace:
                    # for a step with no success yet, keep the latest activation so
                    # the trace still describes a realized perturbation
                    take = o_better | (~outer_succ)
                    outer_h = torch.where(take.view(-1, 1), h.detach(), outer_h)

                # fallback (never-successful images): lowest margin seen
                f_better = marg < fb_margin
                fb_margin = torch.where(f_better, marg, fb_margin)
                fb_adv01 = torch.where(f_better.view(-1, 1, 1, 1), x01.detach(), fb_adv01)
                fb_c = torch.where(f_better, c, fb_c)

        if record_trace:
            trace.append(
                {
                    "c": c.detach().clone().cpu(),
                    "dx": torch.where(outer_succ, outer_dx, torch.full_like(outer_dx, float("nan"))).cpu(),
                    "success": outer_succ.detach().clone().cpu(),
                    "h": outer_h.detach().clone().cpu(),
                }
            )

        # --- binary search update on c (standard CW schedule) ---
        # success ⇒ we can afford a SMALLER attack weight (more weight on displacement)
        with torch.no_grad():
            c_upper = torch.where(outer_succ, torch.minimum(c_upper, c), c_upper)
            c_lower = torch.where(outer_succ, c_lower, torch.maximum(c_lower, c))
            bounded = c_upper < 1e9
            c = torch.where(
                outer_succ | bounded,
                (c_lower + c_upper) / 2.0,
                c * 10.0,
            )

    success = torch.isfinite(best_dx)
    adv01 = torch.where(success.view(-1, 1, 1, 1), best_adv01, fb_adv01)
    out_c = torch.where(success, best_c, fb_c)
    out_margin = torch.where(success, best_margin, fb_margin)

    # ‖Δh‖ of the candidate actually returned (finite for every image).
    dx_returned = (_pooled_activation(view01, tap_module, adv01) - h_clean).norm(dim=1)

    adv = (adv01 - mean_t) / std_t
    return {
        "adv": adv.detach(),
        "adv01": adv01.detach(),
        "dx_floor": torch.where(success, best_dx, torch.full_like(best_dx, float("nan"))).detach(),
        "dx_returned": dx_returned.detach(),
        "success": success.detach(),
        "c_best": out_c.detach(),
        "margin_best": out_margin.detach(),
        "n_success_steps": n_success_steps.detach(),
        "h_clean": h_clean.detach(),
        "trace": trace,
    }
