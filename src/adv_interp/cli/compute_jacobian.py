"""Unit E / E12 — compute the Jacobian J = ∂logits/∂x and run the j-space split.

Two regimes (EXPERIMENT_PLAN_ATTACKS.md E12):

* **E12a (exact, head-input rep).** The classification head is a single
  ``nn.Linear(768, 10)`` (``wrapper.model.heads.head``). torchvision's
  ``VisionTransformer.forward`` is ``x = self.encoder(x); x = x[:, 0];
  x = self.heads(x)`` — so the rep the head consumes is the post-final-LayerNorm
  CLS token (the encoder already applies ``ln``). At THAT rep the Jacobian is
  exactly the head weight: ``J = W`` (shape ``[10, 768]``). We capture the rep
  with a forward hook on ``model.encoder`` (take ``out[:, 0]``), compute the
  clean→perturbed displacement Δx, and hand ``(Δx, W)`` to ``jspace.decompose``.

* **E12b (local, per-example).** At an intermediate ``encoder_layer_k.mlp`` the
  Jacobian is example-dependent. The standard activation hooks ``.detach()`` under
  ``torch.no_grad()`` (models/hooks.py:34-35, collect_activations.py), which kills
  the graph — so this file installs a NEW differentiable forward: a hook that
  RETAINS the mlp output as a live graph node (no ``.detach()``, no ``no_grad``),
  then ``torch.autograd.grad`` of each of the 10 logits w.r.t. that node
  (≤10 backward passes/image). The per-token grads are summed to the (C, D)
  Jacobian of the mean-pooled rep the detector uses.

The AUC/decomposition come from ``adv_interp.analysis.jspace`` (imported); this
file only produces the Jacobians and the representations. Best-effort exploratory
CLI — the unit-tested contract is ``jspace.decompose`` / ``jspace.projection_ablation``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from adv_interp.analysis.jspace import decompose, projection_ablation
from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


# --------------------------------------------------------------------------- I/O


def _load_batches(variant_dir: Path) -> Iterable[Dict[str, Tensor]]:
    for pt_file in sorted(variant_dir.glob("batch_*.pt")):
        yield torch.load(pt_file, map_location="cpu")


def _load_variant(variant_dir: Path, max_batches: int | None) -> Tuple[Tensor, Tensor]:
    """Concatenate images/labels of one attack variant (clean/fgsm/...)."""
    imgs: List[Tensor] = []
    labels: List[Tensor] = []
    for i, batch in enumerate(_load_batches(variant_dir)):
        if max_batches is not None and i >= max_batches:
            break
        imgs.append(batch["images"])
        labels.append(batch.get("labels", torch.zeros(len(batch["images"]), dtype=torch.long)))
    if not imgs:
        raise RuntimeError(f"No batch_*.pt found under {variant_dir}")
    return torch.cat(imgs, 0), torch.cat(labels, 0)


# ------------------------------------------------------------ E12a: head-input rep


def head_input_reps(wrapper: nn.Module, images: Tensor, device, batch_size: int = 32) -> Tensor:
    """Post-final-LN CLS token (dim 768) — the rep the linear head consumes.

    Captured with a hook on ``model.encoder`` whose output is ``(B, T, D)``; the
    CLS token is column 0. No grad needed (E12a uses the exact analytic J = W).
    """
    captured: Dict[str, Tensor] = {}

    def _hook(_module, _inp, output):
        captured["rep"] = output[:, 0].detach()

    handle = wrapper.model.encoder.register_forward_hook(_hook)
    reps: List[Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                chunk = images[start : start + batch_size].to(device)
                _ = wrapper(chunk)
                reps.append(captured["rep"].cpu())
    finally:
        handle.remove()
    return torch.cat(reps, 0)


# ------------------------------------------------ E12b: differentiable local Jacobian


def local_jacobian(
    wrapper: nn.Module, image: Tensor, target_layer: str, device
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-example J = ∂logits/∂(mean-pooled mlp_k output) and the mean-pooled rep.

    A retain-grad hook keeps the mlp output as a live graph node (contrast the
    frozen ``.detach()``/``no_grad`` collection path). We backprop each of the 10
    logits (≤10 passes) and sum the per-token grads — the chain rule of the mean
    pool the detector applies — to a (C, D) Jacobian. Returns ``(J, x_rep)`` with
    ``x_rep`` the mean-pooled (D,) representation.
    """
    module = wrapper.model
    for attr in target_layer.split("."):
        module = getattr(module, attr)

    node: Dict[str, Tensor] = {}

    def _hook(_m, _inp, output):
        output.retain_grad()
        node["out"] = output  # (B, T, D), graph-attached

    handle = module.register_forward_hook(_hook)
    try:
        x = image.unsqueeze(0).to(device)  # per-example
        logits = wrapper(x)                 # (1, C) — NO no_grad, graph is live
        mlp_out = node["out"]               # (1, T, D)
        C = logits.shape[1]
        rows: List[np.ndarray] = []
        for c in range(C):
            grad = torch.autograd.grad(logits[0, c], mlp_out, retain_graph=(c < C - 1))[0]
            # sum over tokens = ∂logit/∂(mean-pooled rep) up to the 1/T pool factor,
            # which is a positive scalar and irrelevant to the projector P.
            rows.append(grad[0].sum(dim=0).detach().cpu().numpy())
        J = np.stack(rows, 0)               # (C, D)
        x_rep = mlp_out[0].mean(dim=0).detach().cpu().numpy()  # (D,)
    finally:
        handle.remove()
    return J, x_rep


# --------------------------------------------------------------------------- driver


def _decomp_stats(dx: np.ndarray, J: np.ndarray) -> dict:
    dx_par, dx_perp = decompose(dx, J)
    n_par = np.linalg.norm(dx_par, axis=1)
    n_perp = np.linalg.norm(dx_perp, axis=1)
    n_tot = np.linalg.norm(dx, axis=1)
    frac_par = (n_par ** 2) / np.clip(n_tot ** 2, 1e-12, None)
    return {
        "mean_frac_energy_par": float(np.mean(frac_par)),
        "mean_frac_energy_perp": float(np.mean(1.0 - frac_par)),
        "mean_norm_par": float(np.mean(n_par)),
        "mean_norm_perp": float(np.mean(n_perp)),
        "n": int(dx.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E12 Jacobian j-space decomposition")
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument("--model-config", dest="model_config", default=None)
    parser.add_argument("--attacks-dir", required=True, help="Dir with clean/<variant> subdirs of batch_*.pt")
    parser.add_argument("--variant", default="fgsm", help="Adversarial variant subdir to compare vs clean")
    parser.add_argument(
        "--target-layer",
        default="encoder.layers.encoder_layer_10.mlp",
        help="Explicit mlp layer for E12b (never inferred; first-key bug guard).",
    )
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--e12b-max-images", type=int, default=64, help="cap per-image Jacobians (cost)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    run_dir = Path(args.output) if args.output else create_run_dir(
        getattr(cfg, "output_root", "outputs/runs"), prefix="jacobian"
    )
    logger = setup_logger(run_dir, "compute_jacobian")

    wrapper = load_model(cfg.model)
    device = next(wrapper.parameters()).device
    wrapper.eval()

    attacks_root = Path(args.attacks_dir)
    clean_imgs, _ = _load_variant(attacks_root / "clean", args.max_batches)
    adv_imgs, _ = _load_variant(attacks_root / args.variant, args.max_batches)
    n = min(len(clean_imgs), len(adv_imgs))
    clean_imgs, adv_imgs = clean_imgs[:n], adv_imgs[:n]
    logger.info("Loaded %d paired images (clean vs %s)", n, args.variant)

    results: dict = {
        "variant": args.variant,
        "target_layer_e12b": args.target_layer,
        "n_images": n,
    }

    # ---- E12a: exact Jacobian at the head-input rep (J = W) ----
    W = wrapper.model.heads.head.weight.detach().cpu().numpy()  # (10, 768)
    logger.info("E12a: head weight W shape %s", W.shape)
    rep_clean = head_input_reps(wrapper, clean_imgs, device).numpy()
    rep_adv = head_input_reps(wrapper, adv_imgs, device).numpy()
    dx_head = rep_adv - rep_clean  # (n, 768)
    results["e12a"] = {"J_shape": list(W.shape), "displacement": _decomp_stats(dx_head, W)}

    # projection-ablation detector test at the head rep: clean(0) vs adv(1)
    X = np.concatenate([rep_clean, rep_adv], 0)
    y = np.concatenate([np.zeros(n), np.ones(n)])
    groups = np.concatenate([np.arange(n), np.arange(n)])
    results["e12a"]["projection_ablation"] = projection_ablation(X, y, groups, W)
    logger.info("E12a projection_ablation: %s", results["e12a"]["projection_ablation"])

    # ---- E12b: local per-example Jacobians at mlp_k (differentiable forward) ----
    m = min(args.e12b_max_images, n)
    Js, reps_c, reps_a = [], [], []
    for i in range(m):
        Jc, xc = local_jacobian(wrapper, clean_imgs[i], args.target_layer, device)
        _, xa = local_jacobian(wrapper, adv_imgs[i], args.target_layer, device)
        Js.append(Jc)          # decompose vs the clean-point Jacobian
        reps_c.append(xc)
        reps_a.append(xa)
    if Js:
        reps_c = np.stack(reps_c, 0)
        reps_a = np.stack(reps_a, 0)
        dx_mlp = reps_a - reps_c
        # per-example projector: average energy fraction over the m examples
        fracs = []
        for i in range(m):
            par, perp = decompose(dx_mlp[i : i + 1], Js[i])
            npar = float(np.linalg.norm(par))
            ntot = float(np.linalg.norm(dx_mlp[i]))
            fracs.append((npar ** 2) / max(ntot ** 2, 1e-12))
        results["e12b"] = {
            "J_shape": list(Js[0].shape),
            "n_images": m,
            "mean_frac_energy_par": float(np.mean(fracs)),
            "mean_frac_energy_perp": float(1.0 - np.mean(fracs)),
        }
        logger.info("E12b energy in parallel subspace: %.4f", float(np.mean(fracs)))

    out_path = run_dir / "jacobian_metrics.json"
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
