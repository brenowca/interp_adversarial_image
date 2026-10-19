#!/usr/bin/env python3
"""E1 — calibrate the 4 benign families to match FGSM's ACTIVATION displacement ‖Δx‖.

Breno's decision (2026-07-22): the H2-matched-dx run matches benigns to FGSM's
*activation-space* displacement ‖Δx‖ at the probed layer (mlp_10), NOT their
input-L2 (that was 2026-06-29_h2-v2-eps0004). This gives E5's collapse test
overlapping ‖Δx‖ supports across families.

Steps (GPU — model forward through a hook at mlp_10):
  1. Build ViT-B/16 (May head) + a forward hook at mlp_10; forward_fn(x) → (B,T,D).
  2. Measure the FGSM ε=0.004 target ‖Δx‖ at mlp_10 from the reused clean/fgsm
     attack images (paired, mean-pooled displacement).
  3. Per benign family, bisect the controlling knob so measure_displacement(...) ≈
     the FGSM target (best-effort; honest within_tol flag — nothing relaxed).
  4. Write config/attack/benign_<type>_dx.yaml and a JSON calibration report.

Reuses the calibration primitives committed in scripts/calibrate_benign_l2.py
(measure_displacement, bisect, SEARCH) — this driver only supplies the forward_fn
and a wider knob range (benigns need LARGER input perturbations than FGSM to reach
the same ‖Δx‖, so the input-L2 bounds are too tight).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# The pipeline runs this with cwd = the worktree root; make `scripts.` importable.
sys.path.insert(0, os.getcwd())

from scripts.calibrate_benign_l2 import (  # noqa: E402
    SEARCH,
    bisect,
    load_clean,
    measure_displacement,
)
from adv_interp.config import load_config  # noqa: E402
from adv_interp.models.hooks import register_activation_hooks  # noqa: E402
from adv_interp.models.vision_models import load_model  # noqa: E402

# Wider knob ranges than the input-L2 SEARCH: matching FGSM's ‖Δx‖ needs a larger
# input perturbation than matching its input-L2. increasing / is_int / param /
# fixed are inherited from SEARCH (displacement is monotone in the same knob).
DX_BOUNDS = {
    "gaussian_noise": (1e-4, 0.30),
    "gaussian_blur": (0.05, 8.0),
    "jpeg_compression": (1, 98),
    "random_dropout": (0.0, 0.05),
}


def build_forward_fn(model, layer_name, device):
    activations, _handles = register_activation_hooks(model, [layer_name])
    if layer_name not in activations and not _handles:
        raise RuntimeError(f"no hook installed for {layer_name}")

    def forward_fn(images_norm: torch.Tensor) -> torch.Tensor:
        activations.clear()
        with torch.no_grad():
            model(images_norm.to(device))
        if layer_name not in activations:
            raise RuntimeError(f"hook for {layer_name} did not fire")
        return activations[layer_name].detach().float().cpu()

    return forward_fn


def measure_fgsm_target(clean_batches, fgsm_batches, forward_fn) -> float:
    """Mean per-image ‖Δx‖ between paired clean and fgsm activations at the layer."""
    dxs = []
    for c, f in zip(clean_batches, fgsm_batches):
        ac = forward_fn(c)
        af = forward_fn(f)
        dxs.append((af.mean(1) - ac.mean(1)).flatten(1).norm(dim=1))
    return torch.cat(dxs).mean().item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-dir", required=True, type=Path,
                    help="Reused clean attack-image dir (batch_*.pt with 'images').")
    ap.add_argument("--fgsm-dir", required=True, type=Path,
                    help="Reused fgsm@0.004 attack-image dir (paired to clean).")
    ap.add_argument("--base-config", default="config/base.yaml")
    ap.add_argument("--model-config", default="config/model/vit_b16_6layer.yaml")
    ap.add_argument("--layer", default="encoder.layers.encoder_layer_10.mlp")
    ap.add_argument("--max-batches", type=int, default=12,
                    help="Clean/fgsm batches used for the (stable) mean ‖Δx‖ estimate.")
    ap.add_argument("--tol", default=0.20, type=float, help="Reported ±tol band on the target.")
    ap.add_argument("--out-dir", default=Path("config/attack"), type=Path)
    ap.add_argument("--suffix", default="dx")
    ap.add_argument("--report", required=True, type=Path, help="JSON calibration report path.")
    ap.add_argument("--types", nargs="*", default=list(SEARCH))
    # P7 (2026-10-19) additive knobs; defaults reproduce E1 exactly.
    ap.add_argument("--target-label", default="FGSM ε=0.004",
                    help="Name of the attack in --fgsm-dir (any paired attack dir works).")
    ap.add_argument("--blur-kernel-size", type=int, default=None,
                    help="Override gaussian_blur fixed kernel_size (E1: 11).")
    ap.add_argument("--blur-sigma-max", type=float, default=None,
                    help="Override gaussian_blur sigma upper bound (E1: 8.0).")
    args = ap.parse_args()

    cfg = load_config(args.base_config, model=args.model_config)
    model = load_model(cfg.model)
    device = next(model.parameters()).device
    print(f"model on {device}; hooking {args.layer}", flush=True)
    forward_fn = build_forward_fn(model, args.layer, device)

    clean = load_clean(args.clean_dir, args.max_batches)
    fgsm = load_clean(args.fgsm_dir, args.max_batches)
    n = sum(b.shape[0] for b in clean)
    print(f"calib images: {n} (from {len(clean)} batches)", flush=True)

    bounds = dict(DX_BOUNDS)
    if args.blur_sigma_max is not None:
        bounds["gaussian_blur"] = (bounds["gaussian_blur"][0], args.blur_sigma_max)
    fixed_over = {"gaussian_blur": {"kernel_size": args.blur_kernel_size}} \
        if args.blur_kernel_size is not None else {}

    target = measure_fgsm_target(clean, fgsm, forward_fn)
    print(f"{args.target_label} target ‖Δx‖ @ mlp_10 = {target:.4f} (mean over {n} imgs)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "layer": args.layer,
        "fgsm_target_dx": target,  # key kept for E1 consumers; = target_dx
        "target_dx": target,
        "target_label": args.target_label,
        "target_dir": str(args.fgsm_dir),
        "dx_bounds": {k: list(v) for k, v in bounds.items()},
        "fixed_overrides": fixed_over,
        "n_calib_images": n,
        "tol": args.tol,
        "families": {},
    }

    print(f"\n{'family':<20}{'param':<10}{'value':>12}{'dx':>9}{'ratio':>8}  within", flush=True)
    for ptype in args.types:
        spec = SEARCH[ptype]
        pname = spec["param"]
        fixed = {**spec["fixed"], **fixed_over.get(ptype, {})}
        lo, hi = bounds[ptype]

        def dx_fn(v):
            return measure_displacement(clean, ptype, {**fixed, pname: v}, forward_fn)

        knob, dx = bisect(dx_fn, lo, hi, target, spec["increasing"], spec["is_int"])
        ratio = dx / target
        within = abs(ratio - 1.0) <= args.tol
        vstr = f"{knob}" if spec["is_int"] else f"{knob:.6g}"
        print(f"{ptype:<20}{pname:<10}{vstr:>12}{dx:>9.4f}{ratio:>8.2f}  {within}", flush=True)

        cfg_lines = [f"  {pname}: {knob}"] + [f"  {k}: {v}" for k, v in fixed.items()]
        out = args.out_dir / f"benign_{ptype}_{args.suffix}.yaml"
        out.write_text(
            f"# Calibrated to match {args.target_label} ACTIVATION displacement "
            f"‖Δx‖≈{target:.3f} @ {args.layer} (realized {dx:.3f}, ratio {ratio:.2f}). "
            f"Auto-generated by experiments/2026-07-22_h2-matched-dx/calibrate_dx.py.\n"
            f"name: benign\n"
            f"perturbation_type: {ptype}\n"
            f"perturbation_cfg:\n" + "\n".join(cfg_lines) + "\n"
        )
        report["families"][ptype] = {
            "param": pname, "value": knob, "realized_dx": dx,
            "ratio_to_target": ratio, "within_tol": within, "config": str(out),
        }

    report["all_within_tol"] = all(v["within_tol"] for v in report["families"].values())
    args.report.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.report}  (all_within_tol={report['all_within_tol']})", flush=True)


if __name__ == "__main__":
    main()
