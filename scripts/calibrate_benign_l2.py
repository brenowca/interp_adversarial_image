"""Calibrate benign-perturbation parameters to a target per-image L2.

The 4 benign families (gaussian_noise/blur, jpeg_compression, random_dropout) ship
calibrated to L2≈20.5 in normalized space — matched to FGSM ε=0.012. For the
non-saturated H2-v2 regime (FGSM ε=0.004, L2≈6.85) the benigns must be re-matched
to the *smaller* norm, otherwise the matched-L2 control (ANALYSIS_SPEC R-C1) fails.

This solves, per family, the controlling parameter that lands the measured L2 within
tolerance of the target, replicating the EXACT generate_attacks path
(`apply_benign_perturbation(_unnormalize(x))` in [0,1] → `_renormalize` → save) on
the already-saved clean batches of an existing run. CPU-only; no model, no GPU.

Usage:
  python scripts/calibrate_benign_l2.py \
      --clean-dir experiments/2026-06-23_corrected-rerun/outputs/h1_sweep/0004/attacks/attacks/clean \
      --target-l2 6.85 --tol 0.10 \
      --out-dir config/attack --suffix l2_0004
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Callable

import torch

from adv_interp.attacks.benign_perturbations import apply_benign_perturbation
from adv_interp.cli.generate_attacks import _renormalize, _unnormalize

SEED = 42

# Per-family search spec: param name, (lo, hi) knob bounds, whether L2 increases
# with the knob, whether the knob is integer, and the fixed extra cfg.
SEARCH = {
    "gaussian_noise": dict(param="sigma", lo=1e-4, hi=0.05, increasing=True, is_int=False, fixed={}),
    "gaussian_blur": dict(param="sigma", lo=0.05, hi=3.0, increasing=True, is_int=False,
                          fixed={"kernel_size": 11}),
    "jpeg_compression": dict(param="quality", lo=30, hi=98, increasing=False, is_int=True, fixed={}),
    "random_dropout": dict(param="p", lo=0.0, hi=5e-4, increasing=True, is_int=False, fixed={}),
}


def load_clean(clean_dir: Path, max_batches: int = 0) -> list[torch.Tensor]:
    files = sorted(glob.glob(str(clean_dir / "batch_*.pt")))
    if not files:
        raise SystemExit(f"No batch_*.pt under {clean_dir}")
    if max_batches > 0:
        files = files[:max_batches]  # L2 mean is stable on a subset; speeds slow blur/jpeg
    return [torch.load(f, weights_only=False, map_location="cpu")["images"].float() for f in files]


def measure_l2(clean: list[torch.Tensor], ptype: str, cfg: dict) -> float:
    """Mean per-image L2 (normalized space) of the benign perturbation, replicating
    the generate_attacks transform exactly. Seeded so stochastic families are
    deterministic across bisection steps."""
    torch.manual_seed(SEED)
    l2s = []
    for x in clean:
        pert01 = apply_benign_perturbation(_unnormalize(x), ptype, cfg)
        pert_norm = _renormalize(pert01)
        l2s.append((pert_norm - x).flatten(1).norm(dim=1))
    return torch.cat(l2s).mean().item()


def measure_displacement(clean: list[torch.Tensor], ptype: str, cfg: dict, forward_fn) -> float:
    """Mean per-image ACTIVATION displacement ‖Δx‖ of the benign perturbation.

    ``forward_fn`` maps a normalized image batch → activation ``(B, T, D)`` at the probed
    layer (e.g. the model + a hook). ‖Δx‖ = ‖mean_T(act_pert) − mean_T(act_clean)‖₂ per image,
    averaged. Same generate_attacks transform as ``measure_l2`` (unnormalize → perturb →
    renormalize), just measured after the forward instead of in input space. With an identity
    forward it reduces to ``measure_l2``. Seeded for stochastic families.
    """
    torch.manual_seed(SEED)
    dxs = []
    for x in clean:
        act_clean = forward_fn(x)
        pert_norm = _renormalize(apply_benign_perturbation(_unnormalize(x), ptype, cfg))
        act_pert = forward_fn(pert_norm)
        dxs.append((act_pert.mean(1) - act_clean.mean(1)).flatten(1).norm(dim=1))
    return torch.cat(dxs).mean().item()


def bisect(l2_fn: Callable[[float], float], lo: float, hi: float, target: float,
           increasing: bool, is_int: bool, max_iter: int = 40, tol_rel: float = 1e-3):
    """Bisect the knob so l2_fn(knob) ≈ target. `increasing`: L2 rises with the knob."""
    def f(k):
        return l2_fn(int(round(k)) if is_int else k)

    best = None
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        val = f(mid)
        if best is None or abs(val - target) < abs(best[1] - target):
            best = (mid, val)
        if abs(val - target) / target < tol_rel:
            break
        # If L2 too high, move toward the side that lowers it.
        too_high = val > target
        if too_high == increasing:
            hi = mid
        else:
            lo = mid
        if is_int and abs(hi - lo) < 1:
            break
    knob = int(round(best[0])) if is_int else best[0]
    return knob, best[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-dir", required=True, type=Path)
    ap.add_argument("--target-l2", required=True, type=float)
    ap.add_argument("--tol", default=0.10, type=float, help="Reported ±tol band (R-C1 uses ±0.20).")
    ap.add_argument("--out-dir", default=Path("config/attack"), type=Path)
    ap.add_argument("--suffix", required=True, help="e.g. l2_0004 -> benign_<type>_<suffix>.yaml")
    ap.add_argument("--types", nargs="*", default=list(SEARCH))
    ap.add_argument("--max-batches", type=int, default=0,
                    help="Limit clean batches loaded (0=all); L2 mean is stable on a subset.")
    args = ap.parse_args()

    clean = load_clean(args.clean_dir, args.max_batches)
    n = sum(b.shape[0] for b in clean)
    print(f"clean: {len(clean)} batches, {n} images, from {args.clean_dir}")
    print(f"target L2 = {args.target_l2:.3f}  (report band ±{int(args.tol*100)}%)\n")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'family':<20}{'param':<10}{'value':>12}{'L2':>9}{'ratio':>8}  within")
    for ptype in args.types:
        spec = SEARCH[ptype]
        pname, fixed = spec["param"], spec["fixed"]

        def l2_fn(v):
            return measure_l2(clean, ptype, {**fixed, pname: v})

        knob, l2 = bisect(l2_fn, spec["lo"], spec["hi"], args.target_l2,
                          spec["increasing"], spec["is_int"])
        ratio = l2 / args.target_l2
        within = abs(ratio - 1.0) <= args.tol
        vstr = f"{knob}" if spec["is_int"] else f"{knob:.6g}"
        print(f"{ptype:<20}{pname:<10}{vstr:>12}{l2:>9.2f}{ratio:>8.2f}  {within}")

        cfg_lines = [f"  {pname}: {knob}"] + [f"  {k}: {v}" for k, v in fixed.items()]
        out = args.out_dir / f"benign_{ptype}_{args.suffix}.yaml"
        out.write_text(
            f"# Calibrated for L2≈{l2:.2f}/image in normalized space "
            f"(suffix {args.suffix}). Auto-generated by scripts/calibrate_benign_l2.py.\n"
            f"name: benign\n"
            f"perturbation_type: {ptype}\n"
            f"perturbation_cfg:\n" + "\n".join(cfg_lines) + "\n"
        )
        print(f"{'':<20}-> wrote {out}")


if __name__ == "__main__":
    main()
