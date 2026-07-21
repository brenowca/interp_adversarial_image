"""Compute per-image activation-space displacement ‖Δx‖ for one family.

Reads two activation dirs of layer-keyed ``batch_*.pt`` files (as written by
``collect_activations`` / the residual-decomp pipeline): a clean dir and a
perturbed-family dir, paired row-for-row by source image. For a target layer it
selects the matching activation key (``pick_layer_key`` pattern), mean-pools over
tokens, and measures the paired displacement via
``analysis.displacement.mean_pool_displacement``.

Output CSV columns: ``source_idx, family, eps, layer, dx_norm, x_clean_norm``.

Usage:
  python -m adv_interp.cli.compute_displacement \
      --clean-dir  .../activations/clean \
      --pert-dir   .../activations/fgsm \
      --family fgsm --eps 0.004 --layer mlp_10 \
      --output .../outputs/displacement_fgsm_mlp10.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from adv_interp.analysis.displacement import mean_pool_displacement


def pick_layer_key(d: dict, layer_name: str) -> str:
    """Select the activation key matching the layer (handles multi-key files).

    Mirrors experiments/2026-06-30_decomp-eps0004/residual_decomposition.py.
    ``layer_name`` like ``mlp_10`` matches substring ``encoder_layer_10.``.
    """
    num = layer_name.split("_")[-1]
    want = f"encoder_layer_{num}."
    keys = [k for k in d if k != "labels"]
    matches = [k for k in keys if want in k]
    if len(matches) == 1:
        return matches[0]
    if len(keys) == 1:
        return keys[0]
    if matches:
        return matches[0]
    raise KeyError(f"No activation key for {layer_name} in {list(d)}")


def load_source_activations(src_dir: Path, layer_name: str) -> torch.Tensor:
    """Load + concat all batch_*.pt from a source dir as (N, T, D)."""
    files = sorted(f for f in src_dir.glob("*.pt") if f.name != "latents_all.pt")
    if not files:
        raise RuntimeError(f"No .pt activations in {src_dir}")
    chunks = []
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=False)
        key = pick_layer_key(data, layer_name)
        chunks.append(data[key].float())
    return torch.cat(chunks, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-image ‖Δx‖ displacement (clean vs family)")
    ap.add_argument("--clean-dir", required=True, help="Dir of clean batch_*.pt activations.")
    ap.add_argument("--pert-dir", required=True, help="Dir of perturbed-family batch_*.pt activations.")
    ap.add_argument("--layer", required=True, help="Target layer, e.g. mlp_10.")
    ap.add_argument("--family", required=True, help="Family label for the CSV, e.g. fgsm.")
    ap.add_argument("--eps", default="", help="Attack epsilon (recorded in the CSV).")
    ap.add_argument("--output", required=True, help="Output CSV path.")
    args = ap.parse_args()

    clean = load_source_activations(Path(args.clean_dir), args.layer)
    pert = load_source_activations(Path(args.pert_dir), args.layer)
    if clean.shape[0] != pert.shape[0]:
        raise RuntimeError(
            f"clean/pert not paired: n_clean={clean.shape[0]} n_pert={pert.shape[0]} "
            f"(displacement requires row-for-row source pairing)"
        )

    out = mean_pool_displacement(clean, pert)
    dx_norm = out["dx_norm"]
    x_clean_norm = out["x_clean_norm"]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_idx", "family", "eps", "layer", "dx_norm", "x_clean_norm"])
        for i in range(len(dx_norm)):
            w.writerow([i, args.family, args.eps, args.layer,
                        float(dx_norm[i]), float(x_clean_norm[i])])
    print(f"wrote {out_path} ({len(dx_norm)} rows, family={args.family} layer={args.layer})")


if __name__ == "__main__":
    main()
