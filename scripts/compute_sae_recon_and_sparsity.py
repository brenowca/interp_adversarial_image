#!/usr/bin/env python
"""
Compute SAE reconstruction error and latent sparsity per layer/attack.

Examples:
python scripts/compute_sae_recon_and_sparsity.py \
  --run-dir outputs/runs/<run_id> \
  --attacks clean fgsm stego \
  --pooling mean \
  --batch-limit 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch

try:  # optional dependency
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None

from adv_interp.sae.autoencoder import SparseAutoencoder


def _infer_dims(state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
    """Infer (input_dim, latent_dim) from SAE state dict."""
    if "decoder.weight" in state_dict:
        input_dim, latent_dim = state_dict["decoder.weight"].shape
    elif "encoder.weight" in state_dict:
        latent_dim, input_dim = state_dict["encoder.weight"].shape
    else:
        raise ValueError("Cannot infer SAE dimensions; missing encoder/decoder weights.")
    return input_dim, latent_dim


def load_sae(sae_path: Path, device: torch.device) -> SparseAutoencoder:
    state = torch.load(sae_path, map_location=device)
    input_dim, latent_dim = _infer_dims(state)
    sae = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    sae.load_state_dict(state)
    sae.to(device)
    sae.eval()
    return sae


def discover_attacks(activations_dir: Path) -> List[str]:
    if not activations_dir.exists():
        return []
    return sorted([p.name for p in activations_dir.iterdir() if p.is_dir()])


def discover_layers(activations_dir: Path, attack: str) -> List[str]:
    attack_dir = activations_dir / attack
    for pt_file in sorted(attack_dir.glob("*.pt")):
        data = torch.load(pt_file, map_location="cpu")
        return [k for k in data.keys() if k != "labels"]
    return []


def pool_activations(tensor: torch.Tensor, pooling: str) -> torch.Tensor:
    if tensor.dim() == 3:
        if pooling == "max":
            tensor = tensor.max(dim=1).values
        elif pooling == "flatten":
            tensor = tensor.flatten(start_dim=1)
        else:  # mean
            tensor = tensor.mean(dim=1)
    elif tensor.dim() > 2:
        tensor = tensor.flatten(start_dim=1)
    return tensor


def iter_layer_batches(
    activations_dir: Path,
    attack: str,
    layer: str,
    pooling: str,
    batch_limit: Optional[int],
    device: torch.device,
) -> Iterable[torch.Tensor]:
    attack_dir = activations_dir / attack
    files = sorted(attack_dir.glob("*.pt"))
    if batch_limit:
        files = files[:batch_limit]
    for f in files:
        data = torch.load(f, map_location="cpu")
        if layer not in data:
            continue
        acts = pool_activations(data[layer], pooling)
        yield acts.to(device)


def summarize_tensor(t: torch.Tensor) -> Dict[str, float]:
    return {
        "mean": float(t.mean()),
        "median": float(t.median()),
        "std": float(t.std()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SAE recon error and sparsity per layer.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing activations/ and sae/sae.pt")
    parser.add_argument("--activations-dir", type=Path, default=None, help="Optional override for activations directory")
    parser.add_argument("--sae-path", type=Path, default=None, help="Optional override for SAE weights path")
    parser.add_argument("--attacks", nargs="*", default=None, help="Attack subfolders to process (default: auto-discover)")
    parser.add_argument("--pooling", choices=["mean", "max", "flatten"], default="mean", help="Pooling for token dimensions")
    parser.add_argument("--batch-limit", type=int, default=None, help="Limit number of batches per attack (for speed)")
    parser.add_argument("--device", default="cpu", help="Computation device, e.g., cpu or cuda")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save metrics (csv/json)")
    args = parser.parse_args()

    device = torch.device(args.device)
    activations_dir = args.activations_dir or (args.run_dir / "activations")
    sae_path = args.sae_path or (args.run_dir / "sae" / "sae.pt")

    if not sae_path.exists():
        raise FileNotFoundError(f"SAE weights not found: {sae_path}")
    sae = load_sae(sae_path, device)

    attacks = args.attacks or discover_attacks(activations_dir)
    if not attacks:
        raise RuntimeError(f"No attacks found under {activations_dir}")

    records: List[Dict[str, object]] = []

    with torch.no_grad():
        for attack in attacks:
            layers = discover_layers(activations_dir, attack)
            for layer in layers:
                recon_list: List[torch.Tensor] = []
                sparsity_l1: List[torch.Tensor] = []
                sparsity_frac_nz: List[torch.Tensor] = []
                for acts in iter_layer_batches(
                    activations_dir, attack, layer, args.pooling, args.batch_limit, device
                ):
                    recon, latent = sae(acts, return_latent=True)
                    mse = torch.mean((recon - acts) ** 2, dim=1)
                    recon_list.append(mse.cpu())
                    sparsity_l1.append(latent.abs().mean(dim=1).cpu())
                    sparsity_frac_nz.append((latent.abs() > 0).float().mean(dim=1).cpu())
                if not recon_list:
                    continue
                recon_all = torch.cat(recon_list)
                l1_all = torch.cat(sparsity_l1)
                frac_nz_all = torch.cat(sparsity_frac_nz)
                rec = {
                    "attack": attack,
                    "layer": layer,
                    "n_samples": int(recon_all.shape[0]),
                    "recon_mean": float(recon_all.mean()),
                    "recon_median": float(recon_all.median()),
                    "recon_std": float(recon_all.std()),
                    "latent_l1_mean": float(l1_all.mean()),
                    "latent_l1_median": float(l1_all.median()),
                    "latent_frac_nz_mean": float(frac_nz_all.mean()),
                    "latent_frac_nz_median": float(frac_nz_all.median()),
                }
                records.append(rec)

    if not records:
        raise RuntimeError("No metrics computed; check inputs and attack/layer names.")

    if pd is not None:
        df = pd.DataFrame.from_records(records)
        print(df)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.suffix.lower() == ".json":
                args.output.write_text(json.dumps(records, indent=2))
            else:
                df.to_csv(args.output, index=False)
                (args.output.with_suffix(".json")).write_text(json.dumps(records, indent=2))
    else:
        for rec in records:
            print(rec)


if __name__ == "__main__":
    main()
