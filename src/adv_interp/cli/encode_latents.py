"""Encode activations through a pretrained SAE, producing latents dir compatible
with `train_detector` / `evaluate_detector`.

Used by Fase 3 (cross-validation, PLAN.md §3.1): after generating benign
perturbations and collecting their activations, we need to project them through
the SAE that was trained on clean-only activations (Fase 1), without retraining.
`train_sae --save-latents` trains a fresh SAE per run — that's wrong semantically
for cross-eval, which must reuse the Fase 1 SAE unchanged.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import List

import torch

from adv_interp.sae.autoencoder import SparseAutoencoder
from adv_interp.utils.logging import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Encode saved activations via a pretrained SAE, writing latents per "
            "parent directory (clean/, benign_X/) to mirror the train_sae output layout."
        )
    )
    parser.add_argument(
        "--activations-dir",
        required=True,
        help="Directory with activations/{clean,attack}/batch_*.pt layout.",
    )
    parser.add_argument(
        "--sae",
        required=True,
        help="Path to a trained SAE state_dict (e.g. outputs/runs/sae_fase1_v2/sae/sae.pt).",
    )
    parser.add_argument("--output", required=True, help="Output directory for latents/.")
    parser.add_argument(
        "--latent-pool",
        choices=["mean", "max"],
        default="mean",
        help="Pooling over token dimension when latent is 3D.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="'cuda' or 'cpu'. Defaults to cuda if available.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir, "encode_latents")

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Load SAE weights — discover input/latent dims from state_dict.
    sd = torch.load(args.sae, map_location="cpu", weights_only=False)
    enc_w = sd["encoder.weight"]
    input_dim = int(enc_w.shape[1])
    latent_dim = int(enc_w.shape[0])
    sae = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    sae.load_state_dict(sd)
    sae.eval().to(device)
    logger.info(
        "Loaded SAE from %s (input_dim=%d latent_dim=%d) on %s",
        args.sae, input_dim, latent_dim, device,
    )

    latents_out = out_dir / "latents"
    latents_out.mkdir(parents=True, exist_ok=True)

    act_root = Path(args.activations_dir)
    parents = sorted([p for p in act_root.iterdir() if p.is_dir()])
    if not parents:
        raise RuntimeError(f"No parent directories under {act_root}")

    for parent in parents:
        files = sorted(parent.glob("batch_*.pt"))
        if not files:
            continue
        logger.info("Encoding %s (%d files)", parent.name, len(files))
        dest = latents_out / parent.name
        dest.mkdir(parents=True, exist_ok=True)
        all_lat: List[torch.Tensor] = []
        all_lbl: List[torch.Tensor] = []
        with torch.no_grad():
            for idx, f in enumerate(files):
                batch = torch.load(f, map_location="cpu", weights_only=False)
                # Pick the first tensor that looks like activations (ndim>=2, not labels).
                act_tensor = None
                for k, v in batch.items():
                    if k == "labels":
                        continue
                    if hasattr(v, "ndim") and v.ndim >= 2:
                        act_tensor = v
                        break
                if act_tensor is None:
                    logger.warning("No activation tensor in %s, skipping", f)
                    continue
                acts = act_tensor.to(device)
                _, latent = sae(acts, return_latent=True)
                if latent.dim() == 3:
                    if args.latent_pool == "max":
                        latent = latent.max(dim=1).values
                    else:
                        latent = latent.mean(dim=1)
                latent_cpu = latent.cpu()
                payload = {"latents": latent_cpu}
                lbl = batch.get("labels")
                if lbl is not None:
                    payload["labels"] = lbl
                    all_lbl.append(lbl)
                torch.save(payload, dest / f"batch_{idx}.pt")
                all_lat.append(latent_cpu)
        if all_lat:
            agg = {"latents": torch.cat(all_lat, dim=0)}
            if all_lbl:
                agg["labels"] = torch.cat(all_lbl, dim=0)
            torch.save(agg, dest / "latents_all.pt")

    logger.info("Wrote latents to %s", latents_out)


if __name__ == "__main__":
    main()
