from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader, TensorDataset

from adv_interp.config import load_config
from adv_interp.sae.autoencoder import SparseAutoencoder
from adv_interp.sae.trainer import SAETrainer
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


def _load_activation_tensors(
    activations_dir: Path, logger=None
) -> tuple[List[torch.Tensor], List[torch.Tensor | None]]:
    """
    Load activation tensors (and optional labels) from .pt files contained in a directory or nested subdirectories.

    Supports a structure like:
      activations_dir/
        clean/batch_0.pt
        fgsm/batch_0.pt
        stego/batch_0.pt
    """
    tensors: List[torch.Tensor] = []
    labels: List[torch.Tensor | None] = []
    files = sorted(activations_dir.rglob("*.pt"))
    if not files:
        return tensors, labels

    parents = {}
    for f in files:
        parents.setdefault(f.parent, []).append(f)

    if any(parent != activations_dir for parent in parents) and logger:
        logger.warning(
            "Detected nested activation folders; aggregating activations from %d subdirectories.",
            len(parents),
        )

    for parent, parent_files in sorted(parents.items()):
        if logger:
            logger.info(
                "Loading activations from %s (%d files)", parent, len(parent_files)
            )
        for pt_file in sorted(parent_files):
            data = torch.load(pt_file, map_location="cpu")
            if not isinstance(data, dict) or not data:
                if logger:
                    logger.warning("Skipping %s: no activation tensors found", pt_file)
                continue
            # pick first tensor-like entry that is not labels
            act_tensor = None
            for k, v in data.items():
                if k == "labels":
                    continue
                act_tensor = v
                break
            if act_tensor is None:
                if logger:
                    logger.warning(
                        "Skipping %s: no activation tensors found (only labels present?)",
                        pt_file,
                    )
                continue
            tensors.append(act_tensor)
            labels.append(data.get("labels"))
    return tensors, labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train sparse autoencoders on activations"
    )
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument(
        "--sae-config", dest="sae_config", required=False, help="SAE config path"
    )
    parser.add_argument(
        "--activations-dir", required=True, help="Directory with saved activations"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Optional output directory"
    )
    parser.add_argument(
        "--save-latents",
        action="store_true",
        help="Save latents encoded from activations after training",
    )
    parser.add_argument(
        "--latent-pool",
        choices=["mean", "max"],
        default="mean",
        help="Pooling over token dimension when saving latents if they are 3D.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, sae=args.sae_config)
    run_dir = (
        Path(args.output)
        if args.output
        else create_run_dir(getattr(cfg, "output_root", "outputs/runs"), prefix="sae")
    )
    logger = setup_logger(run_dir, "train_sae")

    tensors, labels = _load_activation_tensors(
        Path(args.activations_dir), logger=logger
    )
    if not tensors:
        raise RuntimeError("No activations found.")

    activations = torch.cat(tensors, dim=0)
    labels_tensor = None
    if labels and all(lbl is not None for lbl in labels):
        labels_tensor = torch.cat([lbl for lbl in labels if lbl is not None], dim=0)
    input_dim = activations.shape[-1]
    sae_cfg = getattr(cfg, "sae", cfg)
    sae = SparseAutoencoder(
        input_dim=input_dim,
        latent_dim=getattr(sae_cfg, "latent_dim", 256),
        sparsity_coeff=getattr(sae_cfg, "sparsity_coeff", 1e-3),
    )

    if labels_tensor is not None:
        dataset = TensorDataset(activations, labels_tensor)
    else:
        dataset = TensorDataset(activations)
    loader = DataLoader(
        dataset, batch_size=getattr(sae_cfg, "batch_size", 256), shuffle=True
    )

    trainer = SAETrainer(sae, sae_cfg, logger=logger)
    metrics = trainer.fit(loader)

    dest = run_dir / "sae"
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(sae.state_dict(), dest / "sae.pt")
    if metrics:
        import yaml

        with (dest / "metrics.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(metrics, f)
    logger.info("Saved SAE to %s", dest)

    if args.save_latents:
        sae.eval()
        latents_out = run_dir / "latents"
        latents_out.mkdir(parents=True, exist_ok=True)
        all_latents: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        with torch.no_grad():
            for idx, batch in enumerate(loader):
                if labels_tensor is not None:
                    acts, lbls = batch
                else:
                    acts = batch[0]
                    lbls = None
                acts = acts.to(trainer.device)
                _, latent = sae(acts, return_latent=True)
                if latent.dim() == 3:
                    if args.latent_pool == "max":
                        latent = latent.max(dim=1).values
                    else:
                        latent = latent.mean(dim=1)
                latent_cpu = latent.cpu()
                all_latents.append(latent_cpu)
                batch_payload = {"latents": latent_cpu}
                if lbls is not None:
                    batch_payload["labels"] = lbls
                    all_labels.append(lbls)
                torch.save(batch_payload, latents_out / f"batch_{idx}.pt")
        if all_latents:
            agg = {"latents": torch.cat(all_latents, dim=0)}
            if all_labels:
                agg["labels"] = torch.cat(all_labels, dim=0)
            torch.save(agg, latents_out / "latents_all.pt")
        logger.info("Saved latents to %s", latents_out)


if __name__ == "__main__":
    main()
