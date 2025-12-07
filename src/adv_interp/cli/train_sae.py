from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from adv_interp.config import load_config
from adv_interp.sae.autoencoder import SparseAutoencoder
from adv_interp.sae.trainer import SAETrainer
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


def _load_activation_tensors(
    activations_dir: Path, logger=None
) -> Tuple[Dict[Path, List[torch.Tensor]], Dict[Path, List[torch.Tensor | None]]]:
    """
    Load activation tensors (and optional labels) from .pt files contained in a directory or nested subdirectories.

    Supports a structure like:
      activations_dir/
        clean/batch_0.pt
        fgsm/batch_0.pt
        stego/batch_0.pt
    """
    tensors: Dict[Path, List[torch.Tensor]] = {}
    labels: Dict[Path, List[torch.Tensor | None]] = {}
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
        tensors[parent] = []
        labels[parent] = []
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
            tensors[parent].append(act_tensor)
            labels[parent].append(data.get("labels"))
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

    tensors_by_parent, labels_by_parent = _load_activation_tensors(
        Path(args.activations_dir), logger=logger
    )
    if not tensors_by_parent:
        raise RuntimeError("No activations found.")

    # Merge all activations for training.
    all_tensors: List[torch.Tensor] = []
    all_labels_list: List[torch.Tensor] = []
    for parent in sorted(tensors_by_parent):
        all_tensors.extend(tensors_by_parent[parent])
        parent_labels = labels_by_parent[parent]
        if parent_labels and all(lbl is not None for lbl in parent_labels):
            all_labels_list.extend(parent_labels)

    activations = torch.cat(all_tensors, dim=0)
    labels_tensor = torch.cat(all_labels_list, dim=0) if all_labels_list else None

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
            # Save latents per parent folder to preserve clean/attack separation.
            for parent in sorted(tensors_by_parent):
                parent_latents_dir = latents_out / parent.name
                parent_latents_dir.mkdir(parents=True, exist_ok=True)
                parent_tensors = tensors_by_parent[parent]
                parent_labels = labels_by_parent[parent]
                parent_ds: List[torch.Tensor] = []
                parent_lbls: List[torch.Tensor] = []
                for idx, acts in enumerate(parent_tensors):
                    acts = acts.to(trainer.device)
                    _, latent = sae(acts, return_latent=True)
                    if latent.dim() == 3:
                        if args.latent_pool == "max":
                            latent = latent.max(dim=1).values
                        else:
                            latent = latent.mean(dim=1)
                    latent_cpu = latent.cpu()
                    payload = {"latents": latent_cpu}
                    if parent_labels and parent_labels[idx] is not None:
                        payload["labels"] = parent_labels[idx]
                        parent_lbls.append(parent_labels[idx])
                    torch.save(payload, parent_latents_dir / f"batch_{idx}.pt")
                    parent_ds.append(latent_cpu)
                if parent_ds:
                    agg = {"latents": torch.cat(parent_ds, dim=0)}
                    if parent_lbls:
                        agg["labels"] = torch.cat(parent_lbls, dim=0)
                    torch.save(agg, parent_latents_dir / "latents_all.pt")
                    all_latents.append(agg["latents"])
                    if "labels" in agg:
                        all_labels.append(agg["labels"])

        # Also save merged latents for convenience.
        if all_latents:
            merged = {"latents": torch.cat(all_latents, dim=0)}
            if all_labels:
                merged["labels"] = torch.cat(all_labels, dim=0)
            torch.save(merged, latents_out / "latents_all.pt")
        logger.info("Saved latents to %s", latents_out)


if __name__ == "__main__":
    main()
