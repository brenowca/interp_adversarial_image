from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from adv_interp.config import load_config
from adv_interp.sae.autoencoder import SparseAutoencoder, TopKSparseAutoencoder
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
    parser.add_argument(
        "--train-on",
        choices=["clean_only", "all"],
        default="clean_only",
        help=(
            "Which activation sources the SAE is trained on. 'clean_only' (default) "
            "trains only on parents whose name matches --clean-substrings; latents are "
            "still encoded for every parent. 'all' reproduces the legacy mixed-training "
            "behavior and is only for ablation. See DESIGN_CHOICES.md D2."
        ),
    )
    parser.add_argument(
        "--clean-substrings",
        nargs="+",
        default=["clean"],
        help="Parent-directory name substrings that identify clean activations.",
    )
    parser.add_argument(
        "--sparsity-coeff",
        type=float,
        default=None,
        help=(
            "Override L1 sparsity coefficient from the SAE config. Useful for "
            "tuning L0 without editing config files."
        ),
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

    # Pick which parents contribute to SAE training. In clean_only mode, the SAE
    # never sees attacks during its own fit — the logistic detector later sees
    # attack latents produced by a frozen, attack-blind encoder. See DESIGN_CHOICES D2.
    def _is_clean(parent: Path) -> bool:
        return any(sub in parent.name for sub in args.clean_substrings)

    all_parents_sorted = sorted(tensors_by_parent)
    if args.train_on == "clean_only":
        training_parents = [p for p in all_parents_sorted if _is_clean(p)]
        excluded = [p for p in all_parents_sorted if not _is_clean(p)]
        if not training_parents:
            raise RuntimeError(
                f"--train-on clean_only but no parent name matched substrings "
                f"{args.clean_substrings}. Parents found: {[p.name for p in all_parents_sorted]}"
            )
    else:
        training_parents = all_parents_sorted
        excluded = []

    # Explicit single log line for audit (Fase 1 T1.1): SAE sees only clean sources.
    logger.info(
        "Training SAE on activations from %s (mode=%s). Excluded parents: %s",
        [p.name for p in training_parents],
        args.train_on,
        [p.name for p in excluded],
    )

    # Merge training activations only.
    all_tensors: List[torch.Tensor] = []
    all_labels_list: List[torch.Tensor] = []
    for parent in training_parents:
        all_tensors.extend(tensors_by_parent[parent])
        parent_labels = labels_by_parent[parent]
        if parent_labels and all(lbl is not None for lbl in parent_labels):
            all_labels_list.extend(parent_labels)

    activations = torch.cat(all_tensors, dim=0)
    labels_tensor = torch.cat(all_labels_list, dim=0) if all_labels_list else None

    input_dim = activations.shape[-1]
    sae_cfg = getattr(cfg, "sae", cfg)
    latent_dim = getattr(sae_cfg, "latent_dim", 256)
    sae_type = getattr(sae_cfg, "type", "vanilla").lower()
    if sae_type == "topk":
        k = int(getattr(sae_cfg, "k", max(1, latent_dim // 8)))
        sae = TopKSparseAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            k=k,
        )
        logger.info(
            "SAE config: input_dim=%d latent_dim=%d type=topk k=%d",
            input_dim, latent_dim, k,
        )
    else:
        effective_sparsity = (
            args.sparsity_coeff
            if args.sparsity_coeff is not None
            else getattr(sae_cfg, "sparsity_coeff", 1e-3)
        )
        sae = SparseAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            sparsity_coeff=effective_sparsity,
        )
        logger.info(
            "SAE config: input_dim=%d latent_dim=%d type=vanilla sparsity_coeff=%g (source=%s)",
            input_dim, latent_dim, effective_sparsity,
            "cli" if args.sparsity_coeff is not None else "config",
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

    # SAE health report (Fase 1 T1.3). Computed on the same training activations
    # since we only care about capacity/sparsity of the learned code, not
    # generalization; an overcomplete SAE that fails health here is a clear signal.
    sae.eval()
    with torch.no_grad():
        sample = activations
        if sample.dim() == 3:
            sample = sample.reshape(-1, sample.shape[-1])
        # Use up to 50k vectors for the health pass to bound memory.
        if sample.shape[0] > 50_000:
            idx = torch.randperm(sample.shape[0])[:50_000]
            sample = sample[idx]
        sample = sample.to(trainer.device)
        recon, latent = sae(sample, return_latent=True)
        recon_mse = float(((recon - sample) ** 2).mean().item())
        identity_baseline_mse = float(sample.var(dim=0, unbiased=False).mean().item())
        recon_fve = float(1.0 - recon_mse / max(identity_baseline_mse, 1e-12))
        # L0 = average number of latent dims with |activation| > eps per sample.
        active_mask = latent.abs() > 1e-6
        l0_mean = float(active_mask.float().sum(dim=1).mean().item())
        # Dead features = latents that never activate across the sample.
        dead_mask = ~active_mask.any(dim=0)
        dead_fraction = float(dead_mask.float().mean().item())

    health = {
        "reconstruction_mse": recon_mse,
        "identity_baseline_mse": identity_baseline_mse,
        "reconstruction_fve": recon_fve,
        "L0_mean": l0_mean,
        "dead_feature_fraction": dead_fraction,
        "latent_dim": latent.shape[-1],
        "input_dim": sample.shape[-1],
        "n_samples_evaluated": int(sample.shape[0]),
        "train_mode": args.train_on,
        "training_parents": [p.name for p in training_parents],
    }
    with (dest / "sae_health.json").open("w", encoding="utf-8") as f:
        json.dump(health, f, indent=2)
    logger.info(
        "SAE health: recon_mse=%.4g baseline=%.4g FVE=%.3f L0=%.1f dead=%.1f%%",
        recon_mse,
        identity_baseline_mse,
        recon_fve,
        l0_mean,
        100 * dead_fraction,
    )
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
