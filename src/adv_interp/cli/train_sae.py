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


def _load_activation_tensors(activations_dir: Path) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []
    for pt_file in sorted(activations_dir.glob("*.pt")):
        data = torch.load(pt_file, map_location="cpu")
        tensors.append(next(iter(data.values())))
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sparse autoencoders on activations")
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument("--sae-config", dest="sae_config", required=False, help="SAE config path")
    parser.add_argument("--activations-dir", required=True, help="Directory with saved activations")
    parser.add_argument("--output", type=str, default=None, help="Optional output directory")
    args = parser.parse_args()

    cfg = load_config(args.config, args.sae_config)
    run_dir = Path(args.output) if args.output else create_run_dir(getattr(cfg, "output_root", "outputs/runs"), prefix="sae")
    logger = setup_logger(run_dir, "train_sae")

    tensors = _load_activation_tensors(Path(args.activations_dir))
    if not tensors:
        raise RuntimeError("No activations found.")

    activations = torch.cat(tensors, dim=0)
    input_dim = activations.shape[-1]
    sae_cfg = getattr(cfg, "sae", cfg)
    sae = SparseAutoencoder(input_dim=input_dim, latent_dim=getattr(sae_cfg, "latent_dim", 256), sparsity_coeff=getattr(sae_cfg, "sparsity_coeff", 1e-3))

    dataset = TensorDataset(activations)
    loader = DataLoader(dataset, batch_size=getattr(sae_cfg, "batch_size", 256), shuffle=True)

    trainer = SAETrainer(sae, sae_cfg, logger=logger)
    trainer.fit(loader)

    dest = run_dir / "sae"
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(sae.state_dict(), dest / "sae.pt")
    logger.info("Saved SAE to %s", dest)


if __name__ == "__main__":
    main()
