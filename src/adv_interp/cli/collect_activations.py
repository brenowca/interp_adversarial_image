from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable

import torch

from adv_interp.config import load_config
from adv_interp.models.hooks import register_activation_hooks
from adv_interp.models.vision_models import load_model
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


def _load_attack_batches(attack_dir: Path) -> Iterable[Dict[str, torch.Tensor]]:
    for pt_file in sorted(attack_dir.glob("*.pt")):
        yield torch.load(pt_file, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect model activations for attack variants")
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument("--model-config", dest="model_config", required=False, help="Model config path")
    parser.add_argument("--attacks-dir", required=True, help="Directory with saved attack batches")
    parser.add_argument("--output", type=str, default=None, help="Optional output directory")
    args = parser.parse_args()

    cfg = load_config(args.config, args.model_config)
    run_dir = Path(args.output) if args.output else create_run_dir(getattr(cfg, "output_root", "outputs/runs"), prefix="activations")
    logger = setup_logger(run_dir, "collect_activations")

        model = load_model(cfg.model)
        layer_names = getattr(cfg.model, "target_layers", [])
        activations, handles = register_activation_hooks(model, layer_names)

    attacks_root = Path(args.attacks_dir)
    for attack_variant in sorted([p for p in attacks_root.iterdir() if p.is_dir()]):
        logger.info("Processing attack variant: %s", attack_variant.name)
        dest_dir = run_dir / "activations" / attack_variant.name
        dest_dir.mkdir(parents=True, exist_ok=True)

        for batch_idx, batch in enumerate(_load_attack_batches(attack_variant)):
                images = batch["images"].to(next(model.parameters()).device)
                with torch.no_grad():
                    _ = model(images)
                if not activations:
                    logger.warning("No activations captured for batch %s in %s. Check target_layers.", batch_idx, attack_variant.name)
                # Include labels to support downstream latent encoding for detectors.
                payload = {k: v.cpu() for k, v in activations.items()}
                if "labels" in batch:
                    payload["labels"] = batch["labels"].cpu()
                torch.save(payload, dest_dir / f"batch_{batch_idx}.pt")

    for handle in handles:
        handle.remove()
    logger.info("Saved activations to %s", run_dir)


if __name__ == "__main__":
    main()
