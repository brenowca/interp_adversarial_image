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

    cfg = load_config(args.config, model=args.model_config)
    run_dir = Path(args.output) if args.output else create_run_dir(getattr(cfg, "output_root", "outputs/runs"), prefix="activations")
    logger = setup_logger(run_dir, "collect_activations")

    model = load_model(cfg.model)
    layer_names = list(getattr(cfg.model, "target_layers", []) or [])
    if not layer_names:
        raise RuntimeError(
            "No target_layers configured. Set cfg.model.target_layers before collecting activations."
        )
    activations, handles = register_activation_hooks(model, layer_names)
    if not handles:
        raise RuntimeError(
            f"register_activation_hooks did not install any hook for layers {layer_names}. "
            "Check that the layer names match the model architecture (use adv_interp.cli.list_layers)."
        )
    if len(handles) != len(layer_names):
        logger.warning(
            "Only %d/%d target_layers matched the model; continuing with %d hooks.",
            len(handles), len(layer_names), len(handles),
        )
    logger.info("Registered %d hooks for layers: %s", len(handles), layer_names)

    attacks_root = Path(args.attacks_dir)
    for attack_variant in sorted([p for p in attacks_root.iterdir() if p.is_dir()]):
        logger.info("Processing attack variant: %s", attack_variant.name)
        dest_dir = run_dir / "activations" / attack_variant.name
        dest_dir.mkdir(parents=True, exist_ok=True)

        for batch_idx, batch in enumerate(_load_attack_batches(attack_variant)):
            images = batch["images"].to(next(model.parameters()).device)
            # Reset the shared activations dict so we never serialize stale tensors
            # from a previous batch if a hook failed to fire on this one.
            activations.clear()
            with torch.no_grad():
                _ = model(images)
            if not activations:
                raise RuntimeError(
                    f"No activations captured for batch {batch_idx} in {attack_variant.name}. "
                    f"Expected hooks for layers {layer_names} to populate the activations dict."
                )
            # Sanity: every captured tensor must be at least 2D (batch dim + features).
            for k, v in activations.items():
                if not hasattr(v, "ndim") or v.ndim < 2:
                    raise RuntimeError(
                        f"Activation for layer '{k}' has unexpected shape {getattr(v, 'shape', v)}."
                    )
            # Include labels to support downstream latent encoding for detectors.
            payload = {k: v.cpu() for k, v in activations.items()}
            if "labels" in batch:
                payload["labels"] = batch["labels"].cpu()
            out_path = dest_dir / f"batch_{batch_idx}.pt"
            torch.save(payload, out_path)
            logger.info(
                "Saved %s with keys=%s",
                out_path,
                {k: tuple(v.shape) if hasattr(v, "shape") else type(v).__name__ for k, v in payload.items()},
            )

    for handle in handles:
        handle.remove()
    logger.info("Saved activations to %s", run_dir)


if __name__ == "__main__":
    main()
