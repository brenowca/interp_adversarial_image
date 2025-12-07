from __future__ import annotations

import argparse
from typing import Iterable

from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model


def _print_layers(layer_names: Iterable[str]) -> None:
    for name in layer_names:
        print(name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List layer names for a configured model to help set target_layers."
    )
    parser.add_argument(
        "--model-config",
        required=True,
        help="Path to model YAML (e.g., config/model/vit_b16.yaml)",
    )
    parser.add_argument(
        "--contains",
        default=None,
        help="Optional substring to filter layer names (e.g., 'mlp' or 'resblocks').",
    )
    args = parser.parse_args()

    cfg = load_config(args.model_config)
    model = load_model(cfg)

    # Prefer named_modules() on the wrapped inner model when available.
    module_iter = (
        model.model.named_modules()
        if hasattr(model, "model")
        else model.named_modules()
    )
    names = []
    for name, _ in module_iter:
        if args.contains and args.contains not in name:
            continue
        if name == "":
            continue  # skip root
        names.append(name)

    if not names:
        print("No layers matched the given filter.")
        return

    print(f"Found {len(names)} layers:")
    _print_layers(names)


if __name__ == "__main__":
    main()
