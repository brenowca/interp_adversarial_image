"""Evaluate top-1 accuracy of the (head-loaded) ViT-B/16 on CIFAR-10 test.

Used by Phase 0.3 (PLAN.md T0.3) to sanity-check that the linear probe
checkpoint loads correctly and the model matches the reported val accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adv_interp.config import load_config
from adv_interp.data.datamodules import get_dataloaders
from adv_interp.models.vision_models import load_model
from adv_interp.utils.logging import setup_logger


@torch.no_grad()
def _eval_loop(model, loader: DataLoader, device: torch.device, max_batches: int | None) -> tuple[int, int]:
    model.eval()
    correct, total = 0, 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.numel())
    return correct, total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate clean top-1 accuracy on CIFAR-10 test"
    )
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument(
        "--model-config", dest="model_config", required=False, help="Model config path"
    )
    parser.add_argument(
        "--max-batches", type=int, default=None,
        help="Limit number of batches for a quick check.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to write a JSON with {clean_accuracy: ...}.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, model=args.model_config)

    log_dir = Path(args.output).parent if args.output else Path("outputs/checkpoints")
    logger = setup_logger(log_dir, "evaluate_clean_accuracy")

    _, val_loader = get_dataloaders(cfg)
    model = load_model(cfg.model)
    device = next(model.parameters()).device
    logger.info("Evaluating on device=%s | batches=%s", device, args.max_batches)

    correct, total = _eval_loop(model, val_loader, device, args.max_batches)
    accuracy = correct / max(total, 1)
    print(f"clean_accuracy: {accuracy:.4f}")
    logger.info(
        "Clean accuracy (top-1) = %.4f (%d / %d)", accuracy, correct, total,
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump({
                "clean_accuracy": accuracy,
                "correct": correct,
                "total": total,
                "max_batches": args.max_batches,
            }, f, indent=2)


if __name__ == "__main__":
    main()
