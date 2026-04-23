"""Compute attack success rate (ASR) by classifying saved clean + attacked images.

ASR = (accuracy on clean - accuracy on attacked) / accuracy on clean,
     = fraction of originally-correct examples the attack flipped.

Used by the Fase 2 magnitude sweep (PLAN.md T2.2): every FGSM ε run needs an
ASR so the detector AUC can be contextualized. AUC = 0.99 with ASR = 0 means
the "attack" isn't an attack — the detector is flagging something other than
a semantically successful perturbation.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Tuple

import torch

from adv_interp.config import load_config
from adv_interp.models.vision_models import load_model


@torch.no_grad()
def _accuracy_on_batches(model, pattern: str, device: torch.device) -> Tuple[float, int]:
    files = sorted(glob.glob(pattern))
    if not files:
        return float("nan"), 0
    correct = total = 0
    for f in files:
        batch = torch.load(f, map_location="cpu", weights_only=False)
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1), total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute attack success rate from saved attack batches."
    )
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument("--model-config", dest="model_config", required=True)
    parser.add_argument(
        "--attacks-dir",
        required=True,
        help="Run directory with attacks/{clean,fgsm,...}/batch_*.pt.",
    )
    parser.add_argument(
        "--attack-name",
        default="fgsm",
        help="Subdirectory name under attacks/ that holds attacked batches.",
    )
    parser.add_argument(
        "--clean-name",
        default="clean",
        help="Subdirectory name under attacks/ that holds clean batches.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON path.")
    args = parser.parse_args()

    cfg = load_config(args.config, model=args.model_config)
    model = load_model(cfg.model)
    model.eval()
    device = next(model.parameters()).device

    attacks_root = Path(args.attacks_dir)
    clean_acc, n_clean = _accuracy_on_batches(
        model, str(attacks_root / args.clean_name / "batch_*.pt"), device
    )
    attack_acc, n_attack = _accuracy_on_batches(
        model, str(attacks_root / args.attack_name / "batch_*.pt"), device
    )

    # Standard ASR definition: fraction of originally-correct examples the attack flipped.
    # Approximation without per-sample bookkeeping: (clean_acc - attack_acc) / clean_acc.
    # Clamped to [0, 1] since numerics can occasionally produce tiny negatives.
    if clean_acc > 0:
        asr = max(0.0, min(1.0, (clean_acc - attack_acc) / clean_acc))
    else:
        asr = float("nan")

    result = {
        "attacks_dir": str(attacks_root),
        "clean_name": args.clean_name,
        "attack_name": args.attack_name,
        "clean_accuracy": clean_acc,
        "attack_accuracy": attack_acc,
        "attack_success_rate": asr,
        "n_clean": n_clean,
        "n_attack": n_attack,
    }
    print(json.dumps(result, indent=2))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
