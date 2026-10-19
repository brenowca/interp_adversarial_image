from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from adv_interp.attacks.fgsm import fgsm_attack
from adv_interp.attacks.pgd import pgd_attack
from adv_interp.attacks.apgd import apgd_ce_attack
from adv_interp.attacks.carlini_wagner import cw_attack
from adv_interp.attacks.stego_text import embed_hidden_text
from adv_interp.attacks.benign_perturbations import apply_benign_perturbation
from adv_interp.config import load_config
from adv_interp.data.datamodules import get_dataloaders
from adv_interp.models.vision_models import load_model
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir
from adv_interp.utils.seed import set_seed


def _build_attackers(attack_cfg: Any):
    name = getattr(attack_cfg, "name", "").lower()
    if name == "fgsm":
        return [
            (
                "fgsm",
                lambda m, x, y: fgsm_attack(
                    m, x, y, epsilon=getattr(attack_cfg, "epsilon", 0.007)
                ),
            )
        ]
    if name == "pgd":
        return [
            (
                "pgd",
                lambda m, x, y: pgd_attack(
                    m,
                    x,
                    y,
                    epsilon=getattr(attack_cfg, "epsilon", 0.03),
                    steps=getattr(attack_cfg, "steps", 40),
                    step_size=getattr(attack_cfg, "step_size", 0.01),
                    random_start=getattr(attack_cfg, "random_start", True),
                ),
            )
        ]
    if name == "apgd":
        return [
            (
                "apgd",
                lambda m, x, y: apgd_ce_attack(
                    m,
                    x,
                    y,
                    epsilon=getattr(attack_cfg, "epsilon", 0.004),
                    n_iter=getattr(attack_cfg, "n_iter", 100),
                    n_restarts=getattr(attack_cfg, "n_restarts", 1),
                ),
            )
        ]
    if name == "cw":
        # CW-L2 returns NORMALIZED adversarial images (like fgsm/pgd), so the main
        # loop must NOT renormalize it — only `benign*` outputs are renormalized.
        return [
            (
                "cw",
                lambda m, x, y: cw_attack(
                    m,
                    x,
                    y,
                    steps=getattr(attack_cfg, "steps", 50),
                    c=getattr(attack_cfg, "c", 1.0),
                    kappa=getattr(attack_cfg, "kappa", 0.0),
                    lr=getattr(attack_cfg, "lr", 0.01),
                ),
            )
        ]
    if name == "benign":
        # Support multiple benign perturbations
        perturbation_type = getattr(attack_cfg, "perturbation_type", "gaussian_noise")
        perturbation_cfg = getattr(attack_cfg, "perturbation_cfg", {})
        if not isinstance(perturbation_cfg, dict) and hasattr(perturbation_cfg, "__dict__"):
            perturbation_cfg = vars(perturbation_cfg)
        
        return [
            (
                f"benign_{perturbation_type}",
                lambda m, x, y: apply_benign_perturbation(
                    _unnormalize(x), perturbation_type, perturbation_cfg
                ),
            )
        ]
    return []


def _save_tensor_batch(tensor: torch.Tensor, labels: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": tensor.cpu(), "labels": labels.cpu()}, path)


# Default ImageNet normalization constants; adjust if your datamodule differs.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def _unnormalize(x: torch.Tensor) -> torch.Tensor:
    """Map normalized tensor back to [0, 1] for visualization/stego overlays."""
    mean = IMAGENET_MEAN.to(x.device, dtype=x.dtype)
    std = IMAGENET_STD.to(x.device, dtype=x.dtype)
    return torch.clamp(x * std + mean, 0.0, 1.0)


def _renormalize(x01: torch.Tensor) -> torch.Tensor:
    """Inverse of _unnormalize. Images in [0,1] → ImageNet-normalized space, so
    that downstream `collect_activations` can feed them to a model that expects
    normalized inputs. Benign perturbations and stego overlays operate in [0,1];
    the result must be renormalized before being saved as an "attack batch"."""
    mean = IMAGENET_MEAN.to(x01.device, dtype=x01.dtype)
    std = IMAGENET_STD.to(x01.device, dtype=x01.dtype)
    return (x01 - mean) / std


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate adversarial and stego attacks"
    )
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument(
        "--model-config", dest="model_config", required=False, help="Model config path"
    )
    parser.add_argument(
        "--attack-config",
        dest="attack_config",
        required=False,
        help="Attack config path",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Optional output run directory"
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=2,
        help="Limit number of batches for quick runs",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, model=args.model_config, attack=args.attack_config)
    set_seed(getattr(cfg, "seed", 0))

    run_dir = (
        Path(args.output)
        if args.output
        else create_run_dir(
            getattr(cfg, "output_root", "outputs/runs"), prefix="attacks"
        )
    )
    logger = setup_logger(run_dir, "generate_attacks")

    train_loader, _ = get_dataloaders(cfg)
    model = load_model(cfg.model)
    model.eval()
    device = next(model.parameters()).device

    attackers = _build_attackers(getattr(cfg, "attack", {}))
    logger.info("Configured attackers: %s", [name for name, _ in attackers])

    for batch_idx, (images, labels) in enumerate(train_loader):
        if batch_idx >= args.max_batches:
            break
        images_cpu, labels_cpu = images, labels
        images = images_cpu.to(device)
        labels = labels_cpu.to(device)

        _save_tensor_batch(
            images_cpu,
            labels_cpu,
            run_dir / "attacks" / "clean" / f"batch_{batch_idx}.pt",
        )

        for attack_name, attacker in attackers:
            adv_images = attacker(model, images, labels)
            # Benign perturbations in _build_attackers take [0,1] images and return
            # [0,1] outputs (noise/blur/JPEG/dropout all make sense in pixel space).
            # We renormalize before saving so downstream stages see the same
            # ImageNet-normalized space the model was trained on. FGSM/PGD/APGD already
            # return normalized outputs (see src/adv_interp/attacks/fgsm.py).
            if attack_name.startswith("benign"):
                adv_images = _renormalize(adv_images)
            _save_tensor_batch(
                adv_images.cpu(),
                labels_cpu,
                run_dir / "attacks" / attack_name / f"batch_{batch_idx}.pt",
            )

        stego_cfg = getattr(cfg, "stego", {})
        # Ensure stego config is dict-like for embed_hidden_text compatibility.
        if not isinstance(stego_cfg, dict) and hasattr(stego_cfg, "__dict__"):
            stego_cfg = vars(stego_cfg)
        # Unnormalize to [0, 1] before applying stego text so colors are not distorted,
        # then renormalize so saved tensors live in the same space as clean/fgsm.
        stego_images = embed_hidden_text(_unnormalize(images_cpu), stego_cfg)
        stego_images = _renormalize(stego_images)
        _save_tensor_batch(
            stego_images,
            labels_cpu,
            run_dir / "attacks" / "stego" / f"batch_{batch_idx}.pt",
        )

    logger.info("Saved attack batches to %s", run_dir)


if __name__ == "__main__":
    main()
