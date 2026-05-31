"""Train a linear probe on frozen ViT-L/16 IN-1k features for CIFAR-10.

Parallel to ``adv_interp.cli.finetune_head`` (which is hardcoded to ViT-B/16)
but loads ``torchvision.models.vit_l_16`` instead. Same loss/optimizer/
schedule, same checkpoint format (``head_state_dict`` + ``val_accuracy``)
so ``load_model(vit_l16)`` can consume the output via ``finetuned_head_ckpt``.

Default output: ``outputs/checkpoints/vit_l16_cifar10.pt``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from adv_interp.config import load_config
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.seed import set_seed


def _build_dataloaders(
    data_dir: str, image_size: int, batch_size: int, num_workers: int,
    mean, std,
) -> Tuple[DataLoader, DataLoader]:
    normalize = transforms.Normalize(mean=mean, std=std)
    train_tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        normalize,
    ])
    train_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=train_tf,
    )
    val_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=eval_tf,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct, total = 0, 0
    loss_sum, loss_batches = 0.0, 0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += float(loss.item())
        loss_batches += 1
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1), loss_sum / max(loss_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Linear probe of ViT-L/16 IN-1k on CIFAR-10 (parallel to finetune_head for ViT-B/16)"
    )
    parser.add_argument("--data-config", default="config/data/cifar10.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    # ViT-L is ~3.3× the params of ViT-B but linear probe only updates the head;
    # batch=128 still fits comfortably on a 4090 (24 GB).
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", default="outputs/checkpoints/vit_l16_cifar10.pt",
        help="Path for the saved head checkpoint.",
    )
    parser.add_argument(
        "--log-dir", default="outputs/checkpoints",
        help="Directory for the finetune_head_vit_l.log file.",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    log_dir = Path(args.log_dir)
    logger = setup_logger(log_dir, "finetune_head_vit_l")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    data_cfg = load_config(args.data_config)
    data_dir = getattr(data_cfg, "data_dir", "data/cifar10")
    norm_cfg = getattr(data_cfg, "normalize", None)
    if norm_cfg is not None and hasattr(norm_cfg, "mean"):
        mean, std = norm_cfg.mean, norm_cfg.std
    else:
        # ImageNet defaults (match the rest of the pipeline's normalization).
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    logger.info(
        "Data: data_dir=%s image_size=%d batch=%d mean=%s std=%s",
        data_dir, args.image_size, args.batch_size, mean, std,
    )

    train_loader, val_loader = _build_dataloaders(
        data_dir=data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean=mean, std=std,
    )
    logger.info(
        "Loaders: train_batches=%d val_batches=%d",
        len(train_loader), len(val_loader),
    )

    # Backbone = ViT-L/16 IN-1k.
    weights = models.ViT_L_16_Weights.IMAGENET1K_V1
    model = models.vit_l_16(weights=weights)

    # Replace head with a fresh Linear(1024, 10).
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, 10)
    logger.info(
        "Head replaced: in_features=%d out_features=%d",
        in_features, model.heads.head.out_features,
    )

    # Freeze everything, then unfreeze only the head.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.heads.head.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(
        "Trainable params: %d / %d (%.3f%%)",
        n_trainable, n_total, 100.0 * n_trainable / max(n_total, 1),
    )
    assert n_trainable == (in_features + 1) * 10, (
        f"Unexpected trainable count {n_trainable}; head should have 1024*10+10=10250"
    )

    model.to(device)

    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_val_acc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.eval()  # backbone stays in eval mode (no dropout/stats update)
        model.heads.head.train()

        running_loss, running_correct, running_total = 0.0, 0, 0
        for step, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * y.size(0)
            running_correct += int((logits.argmax(dim=1) == y).sum().item())
            running_total += int(y.numel())

            if step % 50 == 0:
                logger.info(
                    "epoch=%d step=%d/%d loss=%.4f running_acc=%.4f",
                    epoch, step, len(train_loader), float(loss.item()),
                    running_correct / max(running_total, 1),
                )

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_acc, val_loss = _evaluate(model, val_loader, device)
        dt = time.time() - t0
        logger.info(
            "EPOCH %d | train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f time=%.1fs",
            epoch, train_loss, train_acc, val_loss, val_acc, dt,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "time_sec": dt,
        })
        if val_acc > best_val_acc:
            best_val_acc = val_acc

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "head_state_dict": model.heads.head.state_dict(),
        "val_accuracy": float(best_val_acc),
        "epochs": int(args.epochs),
        "config": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "seed": args.seed,
            "optimizer": "AdamW",
            "schedule": "constant",
            "mixed_precision": device.type == "cuda",
            "history": history,
            "normalize_mean": list(mean),
            "normalize_std": list(std),
            "backbone": "vit_l_16",
        },
    }
    torch.save(ckpt, out_path)
    logger.info("Saved head checkpoint to %s (best val_acc=%.4f)", out_path, best_val_acc)

    # Also dump a small JSON alongside for quick inspection.
    with (out_path.with_suffix(".json")).open("w", encoding="utf-8") as f:
        json.dump(
            {"val_accuracy": best_val_acc, "epochs": args.epochs, "history": history},
            f, indent=2,
        )


if __name__ == "__main__":
    main()
