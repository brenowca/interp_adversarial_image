"""
Minimal evaluation scaffold for adversarial robustness on vision/VLM models.

Dependencies (pip):
    torch torchvision
    autoattack==0.1 (for AutoAttack)
    pandas (for aggregation, optional)
    pillow, numpy
Add model-specific deps as needed (open_clip, transformers, timm, etc.).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

try:
    from autoattack import AutoAttack
except ImportError:
    AutoAttack = None  # type: ignore


class ModelAdapter(Protocol):
    """Interface to normalize model calls."""

    name: str

    def predict(
        self, images: torch.Tensor, *, text_prompt: Optional[str] = None
    ) -> torch.Tensor:
        """Return logits or scores; images should already be on the right device."""

    @property
    def num_classes(self) -> int: ...


@dataclass
class EvalConfig:
    dataset: str  # e.g., "imagenet_c", "imagenet_a", "imagenet_o", "imagenet_clean"
    batch_size: int = 16
    eps: float = 4 / 255
    norm: str = "Linf"  # Linf or L2
    device: str = "cuda"
    num_workers: int = 4
    results_path: Path = Path("outputs/eval_log.jsonl")
    save_adv: bool = False
    adv_dir: Path = Path("outputs/adv_examples")


def build_dataloader(dataset: Dataset, cfg: EvalConfig) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )


def evaluate_autoattack(
    model: ModelAdapter,
    dataloader: DataLoader,
    cfg: EvalConfig,
    attack_override: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if AutoAttack is None:
        raise ImportError("autoattack not installed. pip install autoattack")
    adv_results: List[Dict[str, Any]] = []
    attack_params = {
        "norm": cfg.norm,
        "eps": cfg.eps,
        "version": "standard",
        "verbose": False,
    }
    if attack_override:
        attack_params.update(attack_override)
    adversary = AutoAttack(
        lambda x: model.predict(x.to(cfg.device)),
        **attack_params,
    )
    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(cfg.device)
        labels = labels.to(cfg.device)
        adv_images = adversary.run_standard_evaluation(
            images, labels, bs=cfg.batch_size
        )

        clean_logits = model.predict(images)
        adv_logits = model.predict(adv_images)
        clean_pred = clean_logits.argmax(dim=1)
        adv_pred = adv_logits.argmax(dim=1)
        success = (adv_pred != labels).detach().cpu()

        for i in range(len(images)):
            record = {
                "model": model.name,
                "attack": "autoattack",
                "dataset": cfg.dataset,
                "eps": cfg.eps,
                "norm": cfg.norm,
                "batch": batch_idx,
                "clean_pred": int(clean_pred[i]),
                "adv_pred": int(adv_pred[i]),
                "label": int(labels[i]),
                "success": bool(success[i]),
            }
            adv_results.append(record)
            if cfg.save_adv:
                save_adv_example(
                    adv_images[i], cfg.adv_dir, model.name, cfg.dataset, batch_idx, i
                )
    return adv_results


def evaluate_corruptions(
    model: ModelAdapter,
    dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    cfg: EvalConfig,
) -> List[Dict[str, Any]]:
    """For ImageNet-C style loaders that yield (image, label, corruption_name, severity)."""
    results: List[Dict[str, Any]] = []
    model_device = cfg.device
    for batch in dataloader:
        if len(batch) == 4:
            images, labels, corruption, severity = batch
        else:
            images, labels = batch
            corruption, severity = "unknown", -1
        images = images.to(model_device)
        labels = labels.to(model_device)
        logits = model.predict(images)
        preds = logits.argmax(dim=1)
        correct = (preds == labels).detach().cpu()
        for i in range(len(images)):
            results.append(
                {
                    "model": model.name,
                    "attack": "corruption",
                    "corruption": str(corruption),
                    "severity": int(severity),
                    "dataset": cfg.dataset,
                    "clean_pred": int(preds[i]),
                    "label": int(labels[i]),
                    "success": not bool(correct[i]),
                }
            )
    return results


def evaluate_natural_ood(
    model: ModelAdapter, dataloader: DataLoader, cfg: EvalConfig
) -> List[Dict[str, Any]]:
    """ImageNet-A/O style: report misclassifications and confidence."""
    results: List[Dict[str, Any]] = []
    for images, labels in dataloader:
        images = images.to(cfg.device)
        labels = labels.to(cfg.device)
        logits = model.predict(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        for i in range(len(images)):
            results.append(
                {
                    "model": model.name,
                    "attack": "natural_ood",
                    "dataset": cfg.dataset,
                    "clean_pred": int(preds[i]),
                    "label": int(labels[i]),
                    "success": bool(preds[i] != labels[i]),
                    "conf": float(probs[i, preds[i]].detach().cpu()),
                }
            )
    return results


def save_results(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def save_adv_example(
    image: torch.Tensor,
    out_dir: Path,
    model_name: str,
    dataset: str,
    batch_idx: int,
    idx: int,
) -> None:
    try:
        from torchvision.utils import save_image
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = out_dir / f"{model_name}_{dataset}_b{batch_idx}_{idx}.png"
    save_image(image.detach().cpu(), filename)


def run_full_eval(
    model: ModelAdapter,
    clean_ds: Dataset,
    imagenet_c_loader: Optional[
        Iterable[Tuple[torch.Tensor, torch.Tensor, str, int]]
    ] = None,
    imagenet_a_loader: Optional[DataLoader] = None,
    imagenet_o_loader: Optional[DataLoader] = None,
    cfg: Optional[EvalConfig] = None,
) -> None:
    cfg = cfg or EvalConfig(dataset="imagenet_clean")
    all_records: List[Dict[str, Any]] = []

    clean_loader = build_dataloader(clean_ds, cfg)
    if AutoAttack:
        aa_cfg = EvalConfig(
            dataset=cfg.dataset,
            batch_size=cfg.batch_size,
            eps=cfg.eps,
            norm=cfg.norm,
            device=cfg.device,
            results_path=cfg.results_path,
            save_adv=cfg.save_adv,
            adv_dir=cfg.adv_dir,
        )
        all_records += evaluate_autoattack(model, clean_loader, aa_cfg)

    if imagenet_c_loader is not None:
        c_cfg = EvalConfig(
            dataset="imagenet_c", batch_size=cfg.batch_size, device=cfg.device
        )
        all_records += evaluate_corruptions(model, imagenet_c_loader, c_cfg)

    if imagenet_a_loader is not None:
        a_cfg = EvalConfig(
            dataset="imagenet_a", batch_size=cfg.batch_size, device=cfg.device
        )
        all_records += evaluate_natural_ood(model, imagenet_a_loader, a_cfg)

    if imagenet_o_loader is not None:
        o_cfg = EvalConfig(
            dataset="imagenet_o", batch_size=cfg.batch_size, device=cfg.device
        )
        all_records += evaluate_natural_ood(model, imagenet_o_loader, o_cfg)

    save_results(all_records, cfg.results_path)


if __name__ == "__main__":
    print(
        "This is a scaffold. Plug in your datasets and ModelAdapter implementations for each model (CLIP, LLaVA, etc.)."
    )
