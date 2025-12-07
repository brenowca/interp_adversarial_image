from __future__ import annotations

from typing import Any, Tuple

from torch.utils.data import DataLoader
from torchvision import transforms

from .datasets import get_dataset

DEFAULT_VAL_SPLIT = "test"


def _get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def get_dataloaders(cfg: Any) -> Tuple[DataLoader, DataLoader]:
    """Build train/val dataloaders from a config namespace or dictionary."""
    ds_cfg = _get(cfg, "dataset", {})
    name = _get(ds_cfg, "name")
    data_dir = _get(ds_cfg, "data_dir", "data")
    batch_size = _get(ds_cfg, "batch_size", 64)
    num_workers = _get(ds_cfg, "num_workers", 4)
    image_size = _get(ds_cfg, "image_size", 224)
    use_fake = _get(ds_cfg, "use_fake_data", False)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    transform = transforms.Compose(
        [transforms.Resize(image_size), transforms.ToTensor(), normalize]
    )

    train_ds = get_dataset(
        name=name,
        split="train",
        data_dir=data_dir,
        transform=transform,
        use_fake=use_fake,
    )
    try:
        val_ds = get_dataset(
            name=name,
            split="val",
            data_dir=data_dir,
            transform=transform,
            use_fake=use_fake,
        )
    except FileNotFoundError:
        val_ds = get_dataset(
            name=name,
            split=DEFAULT_VAL_SPLIT,
            data_dir=data_dir,
            transform=transform,
            use_fake=use_fake,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
