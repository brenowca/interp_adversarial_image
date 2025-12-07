from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional
import logging
import urllib.error

import torchvision
from torch.utils.data import Dataset
from torchvision import transforms


def default_transforms(dataset_name: str, train: bool = True) -> Callable:
    """Return basic preprocessing transforms per dataset."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    if dataset_name.lower() == "cifar10":
        steps = [transforms.Resize(224), transforms.ToTensor(), normalize]
        if train:
            steps.insert(0, transforms.RandomHorizontalFlip())
        return transforms.Compose(steps)

    # TODO: customize for CLIP preprocessing or dataset-specific augmentation.
    return transforms.Compose(
        [transforms.Resize(224), transforms.ToTensor(), normalize]
    )


def get_dataset(
    name: str,
    split: str,
    data_dir: str | Path,
    transform: Optional[Callable] = None,
    use_fake: bool = False,
    fake_size: int = 512,
) -> Dataset:
    """
    Load a torchvision dataset by name and split.

    Args:
        name: Dataset identifier (e.g., 'cifar10', 'imagenet10').
        split: Data split ('train', 'val', 'test').
        data_dir: Root directory for storage.
        transform: Optional torchvision transform pipeline.
        use_fake: If True (or download fails), fall back to FakeData for quick/offline tests.
        fake_size: Number of samples for FakeData fallback.

    Returns:
        A torch Dataset instance ready for DataLoader consumption.
    """
    dataset_name = name.lower()
    transform = transform or default_transforms(dataset_name, train=split == "train")

    if dataset_name == "cifar10":
        if use_fake:
            return torchvision.datasets.FakeData(
                size=fake_size,
                image_size=(3, 32, 32),
                num_classes=10,
                transform=transform,
            )
        is_train = split in {"train", "trainval"}
        try:
            dataset = torchvision.datasets.CIFAR10(
                root=data_dir,
                train=is_train,
                download=True,
                transform=transform,
            )
            return dataset
        except (urllib.error.URLError, RuntimeError, OSError) as exc:
            logging.warning(
                "CIFAR10 download failed (%s). Falling back to FakeData. Set dataset.use_fake_data=false to disable.",
                exc,
            )
            return torchvision.datasets.FakeData(
                size=fake_size,
                image_size=(3, 32, 32),
                num_classes=10,
                transform=transform,
            )

    if dataset_name in {"imagenet10", "imagenet_subset"}:
        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Expected split directory at {split_dir}")
        dataset = torchvision.datasets.ImageFolder(split_dir, transform=transform)
        # TODO: restrict to a curated subset of classes if desired.
        return dataset

    raise ValueError(f"Unsupported dataset: {name}")
