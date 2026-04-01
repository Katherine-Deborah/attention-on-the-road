"""
GTSRB dataset loader with augmentation and stratified splits.

The German Traffic Sign Recognition Benchmark (GTSRB) has:
  - 43 classes of traffic signs
  - ~39,000 training images, ~12,000 test images
  - Variable image sizes (resized to 224×224 here)

torchvision.datasets.GTSRB handles downloading automatically.
"""
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import StratifiedShuffleSplit


def get_transforms(image_size: int = 224, augment: bool = True):
    """Return train or val/test transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if augment:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.1,
            ),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.1),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])


def get_datasets(
    data_root: str = "data",
    image_size: int = 224,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[Subset, Subset, datasets.GTSRB]:
    """
    Download GTSRB and return (train_dataset, val_dataset, test_dataset).

    The official GTSRB test set has no labels exposed, so we carve a
    val split out of the training set using stratified sampling.

    Returns:
        train_ds  – augmented Subset of the training split
        val_ds    – non-augmented Subset of the training split
        test_ds   – full GTSRB test split (non-augmented)
    """
    root = Path(data_root)

    # Download once; torchvision caches automatically
    full_train = datasets.GTSRB(
        root=root, split="train", download=True,
        transform=None,  # we'll apply per-subset below
    )
    test_ds = datasets.GTSRB(
        root=root, split="test", download=True,
        transform=get_transforms(image_size, augment=False),
    )

    # Extract labels for stratified split
    labels = [sample[1] for sample in full_train._samples]

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_frac, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(labels, labels))

    # Build two views of the same underlying data with different transforms
    train_set = datasets.GTSRB(
        root=root, split="train", download=False,
        transform=get_transforms(image_size, augment=True),
    )
    val_set = datasets.GTSRB(
        root=root, split="train", download=False,
        transform=get_transforms(image_size, augment=False),
    )

    train_ds = Subset(train_set, train_idx)
    val_ds = Subset(val_set, val_idx)

    return train_ds, val_ds, test_ds


def get_dataloaders(
    data_root: str = "data",
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Convenience wrapper: returns (train_loader, val_loader, test_loader)."""
    train_ds, val_ds, test_ds = get_datasets(
        data_root=data_root, image_size=image_size,
        val_frac=val_frac, seed=seed,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
