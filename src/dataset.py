"""
GTSRB dataset loader with augmentation and stratified splits.

The German Traffic Sign Recognition Benchmark (GTSRB) has:
  - 43 classes of traffic signs
  - ~39,000 training images, ~12,000 test images
  - Variable image sizes (resized to 224×224 here)

torchvision.datasets.GTSRB handles downloading automatically.
"""
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class SignSafeRandAugment(transforms.RandAugment):
    """
    RandAugment with color-semantics-destroying ops removed.

    Solarize (inverts bright pixels), Posterize (quantizes channels), and
    Equalize (remaps the histogram) can flip a sign's colors — but sign
    color is semantic in GTSRB (red=prohibition, blue=mandatory), the same
    reason hue jitter was removed from the old pipeline. The remaining ops
    (geometry, brightness/contrast/saturation/sharpness, autocontrast) are
    label-preserving. The default space has no flip ops, so chiral classes
    (turn left/right etc.) stay safe too.
    """

    _REMOVED_OPS = {"Solarize", "Posterize", "Equalize"}

    def _augmentation_space(self, num_bins, image_size):
        space = super()._augmentation_space(num_bins, image_size)
        return {k: v for k, v in space.items() if k not in self._REMOVED_OPS}


def get_transforms(image_size: int = 224, augment: bool = True):
    """Return train or val/test transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if augment:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            # No RandomHorizontalFlip: GTSRB has chiral classes (turn/keep
            # left<->right, dangerous curve L/R -- ids 19/20, 33/34, 36/37,
            # 38/39) where mirroring silently swaps the correct label.
            # RandAugment replaces the earlier RandomRotation+ColorJitter
            # pair (stacking both over-augments). SignSafeRandAugment drops
            # the ops that would corrupt sign color semantics.
            SignSafeRandAugment(num_ops=2, magnitude=9),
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


def _track_group_id(path: str, class_id: int) -> str:
    """
    GTSRB train filenames are '<track_id>_<frame_id>.ppm' -- 30 consecutive
    frames of the same physical sign share a track_id. Group by
    (class_id, track_id) so all frames of one physical sign stay together
    on one side of the train/val split.
    """
    stem = Path(path).stem
    parts = stem.split("_")
    assert len(parts) == 2, (
        f"Unexpected GTSRB filename format: {path!r} (expected "
        "'TRACKID_FRAMEID.ppm'). torchvision's GTSRB layout may have "
        "changed -- verify before trusting the track-grouped split."
    )
    track_id = parts[0]
    return f"{class_id}_{track_id}"


def _track_stratified_split(
    samples: List[Tuple[str, int]], val_frac: float, seed: int
) -> Tuple[List[int], List[int]]:
    """
    Split image indices into train/val such that no physical-sign track
    spans both splits, while keeping each class's val fraction close to
    val_frac.

    For each class independently: shuffle its tracks (seeded), then
    greedily assign whole tracks to val until that class's val image
    count reaches ~val_frac of its total.
    """
    rng = random.Random(seed)

    track_to_indices = defaultdict(list)
    for idx, (path, class_id) in enumerate(samples):
        track_to_indices[_track_group_id(path, class_id)].append(idx)

    class_to_tracks = defaultdict(list)
    for gid in track_to_indices:
        class_id = int(gid.split("_")[0])
        class_to_tracks[class_id].append(gid)

    train_idx, val_idx = [], []
    for class_id in sorted(class_to_tracks):
        tracks = sorted(class_to_tracks[class_id])
        rng.shuffle(tracks)
        class_total = sum(len(track_to_indices[t]) for t in tracks)
        target_val = round(class_total * val_frac)

        running = 0
        for t in tracks:
            imgs = track_to_indices[t]
            if running < target_val:
                val_idx.extend(imgs)
                running += len(imgs)
            else:
                train_idx.extend(imgs)

    return train_idx, val_idx


def get_datasets(
    data_root: str = "data",
    image_size: int = 224,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[Subset, Subset, datasets.GTSRB]:
    """
    Download GTSRB and return (train_dataset, val_dataset, test_dataset).

    The official GTSRB test set has no labels exposed, so we carve a
    val split out of the training set. The split is grouped by physical-sign
    "track" (30 consecutive frames per sign share a track id) so that
    near-duplicate frames of the same sign never land in both train and val,
    while still keeping each class's val fraction close to val_frac.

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

    train_idx, val_idx = _track_stratified_split(
        full_train._samples, val_frac, seed
    )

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
