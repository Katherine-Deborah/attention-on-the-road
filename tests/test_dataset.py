"""
Dataset loading tests.

These tests download GTSRB on first run (~100 MB).
Run: pytest tests/test_dataset.py -v
"""
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import (
    SignSafeRandAugment,
    get_datasets,
    get_dataloaders,
    get_transforms,
)


class TestSignSafeRandAugment:
    def test_destructive_ops_removed(self):
        aug = SignSafeRandAugment(num_ops=2, magnitude=9)
        space = aug._augmentation_space(31, (224, 224))
        assert not {"Solarize", "Posterize", "Equalize"} & set(space)
        # No flip ops either (chiral classes), and geometry ops survive
        assert not any("Flip" in op for op in space)
        assert "Rotate" in space and "Brightness" in space

    def test_applies_cleanly(self):
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        aug = SignSafeRandAugment(num_ops=2, magnitude=9)
        for _ in range(20):  # cycle through random ops
            out = aug(img)
        assert out.size == (224, 224)


class TestTransforms:
    def test_train_transform_output_shape(self):
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        t = get_transforms(image_size=224, augment=True)
        out = t(img)
        assert out.shape == (3, 224, 224)

    def test_val_transform_output_shape(self):
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
        t = get_transforms(image_size=224, augment=False)
        out = t(img)
        assert out.shape == (3, 224, 224)

    def test_normalization_applied(self):
        """Normalized output should not be in [0,1] for all values."""
        from PIL import Image
        import numpy as np
        # Pure white: raw value 1.0 maps to (1-mean)/std > 2 for every channel,
        # so it must land outside [0,1] iff normalization ran. (A gray-128
        # image doesn't work here -- it lands back inside [0,1] by coincidence.)
        img = Image.fromarray(np.ones((224, 224, 3), dtype=np.uint8) * 255)
        t = get_transforms(image_size=224, augment=False)
        out = t(img)
        assert not (out.min() >= 0 and out.max() <= 1)


class TestGTSRBDatasets:
    @pytest.fixture(scope="class")
    def datasets(self):
        """Download once; reuse across all tests in this class."""
        return get_datasets(data_root="data", image_size=224, val_frac=0.1, seed=42)

    def test_returns_three_splits(self, datasets):
        train_ds, val_ds, test_ds = datasets
        assert train_ds is not None
        assert val_ds is not None
        assert test_ds is not None

    def test_image_shape(self, datasets):
        train_ds, _, _ = datasets
        img, label = train_ds[0]
        assert img.shape == (3, 224, 224), f"Expected (3,224,224) got {img.shape}"

    def test_label_range(self, datasets):
        train_ds, val_ds, test_ds = datasets
        for ds in [train_ds, val_ds]:
            for _, label in ds:
                assert 0 <= label < 43, f"Label {label} out of range [0, 43)"
                break  # check only first item per split for speed

    def test_no_overlap_train_val(self, datasets):
        """Train and val indices must be disjoint (stratified split)."""
        train_ds, val_ds, _ = datasets
        train_indices = set(train_ds.indices)
        val_indices = set(val_ds.indices)
        overlap = train_indices & val_indices
        assert len(overlap) == 0, f"Found {len(overlap)} overlapping indices"

    def test_val_fraction(self, datasets):
        train_ds, val_ds, _ = datasets
        total = len(train_ds) + len(val_ds)
        val_frac = len(val_ds) / total
        # Should be close to 0.1
        assert 0.08 < val_frac < 0.12, f"Unexpected val fraction: {val_frac:.3f}"

    def test_no_track_leakage(self, datasets):
        """No physical-sign track should have frames in both train and val."""
        train_ds, val_ds, _ = datasets

        def track_ids(subset):
            base = subset.dataset
            return {
                f"{base._samples[i][1]}_{Path(base._samples[i][0]).stem.split('_')[0]}"
                for i in subset.indices
            }

        overlap = track_ids(train_ds) & track_ids(val_ds)
        assert len(overlap) == 0, f"Found {len(overlap)} tracks leaking across train/val"


class TestDataLoaders:
    def test_loader_batch_shape(self):
        train_loader, _, _ = get_dataloaders(
            data_root="data",
            image_size=224,
            batch_size=8,
            num_workers=0,
        )
        images, labels = next(iter(train_loader))
        assert images.shape == (8, 3, 224, 224)
        assert labels.shape == (8,)

    def test_label_dtype(self):
        train_loader, _, _ = get_dataloaders(
            data_root="data", batch_size=4, num_workers=0
        )
        _, labels = next(iter(train_loader))
        assert labels.dtype == torch.int64
