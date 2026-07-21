"""
All hyperparameters and configuration as a dataclass.
Change values here — no hunting through training scripts.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ViTConfig:
    # ── Image / Patch ─────────────────────────────────────────────────
    image_size: int = 224       # resize all inputs to this square size
    patch_size: int = 16        # each patch is patch_size × patch_size pixels
    in_channels: int = 3

    # ── Transformer ───────────────────────────────────────────────────
    embed_dim: int = 256        # token embedding dimension
    depth: int = 6              # number of Transformer encoder blocks
    num_heads: int = 8          # attention heads (embed_dim must be divisible)
    mlp_dim: int = 512          # hidden dim inside the feed-forward MLP
    dropout: float = 0.1
    drop_path_rate: float = 0.1  # stochastic depth; per-block rate scales 0→this
    use_conv_stem: bool = False  # ConvStemEmbedding instead of plain patch proj
                                 # (patch_size=16 only; keep False for ablations)

    # ── Dataset ───────────────────────────────────────────────────────
    # GTSRB has 43 classes; change to 47 if using LISA
    num_classes: int = 43
    data_root: str = "data"

    # ── Training ──────────────────────────────────────────────────────
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 30
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    num_workers: int = 0   # 0 is safest on Windows; increase if on Linux/Mac

    # ── SAM (Sharpness-Aware Minimization) ────────────────────────────
    # Two forward+backward passes per batch — expect ~2x epoch time.
    use_sam: bool = False
    sam_rho: float = 0.05       # radius of the perturbation neighborhood

    # ── Checkpointing ─────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    seed: int = 42

    @property
    def num_patches(self) -> int:
        """Number of patches the image is split into."""
        assert self.image_size % self.patch_size == 0, (
            f"image_size ({self.image_size}) must be divisible by "
            f"patch_size ({self.patch_size})"
        )
        return (self.image_size // self.patch_size) ** 2

    @property
    def patch_dim(self) -> int:
        """Raw dimensionality of a flattened patch before projection."""
        return self.in_channels * self.patch_size * self.patch_size


@dataclass
class ResNetConfig:
    num_classes: int = 43
    pretrained: bool = True
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 15
    warmup_epochs: int = 2
    label_smoothing: float = 0.1
    num_workers: int = 0   # 0 is safest on Windows; increase if on Linux/Mac
    data_root: str = "data"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    seed: int = 42
    image_size: int = 224
