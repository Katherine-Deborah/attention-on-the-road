"""
Vision Transformer (ViT) — implemented from scratch.

Reference: Dosovitskiy et al. "An Image is Worth 16x16 Words:
Transformers for Image Recognition at Scale" (ICLR 2021)
https://arxiv.org/abs/2010.11929

Architecture overview:
    Image (B,3,H,W)
      → PatchEmbedding   → (B, N, D)   where N = (H/P)²
      → prepend CLS token → (B, 1+N, D)
      → + positional embeddings
      → Dropout
      → TransformerBlock × depth
      → LayerNorm
      → extract CLS [:, 0]
      → Linear head     → (B, num_classes)

Key design decisions:
  - Pre-norm (LN before attention/MLP): more stable training than post-norm
  - Learnable positional embeddings (not sinusoidal): lets the model
    discover its own spatial representation
  - Conv2d as patch embedding: equivalent to extracting patches and
    applying a linear projection, but runs faster via CUDA kernels
  - CLS token: a single learnable vector that aggregates global image
    information through attention, then feeds the classification head
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1. Patch Embedding
# ─────────────────────────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """
    Split an image into non-overlapping patches and linearly embed each one.

    The trick: a Conv2d with kernel_size=stride=patch_size is mathematically
    identical to extracting every P×P patch and multiplying by a weight matrix,
    but runs in a single vectorised CUDA operation.

    Example (224×224, P=16):
        num_patches = (224 // 16)² = 196
        Each patch: 16×16×3 = 768 raw values → projected to embed_dim
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 256,
    ):
        super().__init__()
        assert img_size % patch_size == 0, (
            f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
        )
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        # kernel=stride=patch_size → each kernel covers exactly one patch
        self.projection = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, num_patches, embed_dim)
        """
        x = self.projection(x)          # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)                # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)          # (B, num_patches, embed_dim)
        return x


class ConvStemEmbedding(nn.Module):
    """
    Convolutional stem alternative to PatchEmbedding.

    A stack of four stride-2 Conv2d+BN+GELU blocks (224→112→56→28→14) with a
    channel ramp 3→48→96→192→embed_dim, followed by a 1×1 projection. The
    early convolutions inject a locality/translation-equivariance prior that
    a plain patch projection lacks — this is the main lever for training ViTs
    from scratch on small datasets.

    Reference: Xiao et al. 2021, "Early Convolutions Help Transformers See
    Better" (https://arxiv.org/abs/2106.14881).

    Output contract matches PatchEmbedding exactly: (B, num_patches, embed_dim)
    with num_patches = (img_size/16)². The fixed 4-stage stride-2 design means
    only patch_size=16 is supported — use PatchEmbedding for the P=8/32
    ablations.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 256,
    ):
        super().__init__()
        assert patch_size == 16, (
            f"ConvStemEmbedding only supports patch_size=16 (4 stride-2 stages "
            f"= 16x total reduction); got {patch_size}. Use PatchEmbedding for "
            "other patch sizes."
        )
        assert img_size % patch_size == 0, (
            f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
        )
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        channels = [in_channels, 48, 96, 192, embed_dim]
        layers = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            layers += [
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.GELU(),
            ]
        # Final 1×1 projection into token space (no BN/GELU, per Xiao et al.)
        layers.append(nn.Conv2d(embed_dim, embed_dim, kernel_size=1))
        self.stem = nn.Sequential(*layers)
        # Pin the token scale. Without this, nothing constrains the stem's
        # output norm (pre-norm transformers are scale-invariant to it), and
        # it grows unboundedly during training until pos_embed/cls_token
        # (norm ~0.3) drown against patch tokens (observed: norm 10 → 395),
        # collapsing the model to a position-blind bag of features.
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, num_patches, embed_dim)
        """
        x = self.stem(x)                # (B, embed_dim, H/16, W/16)
        x = x.flatten(2)                # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)           # (B, num_patches, embed_dim)
        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Multi-Head Self-Attention
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """
    Scaled dot-product multi-head self-attention.

    Attention(Q, K, V) = softmax(Q·Kᵀ / √dₖ) · V

    The input is projected to Q, K, V in a single fused linear layer (3×embed_dim
    output), then split into heads. This is faster than three separate projections.

    Attention weights are stored in self.attn_weights after each forward pass
    so that visualize.py can extract them without requiring hooks.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # √dₖ scaling prevents softmax from saturating in the dot-product
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        # Stored after each forward pass — shape (B, heads, tokens, tokens)
        self.attn_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, embed_dim)   N = 1 + num_patches (includes CLS)
        Returns:
            (B, N, embed_dim)
        """
        B, N, C = x.shape

        # Project to Q, K, V — all at once for efficiency
        qkv = self.qkv(x)                           # (B, N, 3*C)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)           # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)                     # each: (B, heads, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)

        # ★ Store attention weights for visualization (detached — no grad retained)
        self.attn_weights = attn.detach()

        attn = self.attn_drop(attn)

        # Weighted sum of values
        x = (attn @ v)                              # (B, heads, N, head_dim)
        x = x.transpose(1, 2).reshape(B, N, C)     # (B, N, embed_dim)
        x = self.proj_drop(self.proj(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 3. MLP / Feed-Forward Block
# ─────────────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    Position-wise Feed-Forward Network.
    Applied independently to each token.

    Linear → GELU → Dropout → Linear → Dropout

    mlp_dim is typically 4× embed_dim in the original paper; we default
    to a smaller ratio (512 vs 256) to keep the model trainable on small data.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        mlp_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),                  # smoother than ReLU; used in all Transformer variants
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Stochastic Depth (DropPath)
# ─────────────────────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    """
    Stochastic depth: randomly drop an entire residual branch per sample
    during training (Huang et al. 2016), scaling survivors by 1/keep_prob
    so the expected output is unchanged. Identity in eval mode.

    Regularizes deep residual networks by training an implicit ensemble of
    shallower sub-networks — standard in modern ViT recipes (DeiT etc.).
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # One Bernoulli draw per sample, broadcast over token/channel dims
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob}"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Transformer Encoder Block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One Transformer encoder block: pre-norm attention + pre-norm MLP.

    Pre-norm (LayerNorm BEFORE the sub-layer) is used instead of the
    original post-norm because it gives more stable gradients and is
    the de facto standard in modern ViT implementations.

    x → LN → MHSA → + x   (residual)
      → LN → MLP  → + x   (residual)
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))   # attention residual
        x = x + self.drop_path(self.mlp(self.norm2(x)))    # MLP residual
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 6. Vision Transformer
# ─────────────────────────────────────────────────────────────────────────────

class VisionTransformer(nn.Module):
    """
    Full Vision Transformer (ViT-Custom) for image classification.

    Parameters
    ----------
    img_size    : input image side length (square assumed)
    patch_size  : side length of each patch (P); num_patches = (img_size/P)²
    in_channels : 3 for RGB
    num_classes : classification head output size
    embed_dim   : token embedding dimension D
    depth       : number of Transformer encoder blocks
    num_heads   : attention heads per block
    mlp_dim     : hidden size inside each MLP block
    dropout     : applied to attention weights, MLP activations, and patch embeddings
    drop_path_rate : max stochastic-depth rate; per-block rates scale
                     linearly from 0 (first block) to this value (last block)
    use_conv_stem  : replace the plain patch projection with ConvStemEmbedding
                     (requires patch_size=16)
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 43,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        drop_path_rate: float = 0.0,
        use_conv_stem: bool = False,
    ):
        super().__init__()
        embed_cls = ConvStemEmbedding if use_conv_stem else PatchEmbedding
        self.patch_embed = embed_cls(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches

        # [CLS] token: a learnable vector prepended to the patch sequence.
        # After passing through all blocks it aggregates global information
        # and is the only token passed to the classification head.
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Learnable 1D positional embeddings.
        # Length = 1 (CLS) + num_patches. Each token learns its own position.
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1 + num_patches, embed_dim) * 0.02
        )
        self.pos_drop = nn.Dropout(dropout)

        # Linearly scale per-block stochastic-depth rate from 0 to
        # drop_path_rate across depth (standard DeiT/timm recipe).
        dpr = [d.item() for d in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout, drop_path=dpr[i])
            for i in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Weight initialisation following the original ViT paper
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with truncated normal (ViT paper convention)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) — normalised image batch
        Returns:
            logits: (B, num_classes)
        """
        B = x.shape[0]

        # 1. Patch embedding: image → sequence of patch tokens
        x = self.patch_embed(x)                         # (B, N, D)

        # 2. Prepend CLS token to every item in the batch
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, D)
        x = torch.cat([cls, x], dim=1)                  # (B, 1+N, D)

        # 3. Add positional embeddings so the model knows spatial layout
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 4. Pass through stacked Transformer encoder blocks
        for block in self.blocks:
            x = block(x)

        # 5. Final layer norm
        x = self.norm(x)

        # 6. Classification: use only the CLS token's representation
        cls_out = x[:, 0]                               # (B, D)
        return self.head(cls_out)                       # (B, num_classes)

    # ── Attention map extraction ──────────────────────────────────────────

    def get_attention_maps(self) -> List[torch.Tensor]:
        """
        Return stored attention weights from every Transformer block.

        Must be called immediately after a forward pass.

        Returns:
            List of tensors, one per block.
            Each tensor shape: (B, num_heads, num_tokens, num_tokens)
            where num_tokens = 1 + num_patches.
        """
        return [block.attn.attn_weights for block in self.blocks]

    def get_positional_embeddings(self) -> torch.Tensor:
        """
        Return the learned positional embedding matrix (excluding CLS position).

        Shape: (num_patches, embed_dim) — useful for cosine similarity plots.
        """
        return self.pos_embed[0, 1:].detach()   # skip CLS position at index 0

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────────────────────────────────────

def build_vit(cfg) -> VisionTransformer:
    """Build a ViT from a ViTConfig dataclass."""
    return VisionTransformer(
        img_size=cfg.image_size,
        patch_size=cfg.patch_size,
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_dim=cfg.mlp_dim,
        dropout=cfg.dropout,
        drop_path_rate=getattr(cfg, "drop_path_rate", 0.0),
        use_conv_stem=getattr(cfg, "use_conv_stem", False),
    )
