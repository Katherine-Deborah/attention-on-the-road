"""
Unit tests for the ViT implementation.

Run: pytest tests/test_vit.py -v
"""
import pytest
import torch

from src.config import ViTConfig
from src.vit import (
    MLP,
    ConvStemEmbedding,
    DropPath,
    MultiHeadSelfAttention,
    PatchEmbedding,
    TransformerBlock,
    VisionTransformer,
    build_vit,
)

# Small config for fast tests (no need to run 30-epoch training)
SMALL_CFG = ViTConfig(
    image_size=224,
    patch_size=16,
    embed_dim=64,
    depth=3,
    num_heads=4,
    mlp_dim=128,
    num_classes=43,
)


# ─────────────────────────────────────────────────────────────────────────────
# PatchEmbedding
# ─────────────────────────────────────────────────────────────────────────────

class TestPatchEmbedding:
    def test_output_shape(self):
        pe = PatchEmbedding(img_size=224, patch_size=16, in_channels=3, embed_dim=64)
        x = torch.randn(2, 3, 224, 224)
        out = pe(x)
        assert out.shape == (2, 196, 64), f"Expected (2,196,64) got {out.shape}"

    def test_num_patches_calculation(self):
        pe = PatchEmbedding(img_size=224, patch_size=16)
        assert pe.n_patches == 196  # (224/16)^2

    def test_patch_size_32(self):
        pe = PatchEmbedding(img_size=224, patch_size=32, embed_dim=64)
        x = torch.randn(1, 3, 224, 224)
        out = pe(x)
        assert out.shape == (1, 49, 64)  # (224/32)^2 = 49

    def test_invalid_patch_size_raises(self):
        with pytest.raises(AssertionError):
            PatchEmbedding(img_size=224, patch_size=15)  # 224 % 15 != 0


# ─────────────────────────────────────────────────────────────────────────────
# ConvStemEmbedding
# ─────────────────────────────────────────────────────────────────────────────

class TestConvStemEmbedding:
    def test_output_shape_matches_patch_embedding(self):
        """Must honor the same output contract as PatchEmbedding."""
        stem = ConvStemEmbedding(img_size=224, patch_size=16, in_channels=3, embed_dim=64)
        x = torch.randn(2, 3, 224, 224)
        out = stem(x)
        assert out.shape == (2, 196, 64), f"Expected (2,196,64) got {out.shape}"

    def test_num_patches_calculation(self):
        stem = ConvStemEmbedding(img_size=224, patch_size=16, embed_dim=64)
        assert stem.n_patches == 196  # (224/16)^2

    def test_non_16_patch_size_raises(self):
        """The 4-stage stride-2 design only supports patch_size=16."""
        with pytest.raises(AssertionError):
            ConvStemEmbedding(img_size=224, patch_size=32, embed_dim=64)

    def test_output_is_layernormed(self):
        """Token scale must be pinned by the output LayerNorm — unbounded
        stem output norms drown pos_embed/cls_token and collapse training."""
        stem = ConvStemEmbedding(img_size=224, patch_size=16, embed_dim=64)
        stem.eval()
        out = stem(torch.randn(2, 3, 224, 224))
        assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 196), atol=1e-5)
        assert torch.allclose(out.std(dim=-1, unbiased=False), torch.ones(2, 196), atol=1e-2)

    def test_vit_with_conv_stem(self):
        cfg = ViTConfig(embed_dim=64, depth=2, num_heads=4, mlp_dim=128,
                        use_conv_stem=True)
        model = build_vit(cfg)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, cfg.num_classes)


# ─────────────────────────────────────────────────────────────────────────────
# DropPath (stochastic depth)
# ─────────────────────────────────────────────────────────────────────────────

class TestDropPath:
    def test_identity_in_eval_mode(self):
        dp = DropPath(drop_prob=0.5)
        dp.eval()
        x = torch.randn(8, 197, 64)
        assert torch.equal(dp(x), x)

    def test_identity_with_zero_prob(self):
        dp = DropPath(drop_prob=0.0)
        dp.train()
        x = torch.randn(8, 197, 64)
        assert torch.equal(dp(x), x)

    def test_drops_whole_samples_in_train_mode(self):
        """Each sample is either fully dropped or scaled by 1/keep_prob."""
        torch.manual_seed(0)
        keep_prob = 0.5
        dp = DropPath(drop_prob=1 - keep_prob)
        dp.train()
        x = torch.ones(1000, 4, 8)
        out = dp(x)
        per_sample = out.flatten(1)
        is_zero = (per_sample == 0).all(dim=1)
        is_scaled = torch.isclose(per_sample, torch.tensor(1 / keep_prob)).all(dim=1)
        assert (is_zero | is_scaled).all()
        # With 1000 samples, both outcomes should occur
        assert is_zero.any() and is_scaled.any()

    def test_vit_forward_backward_with_drop_path(self):
        cfg = ViTConfig(embed_dim=64, depth=3, num_heads=4, mlp_dim=128,
                        drop_path_rate=0.2)
        model = build_vit(cfg)
        model.train()
        out = model(torch.randn(2, 3, 224, 224))
        out.sum().backward()

    def test_per_block_rates_scale_linearly(self):
        cfg = ViTConfig(embed_dim=64, depth=3, num_heads=4, mlp_dim=128,
                        drop_path_rate=0.2)
        model = build_vit(cfg)
        rates = [b.drop_path.drop_prob for b in model.blocks]
        assert rates[0] == pytest.approx(0.0)
        assert rates[-1] == pytest.approx(0.2)
        assert rates == sorted(rates)


# ─────────────────────────────────────────────────────────────────────────────
# MultiHeadSelfAttention
# ─────────────────────────────────────────────────────────────────────────────

class TestMHSA:
    def test_output_shape(self):
        mhsa = MultiHeadSelfAttention(embed_dim=64, num_heads=4)
        x = torch.randn(2, 197, 64)  # 197 = 1 CLS + 196 patches
        out = mhsa(x)
        assert out.shape == (2, 197, 64)

    def test_attn_weights_stored(self):
        mhsa = MultiHeadSelfAttention(embed_dim=64, num_heads=4)
        x = torch.randn(2, 197, 64)
        _ = mhsa(x)
        assert mhsa.attn_weights is not None
        assert mhsa.attn_weights.shape == (2, 4, 197, 197)

    def test_attn_weights_sum_to_one(self):
        """Softmax should ensure each row of attention sums to 1."""
        mhsa = MultiHeadSelfAttention(embed_dim=64, num_heads=4, dropout=0.0)
        mhsa.eval()
        x = torch.randn(1, 10, 64)
        _ = mhsa(x)
        row_sums = mhsa.attn_weights.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_invalid_heads_raises(self):
        with pytest.raises(AssertionError):
            MultiHeadSelfAttention(embed_dim=64, num_heads=5)  # 64 % 5 != 0


# ─────────────────────────────────────────────────────────────────────────────
# TransformerBlock
# ─────────────────────────────────────────────────────────────────────────────

class TestTransformerBlock:
    def test_output_shape(self):
        block = TransformerBlock(embed_dim=64, num_heads=4, mlp_dim=128)
        x = torch.randn(2, 197, 64)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self):
        """With zero-initialized MLP weights the output should equal input."""
        block = TransformerBlock(embed_dim=64, num_heads=4, mlp_dim=128, dropout=0.0)
        # Zero all weights so the sub-layers contribute nothing
        for p in block.parameters():
            p.data.zero_()
        block.norm1.weight.data.fill_(1.0)
        block.norm2.weight.data.fill_(1.0)
        x = torch.randn(1, 10, 64)
        out = block(x)
        # With zeroed weights, x + 0 = x
        assert out.shape == x.shape
        assert torch.allclose(out, x, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# VisionTransformer
# ─────────────────────────────────────────────────────────────────────────────

class TestVisionTransformer:
    @pytest.fixture
    def model(self):
        return build_vit(SMALL_CFG)

    def test_output_shape(self, model):
        x = torch.randn(4, 3, 224, 224)
        out = model(x)
        assert out.shape == (4, 43), f"Expected (4,43) got {out.shape}"

    def test_batch_size_1(self, model):
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        assert out.shape == (1, 43)

    def test_attention_maps_extracted(self, model):
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        _ = model(x)
        maps = model.get_attention_maps()
        assert len(maps) == SMALL_CFG.depth
        # Each map: (B, heads, 1+num_patches, 1+num_patches)
        assert maps[0].shape == (2, SMALL_CFG.num_heads, 197, 197)

    def test_positional_embedding_shape(self, model):
        pos = model.get_positional_embeddings()
        assert pos.shape == (196, SMALL_CFG.embed_dim)

    def test_parameter_count_positive(self, model):
        assert model.count_parameters() > 0

    def test_gradient_flows(self, model):
        """Ensure backward pass completes without error."""
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_different_num_classes(self):
        cfg = ViTConfig(num_classes=10, embed_dim=64, depth=2, num_heads=4)
        model = build_vit(cfg)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 10)

    def test_patch_size_32(self):
        cfg = ViTConfig(patch_size=32, embed_dim=64, depth=2, num_heads=4)
        model = build_vit(cfg)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, cfg.num_classes)
