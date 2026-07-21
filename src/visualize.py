"""
Attention map visualization for the trained ViT.

Generates:
  1. Attention overlay grid — CLS token attention over test images
  2. Multi-layer comparison — how attention sharpens through depth
  3. Per-head visualization — what each of the 8 heads attends to
  4. Positional embedding similarity heatmap — shows learned spatial structure

The "wow factor" for the README. Run after training.
"""
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# Core extraction
# ─────────────────────────────────────────────────────────────────────────────

_UNNORM = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
)


def _to_display(tensor: torch.Tensor) -> np.ndarray:
    """Un-normalize a (3,H,W) tensor to a displayable (H,W,3) uint8 array."""
    img = _UNNORM(tensor.cpu()).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def get_cls_attention(model, image: torch.Tensor, layer_idx: int = -1) -> np.ndarray:
    """
    Run a forward pass and extract the CLS token's attention over patches
    from the specified Transformer block.

    Args:
        model:     trained VisionTransformer
        image:     (3, H, W) normalised tensor (no batch dim)
        layer_idx: which block to extract from (-1 = last block)

    Returns:
        attention map upsampled to (H, W), values in [0, 1]
    """
    model.eval()
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(next(model.parameters()).device))

    attn_list = model.get_attention_maps()           # list[Tensor(1,H,N,N)]
    attn = attn_list[layer_idx]                      # (1, num_heads, N, N)
    attn = attn.mean(dim=1)                          # average over heads -> (1, N, N)
    cls_attn = attn[0, 0, 1:]                        # CLS->patches: (num_patches,)

    h = w = int(cls_attn.shape[0] ** 0.5)
    cls_attn = cls_attn.reshape(h, w).unsqueeze(0).unsqueeze(0)  # (1,1,h,w)

    _, _, H, W = image.shape if image.dim() == 4 else (None, None, *image.shape[-2:])
    img_h, img_w = image.shape[-2], image.shape[-1]
    attn_up = F.interpolate(cls_attn, size=(img_h, img_w), mode="bilinear",
                            align_corners=False)
    attn_np = attn_up.squeeze().cpu().numpy()
    # Normalize to [0, 1]
    attn_np = (attn_np - attn_np.min()) / (attn_np.max() - attn_np.min() + 1e-8)
    return attn_np


def attention_rollout(model, image: torch.Tensor) -> np.ndarray:
    """
    Attention rollout (Abnar & Zuidema, 2020): compose per-layer CLS attention
    across the whole network, accounting for the residual stream that raw
    single-layer attention ignores.

    At each block, attention is mixed 50/50 with identity (the residual
    connection lets information skip the attention op) and row-renormalized,
    then composed across blocks via matrix multiplication from the first
    block to the last:

        A_hat_l = 0.5 * mean_heads(A_l) + 0.5 * I
        A_hat_l = A_hat_l / A_hat_l.sum(dim=-1, keepdim=True)
        rollout = A_hat_L @ ... @ A_hat_2 @ A_hat_1

    Args:
        model: trained VisionTransformer
        image: (3, H, W) normalised tensor (no batch dim)

    Returns:
        attention map upsampled to (H, W), values in [0, 1]
    """
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(device))

    attn_list = model.get_attention_maps()   # list[depth] of (1, heads, N, N)
    n = attn_list[0].shape[-1]
    identity = torch.eye(n, device=attn_list[0].device)

    rollout = torch.eye(n, device=attn_list[0].device)
    for attn in attn_list:                    # first block -> last block
        attn_avg = attn.mean(dim=1)[0]        # (N, N) avg over heads
        attn_avg = 0.5 * attn_avg + 0.5 * identity
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        rollout = attn_avg @ rollout

    cls_attn = rollout[0, 1:]                 # composed CLS -> patches
    h = w = int(cls_attn.shape[0] ** 0.5)
    cls_attn = cls_attn.reshape(h, w).unsqueeze(0).unsqueeze(0)

    img_h, img_w = image.shape[-2], image.shape[-1]
    attn_up = F.interpolate(cls_attn, size=(img_h, img_w), mode="bilinear",
                            align_corners=False)
    attn_np = attn_up.squeeze().cpu().numpy()
    attn_np = (attn_np - attn_np.min()) / (attn_np.max() - attn_np.min() + 1e-8)
    return attn_np


# ─────────────────────────────────────────────────────────────────────────────
# 1. Attention overlay grid
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_grid(
    model,
    images: List[torch.Tensor],
    labels: List[int],
    preds: List[int],
    class_names: Optional[List[str]] = None,
    save_path: str = "results/attention_maps.png",
    layer_idx: int = -1,
):
    """
    For each image: show original | attention map | overlay side by side.
    Images are arranged in a vertical stack.
    """
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"ViT Attention Maps (Layer {layer_idx}, avg over heads)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for i, (img, label, pred) in enumerate(zip(images, labels, preds)):
        display = _to_display(img)
        attn = get_cls_attention(model, img, layer_idx=layer_idx)

        true_name = class_names[label] if class_names else str(label)
        pred_name = class_names[pred] if class_names else str(pred)
        correct = "OK" if label == pred else "X"
        title = f"{correct} True: {true_name} | Pred: {pred_name}"

        axes[i][0].imshow(display)
        axes[i][0].set_title("Original" if i == 0 else "", fontsize=9)
        axes[i][0].axis("off")

        axes[i][1].imshow(attn, cmap="inferno")
        axes[i][1].set_title("Attention" if i == 0 else "", fontsize=9)
        axes[i][1].axis("off")

        axes[i][2].imshow(display)
        axes[i][2].imshow(attn, cmap="inferno", alpha=0.55)
        axes[i][2].set_title("Overlay" if i == 0 else "", fontsize=9)
        axes[i][2].set_xlabel(title, fontsize=8)
        axes[i][2].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Attention grid -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Multi-layer attention comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_by_layer(
    model,
    image: torch.Tensor,
    save_path: str = "results/attention_by_layer.png",
):
    """
    Show CLS attention at every Transformer block for a single image.
    Demonstrates how attention sharpens from diffuse (early) to focused (late).
    """
    model.eval()
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(next(model.parameters()).device))

    attn_list = model.get_attention_maps()
    depth = len(attn_list)
    display = _to_display(image)

    fig, axes = plt.subplots(1, depth + 1, figsize=(4 * (depth + 1), 4))
    fig.suptitle("Attention Evolution Through Layers", fontsize=13, fontweight="bold")

    axes[0].imshow(display)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")

    for idx, attn_raw in enumerate(attn_list):
        attn = attn_raw.mean(dim=1)                  # avg heads
        cls_attn = attn[0, 0, 1:]
        h = w = int(cls_attn.shape[0] ** 0.5)
        cls_attn = cls_attn.reshape(h, w).unsqueeze(0).unsqueeze(0)
        img_h, img_w = image.shape[-2], image.shape[-1]
        attn_up = F.interpolate(cls_attn, (img_h, img_w), mode="bilinear",
                                align_corners=False).squeeze().cpu().numpy()
        attn_up = (attn_up - attn_up.min()) / (attn_up.max() - attn_up.min() + 1e-8)

        ax = axes[idx + 1]
        ax.imshow(display)
        ax.imshow(attn_up, cmap="inferno", alpha=0.55)
        ax.set_title(f"Layer {idx + 1}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Attention by layer -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Per-head visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_per_head(
    model,
    image: torch.Tensor,
    layer_idx: int = -1,
    save_path: str = "results/attention_per_head.png",
):
    """
    Show what each individual attention head attends to at a given layer.
    Different heads specialize: edges, color regions, semantic parts, etc.
    """
    model.eval()
    with torch.no_grad():
        _ = model(image.unsqueeze(0).to(next(model.parameters()).device))

    attn_list = model.get_attention_maps()
    attn = attn_list[layer_idx]             # (1, num_heads, N, N)
    num_heads = attn.shape[1]
    display = _to_display(image)
    img_h, img_w = image.shape[-2], image.shape[-1]

    ncols = min(num_heads, 4)
    nrows = (num_heads + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    fig.suptitle(f"Per-Head Attention (Layer {layer_idx})", fontsize=13,
                 fontweight="bold")

    for h in range(num_heads):
        cls_attn = attn[0, h, 0, 1:]       # CLS attending to patches
        g = int(cls_attn.shape[0] ** 0.5)
        cls_attn = cls_attn.reshape(g, g).unsqueeze(0).unsqueeze(0)
        attn_up = F.interpolate(cls_attn, (img_h, img_w), mode="bilinear",
                                align_corners=False).squeeze().cpu().numpy()
        attn_up = (attn_up - attn_up.min()) / (attn_up.max() - attn_up.min() + 1e-8)

        axes[h].imshow(display)
        axes[h].imshow(attn_up, cmap="inferno", alpha=0.55)
        axes[h].set_title(f"Head {h + 1}", fontsize=9)
        axes[h].axis("off")

    # Hide unused axes
    for j in range(num_heads, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Per-head attention -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Positional embedding cosine similarity
# ─────────────────────────────────────────────────────────────────────────────

def plot_pos_embed_similarity(
    model,
    save_path: str = "results/pos_embed_similarity.png",
):
    """
    Compute pairwise cosine similarity between learned positional embeddings.

    If the model has learned meaningful spatial structure, patches that are
    physically close should have higher cosine similarity.
    Expected output: a block-diagonal / spatially smooth 196×196 heatmap.
    """
    pos_embed = model.get_positional_embeddings()   # (num_patches, embed_dim)
    # Normalize each embedding vector to unit length
    norms = pos_embed.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pos_embed_norm = pos_embed / norms
    sim = (pos_embed_norm @ pos_embed_norm.T).cpu().numpy()  # (N, N)

    n = pos_embed.shape[0]
    grid = int(n ** 0.5)   # e.g. 14 for 196 patches

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim, cmap="RdYlBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"Positional Embedding Cosine Similarity ({grid}×{grid} patches)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Patch index")
    ax.set_ylabel("Patch index")

    # Add grid lines every `grid` patches to show row boundaries
    for tick in range(0, n, grid):
        ax.axhline(tick - 0.5, color="white", linewidth=0.5, alpha=0.4)
        ax.axvline(tick - 0.5, color="white", linewidth=0.5, alpha=0.4)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Positional embedding similarity -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Attention rollout grid
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_rollout(
    model,
    images: List[torch.Tensor],
    labels: List[int],
    preds: List[int],
    class_names: Optional[List[str]] = None,
    save_path: str = "results/attention_rollout.png",
):
    """
    Same layout as plot_attention_grid, but using attention rollout (composed
    across all layers) instead of a single layer's raw CLS attention.
    """
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        "ViT Attention Rollout (composed across all layers)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for i, (img, label, pred) in enumerate(zip(images, labels, preds)):
        display = _to_display(img)
        attn = attention_rollout(model, img)

        true_name = class_names[label] if class_names else str(label)
        pred_name = class_names[pred] if class_names else str(pred)
        correct = "OK" if label == pred else "X"
        title = f"{correct} True: {true_name} | Pred: {pred_name}"

        axes[i][0].imshow(display)
        axes[i][0].set_title("Original" if i == 0 else "", fontsize=9)
        axes[i][0].axis("off")

        axes[i][1].imshow(attn, cmap="inferno")
        axes[i][1].set_title("Rollout" if i == 0 else "", fontsize=9)
        axes[i][1].axis("off")

        axes[i][2].imshow(display)
        axes[i][2].imshow(attn, cmap="inferno", alpha=0.55)
        axes[i][2].set_title("Overlay" if i == 0 else "", fontsize=9)
        axes[i][2].set_xlabel(title, fontsize=8)
        axes[i][2].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Attention rollout grid -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from src.config import ViTConfig
    from src.vit import build_vit
    from src.dataset import get_datasets

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/vit_best.pth")
    parser.add_argument("--n_images", type=int, default=8)
    args = parser.parse_args()

    cfg = ViTConfig()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = build_vit(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint (val_acc={ckpt['val_acc']:.4f})")

    _, _, test_ds = get_datasets(cfg.data_root, cfg.image_size)

    # Sample diverse images
    indices = list(range(0, len(test_ds), max(1, len(test_ds) // args.n_images)))
    images, labels = [], []
    for idx in indices[:args.n_images]:
        img, lbl = test_ds[idx]
        images.append(img)
        labels.append(lbl)

    model.eval()
    with torch.no_grad():
        batch = torch.stack(images).to(device)
        preds = model(batch).argmax(dim=1).cpu().tolist()

    plot_attention_grid(model, images, labels, preds,
                        save_path="results/attention_maps.png")
    plot_attention_by_layer(model, images[0],
                            save_path="results/attention_by_layer.png")
    plot_attention_per_head(model, images[0],
                            save_path="results/attention_per_head.png")
    plot_attention_rollout(model, images, labels, preds,
                           save_path="results/attention_rollout.png")
    plot_pos_embed_similarity(model,
                              save_path="results/pos_embed_similarity.png")
