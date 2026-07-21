"""
Run all post-training analysis in sequence:
  1. Evaluate ViT on test set
  2. Evaluate ResNet on test set
  3. Plot training curves (both models)
  4. Generate all attention visualizations
  5. Ablation: patch size
  6. Ablation: depth
"""
import json
import torch
from pathlib import Path
from src.config import ViTConfig, ResNetConfig
from src.vit import build_vit
from src.baseline import build_resnet_baseline
from src.dataset import get_datasets, get_dataloaders
from src.evaluate import evaluate, plot_training_curves, benchmark_latency
from src.visualize import (
    plot_attention_grid,
    plot_attention_by_layer,
    plot_attention_per_head,
    plot_attention_rollout,
    plot_pos_embed_similarity,
)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device: {device}\n")

# ── 1 & 2. Evaluate both models ────────────────────────────────────────────

for model_type in ["vit", "resnet"]:
    print(f"=== Evaluating {model_type.upper()} ===")
    if model_type == "vit":
        cfg = ViTConfig()
        model = build_vit(cfg).to(device)
    else:
        cfg = ResNetConfig()
        model = build_resnet_baseline(cfg.num_classes, pretrained=False).to(device)

    ckpt_path = Path(cfg.checkpoint_dir) / f"{model_type}_best.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"  Loaded {ckpt_path} (val_acc={ckpt['val_acc']:.4f})")

    _, _, test_loader = get_dataloaders(
        data_root=cfg.data_root,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    evaluate(model, test_loader, device, results_dir=cfg.results_dir, prefix=model_type)

    latency = benchmark_latency(model, device, input_size=(3, cfg.image_size, cfg.image_size))
    print(f"  latency (batch=1): {latency['mean_latency_ms']:.2f} ms  ({latency['fps']:.1f} FPS)")
    with open(Path(cfg.results_dir) / f"{model_type}_latency.json", "w") as f:
        json.dump(latency, f, indent=2)
    print()

# ── 3. Training curves ─────────────────────────────────────────────────────

print("=== Training Curves ===")
plot_training_curves(results_dir="results")
print()

# ── 4. Visualizations (ViT only) ───────────────────────────────────────────

print("=== Attention Visualizations ===")
cfg = ViTConfig()
model = build_vit(cfg).to(device)
ckpt = torch.load("checkpoints/vit_best.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

_, _, test_ds = get_datasets(cfg.data_root, cfg.image_size)

# Sample 8 images spread across the test set
n_images = 8
indices = list(range(0, len(test_ds), max(1, len(test_ds) // n_images)))[:n_images]
images, labels = [], []
for idx in indices:
    img, lbl = test_ds[idx]
    images.append(img)
    labels.append(lbl)

with torch.no_grad():
    batch = torch.stack(images).to(device)
    preds = model(batch).argmax(dim=1).cpu().tolist()

plot_attention_grid(model, images, labels, preds, save_path="results/attention_maps.png")
plot_attention_by_layer(model, images[0], save_path="results/attention_by_layer.png")
plot_attention_per_head(model, images[0], save_path="results/attention_per_head.png")
plot_attention_rollout(model, images, labels, preds, save_path="results/attention_rollout.png")
plot_pos_embed_similarity(model, save_path="results/pos_embed_similarity.png")
print()

print("Eval + visualizations complete. Check results/")
print("Run ablations separately:")
print("  python -m experiments.ablation_patch_size")
print("  python -m experiments.ablation_depth")
