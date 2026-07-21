"""
Evaluation: accuracy, precision, recall, F1, confusion matrix, FPS.
"""
import json
import time
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names=None,
    results_dir: str = "results",
    prefix: str = "model",
) -> Dict:
    """
    Full evaluation pass.

    Returns a dict with: accuracy, top5_acc, per_class metrics,
    inference FPS, and saves confusion matrix plot.
    """
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    # Measure throughput over the full dataloader loop -- this includes image
    # decode/resize/normalize (done in the Dataset/DataLoader workers), so it
    # is dataloader throughput, not model-only inference latency. For a clean,
    # GPU-synced, batch-1 latency figure use benchmark_latency() below.
    total_images = 0
    t0 = time.time()

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluating"):
            images = images.to(device)
            logits = model(images)
            probs = logits.softmax(dim=-1).cpu()
            preds = probs.argmax(dim=-1)

            all_preds.append(preds)
            all_labels.append(labels)
            all_probs.append(probs)
            total_images += images.size(0)

    elapsed = time.time() - t0
    fps = total_images / elapsed

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    accuracy = (all_preds == all_labels).mean()
    top5_acc = top_k_accuracy_score(all_labels, all_probs, k=5)

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    results = {
        "accuracy": float(accuracy),
        "top5_accuracy": float(top5_acc),
        "fps": float(fps),
        "parameters": n_params,
        "per_class": report,
    }

    print(f"  accuracy:      {accuracy:.4f}")
    print(f"  top-5 acc:     {top5_acc:.4f}")
    print(f"  FPS:           {fps:.1f}")
    print(f"  parameters:    {n_params:,}")

    # ── Save confusion matrix ─────────────────────────────────────────
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(all_labels, all_preds)
    _plot_confusion_matrix(cm, class_names, res_dir / f"{prefix}_confusion_matrix.png")

    # Save raw results
    results_path = res_dir / f"{prefix}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  results -> {results_path}")

    return results


def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    input_size: tuple = (3, 224, 224),
    batch_size: int = 1,
    num_warmup: int = 10,
    num_iters: int = 100,
) -> Dict:
    """
    Model-only inference latency benchmark.

    Unlike evaluate()'s FPS figure, this excludes data loading entirely (runs
    on a random on-device dummy tensor), synchronizes CUDA around each timed
    call, and discards warmup iterations -- so it measures the model, not the
    dataloader.

    Returns a dict with batch_size, mean/p50/p95 latency in ms, and fps
    (throughput implied by mean batch-1 latency).
    """
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    model.eval()
    dummy = torch.randn(batch_size, *input_size, device=device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy)
        _sync()

        latencies = []
        for _ in range(num_iters):
            _sync()
            t0 = time.perf_counter()
            _ = model(dummy)
            _sync()
            latencies.append(time.perf_counter() - t0)

    latencies_ms = np.array(latencies) * 1000
    mean_ms = float(latencies_ms.mean())

    return {
        "batch_size": batch_size,
        "mean_latency_ms": mean_ms,
        "p50_latency_ms": float(np.percentile(latencies_ms, 50)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "fps": float(1000.0 / mean_ms * batch_size),
    }


def _plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save a normalized confusion matrix heatmap."""
    # Normalize by row (true label)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    n = len(cm)
    fig_size = max(10, n // 2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    sns.heatmap(
        cm_norm,
        annot=(n <= 20),          # skip per-cell numbers if >20 classes (too small)
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names if class_names else True,
        yticklabels=class_names if class_names else True,
        ax=ax,
        square=True,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix (normalized)", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  confusion matrix -> {save_path}")


def plot_training_curves(results_dir: str = "results"):
    """
    Load vit_history.json and resnet_history.json,
    plot train/val loss and accuracy side by side for both models.
    """
    res_dir = Path(results_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves: ViT vs ResNet-18", fontsize=14, fontweight="bold")

    colors = {"vit": ("#60a5fa", "#fb923c"), "resnet": ("#34d399", "#f472b6")}
    labels = {"vit": "ViT (scratch)", "resnet": "ResNet-18 (pretrained)"}

    for model_name in ["vit", "resnet"]:
        hist_path = res_dir / f"{model_name}_history.json"
        if not hist_path.exists():
            continue
        with open(hist_path) as f:
            h = json.load(f)

        epochs = range(1, len(h["train_loss"]) + 1)
        c_train, c_val = colors[model_name]
        label = labels[model_name]

        axes[0].plot(epochs, h["train_loss"], color=c_train, linestyle="--",
                     label=f"{label} train", alpha=0.8)
        axes[0].plot(epochs, h["val_loss"], color=c_train, linestyle="-",
                     label=f"{label} val")

        axes[1].plot(epochs, h["train_acc"], color=c_val, linestyle="--",
                     label=f"{label} train", alpha=0.8)
        axes[1].plot(epochs, h["val_acc"], color=c_val, linestyle="-",
                     label=f"{label} val")

    for ax, ylabel, title in zip(
        axes,
        ["Loss", "Accuracy"],
        ["Loss per Epoch", "Accuracy per Epoch"],
    ):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = res_dir / "training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves -> {out}")
