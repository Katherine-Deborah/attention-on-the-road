"""
Ablation: effect of patch size on ViT accuracy and training time.

Sweeps P = 8, 16, 32.

  P=8  -> 784 patches, fine-grained, slow O(N^2) attention
  P=16 -> 196 patches, standard ViT-B setting
  P=32 ->  49 patches, fast, coarse

Resume-safe: results are saved after each config completes.
If interrupted, re-running this script skips already-finished configs.

Run: python -m experiments.ablation_patch_size
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import ViTConfig
from src.train import train

PARTIAL_RESULTS_PATH = Path("results/ablation_patch_size_partial.json")
FINAL_RESULTS_PATH   = Path("results/ablation_patch_size.json")


def _load_partial():
    """Load already-completed results (keyed by patch_size)."""
    if PARTIAL_RESULTS_PATH.exists():
        with open(PARTIAL_RESULTS_PATH) as f:
            data = json.load(f)
        done = {r["patch_size"] for r in data}
        print(f"[ablation] Resuming — already done: patch sizes {sorted(done)}")
        return data, done
    return [], set()


def _save_partial(results):
    PARTIAL_RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(PARTIAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)


def run_ablation(patch_sizes=(8, 16, 32), epochs=20):
    results, done = _load_partial()

    for ps in patch_sizes:
        if ps in done:
            print(f"\n[ablation] Skipping patch_size={ps} (already complete)")
            continue

        print(f"\n{'='*60}")
        print(f"  Patch size = {ps}")
        print(f"{'='*60}")

        run_name = f"ablation_patch_{ps}"
        cfg = ViTConfig(
            patch_size=ps,
            epochs=epochs,
            embed_dim=128,
            depth=4,
            num_heads=4,
            mlp_dim=256,
        )

        # Resume within this config if a checkpoint already exists
        ckpt_exists = (Path(cfg.checkpoint_dir) / f"{run_name}_latest.pth").exists()

        t0 = time.time()
        _, history = train(model_type="vit", cfg=cfg, resume=ckpt_exists, run_name=run_name)
        elapsed = time.time() - t0

        best_val_acc = max(history["val_acc"])
        results.append({
            "patch_size": ps,
            "best_val_acc": best_val_acc,
            "training_time_s": elapsed,
            "num_patches": cfg.num_patches,
        })
        print(f"  patch_size={ps}  best_val_acc={best_val_acc:.4f}  time={elapsed:.0f}s")

        # Save immediately after each config completes
        _save_partial(results)
        print(f"  [ablation] progress saved -> {PARTIAL_RESULTS_PATH}")

    # Write final results
    with open(FINAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ablation] All configs done. Results -> {FINAL_RESULTS_PATH}")

    _plot(results, Path("results/ablation_patch.png"))
    return results


def _plot(results, save_path):
    patch_sizes = [r["patch_size"] for r in results]
    accs = [r["best_val_acc"] * 100 for r in results]
    times = [r["training_time_s"] / 60 for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Ablation: Patch Size", fontsize=13, fontweight="bold")

    bars = axes[0].bar([str(p) for p in patch_sizes], accs,
                       color=["#60a5fa", "#fb923c", "#34d399"])
    axes[0].set_xlabel("Patch Size (P)")
    axes[0].set_ylabel("Best Val Accuracy (%)")
    axes[0].set_title("Accuracy vs Patch Size")
    axes[0].set_ylim(0, 100)
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{acc:.1f}%", ha="center", fontsize=10, fontweight="bold")

    axes[1].plot([str(p) for p in patch_sizes], times, marker="o",
                 color="#a78bfa", linewidth=2, markersize=8)
    axes[1].set_xlabel("Patch Size (P)")
    axes[1].set_ylabel("Training Time (min)")
    axes[1].set_title("Training Time vs Patch Size")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Ablation plot -> {save_path}")


if __name__ == "__main__":
    run_ablation(patch_sizes=[8, 16, 32], epochs=20)
