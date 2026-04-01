"""
Ablation: effect of Transformer depth on ViT accuracy.

Sweeps depth = 2, 4, 6, 8.

Hypothesis: deeper = more capacity, but overfits faster on small datasets.
We expect an inverted-U shape for val accuracy vs depth.

Resume-safe: results are saved after each config completes.
If interrupted, re-running this script skips already-finished configs.

Run: python -m experiments.ablation_depth
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt

from src.config import ViTConfig
from src.train import train
from src.vit import build_vit

PARTIAL_RESULTS_PATH = Path("results/ablation_depth_partial.json")
FINAL_RESULTS_PATH   = Path("results/ablation_depth.json")


def _load_partial():
    """Load already-completed results (keyed by depth)."""
    if PARTIAL_RESULTS_PATH.exists():
        with open(PARTIAL_RESULTS_PATH) as f:
            data = json.load(f)
        done = {r["depth"] for r in data}
        print(f"[ablation] Resuming -- already done: depths {sorted(done)}")
        return data, done
    return [], set()


def _save_partial(results):
    PARTIAL_RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(PARTIAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)


def run_ablation(depths=(2, 4, 6, 8), epochs=20):
    results, done = _load_partial()

    for depth in depths:
        if depth in done:
            print(f"\n[ablation] Skipping depth={depth} (already complete)")
            continue

        print(f"\n{'='*60}")
        print(f"  Depth = {depth}")
        print(f"{'='*60}")

        run_name = f"ablation_depth_{depth}"
        cfg = ViTConfig(
            depth=depth,
            epochs=epochs,
            embed_dim=128,
            num_heads=4,
            mlp_dim=256,
        )
        n_params = build_vit(cfg).count_parameters()

        # Resume within this config if a checkpoint already exists
        ckpt_exists = (Path(cfg.checkpoint_dir) / f"{run_name}_latest.pth").exists()

        t0 = time.time()
        _, history = train(model_type="vit", cfg=cfg, resume=ckpt_exists, run_name=run_name)
        elapsed = time.time() - t0

        best_val_acc = max(history["val_acc"])
        results.append({
            "depth": depth,
            "best_val_acc": best_val_acc,
            "training_time_s": elapsed,
            "parameters": n_params,
        })
        print(f"  depth={depth}  params={n_params:,}  best_val_acc={best_val_acc:.4f}")

        # Save immediately after each config completes
        _save_partial(results)
        print(f"  [ablation] progress saved -> {PARTIAL_RESULTS_PATH}")

    # Write final results
    with open(FINAL_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ablation] All configs done. Results -> {FINAL_RESULTS_PATH}")

    _plot(results, Path("results/ablation_depth.png"))
    return results


def _plot(results, save_path):
    depths = [r["depth"] for r in results]
    accs = [r["best_val_acc"] * 100 for r in results]
    params = [r["parameters"] / 1e6 for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Ablation: Transformer Depth", fontsize=13, fontweight="bold")

    axes[0].plot([str(d) for d in depths], accs, marker="o",
                 color="#fb923c", linewidth=2, markersize=8)
    for d, acc in zip(depths, accs):
        axes[0].annotate(f"{acc:.1f}%", (str(d), acc),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=9)
    axes[0].set_xlabel("Depth (# Transformer Blocks)")
    axes[0].set_ylabel("Best Val Accuracy (%)")
    axes[0].set_title("Accuracy vs Depth")
    axes[0].set_ylim(0, 100)
    axes[0].grid(alpha=0.3)

    axes[1].bar([str(d) for d in depths], params, color="#a78bfa")
    axes[1].set_xlabel("Depth")
    axes[1].set_ylabel("Parameters (M)")
    axes[1].set_title("Model Size vs Depth")
    for i, (d, p) in enumerate(zip(depths, params)):
        axes[1].text(i, p + 0.05, f"{p:.1f}M", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Ablation plot -> {save_path}")


if __name__ == "__main__":
    run_ablation(depths=[2, 4, 6, 8], epochs=20)
