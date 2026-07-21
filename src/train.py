"""
Unified training loop for ViT and ResNet-18.

Features:
  - AdamW optimizer
  - Cosine LR schedule with linear warmup (warmup_epochs epochs)
  - Label smoothing cross-entropy
  - Per-epoch logging to JSON (for plotting later)
  - Best-val-accuracy checkpoint saving
  - GPU support via device auto-detection
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from src.config import ResNetConfig, ViTConfig
from src.baseline import build_resnet_baseline
from src.dataset import get_dataloaders
from src.sam import SAM, disable_running_stats, enable_running_stats
from src.vit import build_vit


# ─────────────────────────────────────────────────────────────────────────────
# LR schedule: linear warmup → cosine decay
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    """
    Linear warmup for warmup_epochs, then cosine annealing to epoch total_epochs.

    Why warmup? Large learning rates at the start destabilize attention layers.
    Gradual increase lets the model settle before full-speed training.
    """
    warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup_epochs,
        eta_min=1e-6,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


# ─────────────────────────────────────────────────────────────────────────────
# One epoch: train or validate
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, leave=False, desc="train" if training else "val"):
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                if isinstance(optimizer, SAM):
                    # SAM: two forward+backward passes per batch.
                    # Pass 1 (loss above) finds the ascent direction; no grad
                    # clipping here — first_step normalizes the gradient anyway.
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.first_step(zero_grad=True)
                    # Pass 2: gradient at the perturbed (worst-case) weights.
                    # BN running stats must not update here — they'd absorb
                    # activation statistics of the perturbed weights.
                    disable_running_stats(model)
                    criterion(model(images), labels).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.second_step(zero_grad=True)
                    enable_running_stats(model)
                else:
                    optimizer.zero_grad()
                    loss.backward()
                    # Gradient clipping prevents exploding gradients in attention layers
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helper
# ─────────────────────────────────────────────────────────────────────────────

def _make_checkpoint(epoch, model, optimizer, val_acc, best_val_acc, history, cfg):
    """Build the checkpoint dict used by both _latest.pth and _best.pth saves."""
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_acc": val_acc,            # this epoch's val_acc
        "best_val_acc": best_val_acc,  # true running best through this epoch
        "history": history,            # accumulated history so far
        "cfg": cfg,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train(model_type: str = "vit", cfg=None, resume: bool = False, run_name: str = None):
    """
    Train a model from config.

    Args:
        model_type: "vit" or "resnet"
        cfg:        ViTConfig or ResNetConfig instance
        resume:     if True, load the existing best checkpoint and continue
        run_name:   unique name for checkpoint files (defaults to model_type).
                    Ablation runs pass e.g. "ablation_depth_4" so each config
                    gets its own checkpoint and they don't overwrite each other.
    """
    if cfg is None:
        cfg = ViTConfig() if model_type == "vit" else ResNetConfig()
    if run_name is None:
        run_name = model_type

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[train] device={device}  model={model_type}  run={run_name}  epochs={cfg.epochs}")

    # ── Data ──────────────────────────────────────────────────────────
    train_loader, val_loader, _ = get_dataloaders(
        data_root=cfg.data_root,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    # ── Model ─────────────────────────────────────────────────────────
    if model_type == "vit":
        model = build_vit(cfg)
    else:
        model = build_resnet_baseline(cfg.num_classes, pretrained=cfg.pretrained)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] parameters: {n_params:,}")

    # ── Optimizer & scheduler ─────────────────────────────────────────
    if getattr(cfg, "use_sam", False):
        # SAM wraps AdamW; two fwd+bwd passes per batch => ~2x epoch time
        optimizer = SAM(
            model.parameters(),
            AdamW,
            rho=cfg.sam_rho,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        print(f"[train] SAM enabled (rho={cfg.sam_rho}) — expect ~2x epoch time")
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
    scheduler = build_scheduler(optimizer, cfg.warmup_epochs, cfg.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    # Unsmoothed criterion for val loss only, so val_loss is directly
    # comparable across runs/configs regardless of label_smoothing.
    val_criterion = nn.CrossEntropyLoss()

    # ── Checkpoint & results dirs ─────────────────────────────────────
    ckpt_dir = Path(cfg.checkpoint_dir)
    res_dir = Path(cfg.results_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    start_epoch = 1
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    # ── Resume from checkpoint ────────────────────────────────────────
    if resume:
        # Prefer latest (tracks every epoch) over best (only saved on improvement)
        ckpt_path = ckpt_dir / f"{run_name}_latest.pth"
        if not ckpt_path.exists():
            ckpt_path = ckpt_dir / f"{run_name}_best.pth"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            best_val_acc = ckpt["best_val_acc"]
            history = ckpt.get("history", history)
            start_epoch = ckpt["epoch"] + 1
            # Fast-forward scheduler to the correct step
            for _ in range(ckpt["epoch"]):
                scheduler.step()
            print(
                f"[train] resumed from epoch {ckpt['epoch']} "
                f"(val_acc={ckpt['val_acc']:.4f}, best_val_acc={best_val_acc:.4f})"
            )
        else:
            print(f"[train] no checkpoint found at {ckpt_path}, starting fresh")

    # ── Training loop ─────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, val_criterion, optimizer, device, training=False
        )
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.2e} | {elapsed:.1f}s"
        )

        is_new_best = val_acc > best_val_acc
        if is_new_best:
            best_val_acc = val_acc

        # Always save latest checkpoint (enables reliable resume)
        torch.save(
            _make_checkpoint(epoch, model, optimizer, val_acc, best_val_acc, history, cfg),
            ckpt_dir / f"{run_name}_latest.pth",
        )

        # Save best checkpoint separately
        if is_new_best:
            ckpt_path = ckpt_dir / f"{run_name}_best.pth"
            torch.save(
                _make_checkpoint(epoch, model, optimizer, val_acc, best_val_acc, history, cfg),
                ckpt_path,
            )
            print(f"  ** new best val_acc={val_acc:.4f} -> saved {ckpt_path}")

    # Save training history for plotting
    history_path = res_dir / f"{run_name}_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[train] done. best val_acc={best_val_acc:.4f}")
    print(f"[train] history saved to {history_path}")

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["vit", "resnet"], default="vit")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run_name", type=str, default=None,
                        help="checkpoint/history file prefix (defaults to --model)")
    # ViT-only improvements (roadmap §5)
    parser.add_argument("--conv_stem", action="store_true",
                        help="use ConvStemEmbedding instead of plain patch projection")
    parser.add_argument("--sam", action="store_true",
                        help="wrap AdamW in SAM (~2x epoch time)")
    args = parser.parse_args()

    cfg = ViTConfig() if args.model == "vit" else ResNetConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.conv_stem:
        cfg.use_conv_stem = True
    if args.sam:
        cfg.use_sam = True

    train(model_type=args.model, cfg=cfg, resume=args.resume, run_name=args.run_name)
