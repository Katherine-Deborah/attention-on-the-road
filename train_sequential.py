"""
Watches for ResNet training to finish, then automatically starts ViT training.
Run this in the background while ResNet is already training.

Completion is detected by the presence of results/resnet_history.json,
which train.py writes only after the final epoch.
"""
import time
from pathlib import Path

RESNET_DONE_MARKER = Path("results/resnet_history.json")
POLL_INTERVAL = 60  # seconds

print("Watching for ResNet training to complete...")

while not RESNET_DONE_MARKER.exists():
    print(f"  ResNet still training — checking again in {POLL_INTERVAL}s")
    time.sleep(POLL_INTERVAL)

print("ResNet training complete. Starting ViT training now...")

# Import here so GPU memory from ResNet is fully released first
import torch
torch.cuda.empty_cache()

from src.train import train
train(model_type="vit")

print("ViT training complete.")
