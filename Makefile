.PHONY: install download-data train-vit train-resnet evaluate visualize \
        ablation test clean

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Data ──────────────────────────────────────────────────────────────────────
# GTSRB downloads automatically the first time you train.
# This target forces a download so you can verify it works before training.
download-data:
	python -c "from torchvision.datasets import GTSRB; \
	           GTSRB(root='data', split='train', download=True); \
	           GTSRB(root='data', split='test',  download=True); \
	           print('GTSRB ready.')"

# ── Training ──────────────────────────────────────────────────────────────────
train-vit:
	python -m src.train --model vit

train-resnet:
	python -m src.train --model resnet

# Quick smoke-test: 3 epochs
train-vit-quick:
	python -m src.train --model vit --epochs 3

# ── Evaluation ────────────────────────────────────────────────────────────────
evaluate:
	python -c "\
import torch; \
from src.config import ViTConfig, ResNetConfig; \
from src.vit import build_vit; \
from src.baseline import build_resnet_baseline; \
from src.dataset import get_dataloaders; \
from src.evaluate import evaluate, plot_training_curves; \
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'); \
_, _, test_loader = get_dataloaders(); \
cfg = ViTConfig(); \
model = build_vit(cfg).to(device); \
ckpt = torch.load('checkpoints/vit_best.pth', map_location=device, weights_only=False); \
model.load_state_dict(ckpt['model_state']); \
print('=== ViT ==='); evaluate(model, test_loader, device, prefix='vit'); \
plot_training_curves()"

# ── Visualizations ────────────────────────────────────────────────────────────
visualize:
	python -m src.visualize --checkpoint checkpoints/vit_best.pth --n_images 8

# ── Ablations ─────────────────────────────────────────────────────────────────
ablation-patch:
	python -m experiments.ablation_patch_size

ablation-depth:
	python -m experiments.ablation_depth

ablation: ablation-patch ablation-depth

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	pytest tests/test_vit.py -v

test-all:
	pytest tests/ -v

# ── Misc ──────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
