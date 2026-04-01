# Attention on the Road

A Vision Transformer (ViT) built entirely from scratch in PyTorch and trained on GTSRB traffic sign classification — no pretrained ViT weights, no wrapper libraries. Compared against a ResNet-18 CNN baseline with full attention map visualizations and ablation studies.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.5.1%2Bcu121-orange)
![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Attention Maps

The model learns to focus on the sign symbol — not the background — using no spatial supervision, only classification labels.

![Attention Maps](results/attention_maps.png)

### Attention Sharpens Through Layers

Early layers attend broadly. By layer 6, attention collapses onto the sign itself.

![Attention by Layer](results/attention_by_layer.png)

### Per-Head Specialization

Each of the 8 attention heads learns different spatial patterns.

![Per-Head Attention](results/attention_per_head.png)

### Learned Positional Structure

The model learns that nearby patches belong together — with no positional supervision.

![Positional Embedding Similarity](results/pos_embed_similarity.png)

---

## Architecture

The ViT splits each 224×224 image into 196 non-overlapping 16×16 patches, embeds them linearly, then processes the full sequence with a Transformer encoder.

```
Image (224x224x3)
  |  PatchEmbedding (Conv2d P=16, stride=16)
(196 patches, D=256)
  |  Prepend [CLS] token
(197 tokens, D=256)
  |  + Learnable Positional Embeddings
  |  Dropout
  |  TransformerBlock x 6
     |-- LayerNorm -> MultiHeadSelfAttention (8 heads) -> Residual
     +-- LayerNorm -> MLP (D->512->D, GELU) -> Residual
  |  LayerNorm
  |  Extract [CLS] token
(D=256)
  |  Linear head
(43 classes)
```

Every component — PatchEmbedding, MultiHeadSelfAttention, TransformerBlock, positional embeddings, CLS token — is implemented from scratch in `src/vit.py`.

---

## Results

### ViT vs ResNet-18 on GTSRB Test Set

| Model | Params | Test Acc | Top-5 Acc | FPS |
|---|---|---|---|---|
| ResNet-18 (pretrained ImageNet) | 11.2M | **97.10%** | 99.73% | 309 |
| ViT from scratch (this repo) | 3.4M | 86.25% | 97.44% | 322 |
| Random baseline | — | 2.3% | 11.6% | — |

The 10-point gap reflects a fundamental property of Vision Transformers: without the inductive biases CNNs have (translation invariance, locality), ViTs need large-scale pretraining to match CNNs on small datasets. The original ViT paper shows the same pattern. The ViT's val accuracy reached **99.47%** — it learned the training distribution well, but ResNet's pretrained features generalize better to GTSRB's harder test conditions.

### Training Curves

![Training Curves](results/training_curves.png)

### Confusion Matrices

ViT | ResNet-18
---|---
![ViT Confusion Matrix](results/vit_confusion_matrix.png) | ![ResNet Confusion Matrix](results/resnet_confusion_matrix.png)

---

## Ablation Studies

### Patch Size (P = 8, 16, 32)

Tests whether patch granularity matters. P=8 gives 784 patches (fine-grained, slow O(N²) attention); P=32 gives only 49 patches (coarse, fast).

![Ablation Patch Size](results/ablation_patch.png)

### Transformer Depth (depth = 2, 4, 6, 8)

Tests the capacity vs overfitting tradeoff. Hypothesis: an inverted-U shape — too shallow underfits, too deep overfits on GTSRB's ~24K training images.

![Ablation Depth](results/ablation_depth.png)

---

## Key Findings

- **ViT from scratch reached 86.25% vs ResNet-18's 97.10%** — pretrained ImageNet weights give CNNs a massive head-start on small datasets. The ViT saw only ~24K images; ResNet effectively saw 1.2M during pretraining.
- **The val/test gap (99.47% → 86.25%) quantifies what inductive bias means in practice.** ResNet handles GTSRB's test-set domain shift (different lighting, weather, blur) better because translation invariance is baked into every convolutional layer.
- **Attention maps show genuine visual understanding** — the model attends to sign symbols, not backgrounds, using only classification supervision. Early layers are diffuse; later layers are sharply focused.
- **Learned positional embeddings exhibit spatial structure** — patches that are physically adjacent have higher cosine similarity, a property the model learned entirely from data.
- **ViT is 3.3x smaller than ResNet-18** (3.4M vs 11.2M params) and slightly faster at inference (322 vs 309 FPS) despite lower accuracy.

---

## Design Decisions

| Decision | Why |
|---|---|
| From scratch, not `lucidrains/vit-pytorch` | Demonstrates understanding of every component |
| Pre-norm (LN before attention/MLP) | More stable gradients; standard in modern ViTs post the original paper |
| Conv2d as patch embedding | Mathematically equivalent to linear projection but faster via CUDA kernels |
| AdamW + cosine decay + 5-epoch warmup | Warmup prevents attention layers from destabilizing on random init |
| Label smoothing = 0.1 | Reduces overconfident predictions; GTSRB has class imbalance |
| Stratified train/val split | Ensures rare classes are represented proportionally in every split |
| GTSRB over LISA | Auto-downloads via torchvision; 43 classes, real-world domain shift in test set |

---

## Quick Start

```bash
pip install -r requirements.txt

# Download GTSRB (~250MB, auto via torchvision)
python -c "from src.dataset import get_datasets; get_datasets('data', 224)"

# Train
python -m src.train --model resnet
python -m src.train --model vit

# Resume if interrupted
python -m src.train --model vit --resume

# Evaluate
python run_all_analysis.py

# Ablations
python -m experiments.ablation_patch_size
python -m experiments.ablation_depth
```

---

## Project Structure

```
attention-on-the-road/
|-- src/
|   |-- config.py          # all hyperparams as dataclasses
|   |-- dataset.py         # GTSRB loader + stratified splits
|   |-- vit.py             # ViT from scratch (the main work)
|   |-- baseline.py        # ResNet-18 wrapper
|   |-- train.py           # unified training loop w/ resume
|   |-- evaluate.py        # metrics, confusion matrix, FPS
|   +-- visualize.py       # attention map extraction + plots
|-- experiments/
|   |-- ablation_patch_size.py   # sweep P = 8, 16, 32
|   +-- ablation_depth.py        # sweep depth = 2, 4, 6, 8
|-- tests/                 # 18 pytest unit tests
|-- results/               # generated plots and JSON metrics
|-- Makefile
+-- requirements.txt
```

---

## Tests

```bash
pytest tests/ -v
```

18 tests covering PatchEmbedding output shapes, attention weight properties (sums to 1, correct shape), gradient flow, and full forward pass correctness.

---

## What I'd Do With More Time

- **Pre-train on ImageNet-21k, fine-tune on GTSRB** — this is the standard path to ViT matching or beating CNNs. Transformers lack CNN's inductive biases so they need more pretraining data to compensate.
- **DeiT-style knowledge distillation** — distill from the ResNet-18 teacher into the ViT student. This closes the data-efficiency gap without extra pretraining data.
- **CutMix / MixUp augmentation** — state-of-the-art regularization for ViTs on small datasets.
- **Hybrid ViT** — CNN stem (ResNet early blocks) feeding a ViT encoder. Combines local feature extraction with global attention.
- **ONNX export** — for embedded inference on a dashcam or traffic camera.

---

## References

- Dosovitskiy et al. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (ICLR 2021)
- Touvron et al. [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877) — DeiT
- [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) — studied as reference
- [GTSRB benchmark](http://benchmark.ini.rub.de/) — Stallkamp et al. 2011
