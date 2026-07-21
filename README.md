# Attention on the Road

A Vision Transformer (ViT) built entirely from scratch in PyTorch and trained on GTSRB traffic sign classification — no pretrained ViT weights, no wrapper libraries. Compared against a ResNet-18 CNN baseline with full attention map visualizations and ablation studies.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.5.1%2Bcu121-orange)
![Tests](https://img.shields.io/badge/tests-45%20passing-brightgreen)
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

The ViT splits each 224×224 image into 196 non-overlapping patches, embeds them, then processes the full sequence with a Transformer encoder. Patch embedding is pluggable: a plain linear projection (the original ViT paper) or a convolutional stem (`use_conv_stem=True`) that injects a locality prior before the attention layers ever see the sequence.

```
Image (224x224x3)
  |  PatchEmbedding: Conv2d(P=16,stride=16)         [plain]
  |               or ConvStemEmbedding: 4x stride-2  [use_conv_stem]
  |                  Conv+BN+GELU (224->112->56->28->14) + LayerNorm
(196 patches, D=256)
  |  Prepend [CLS] token
(197 tokens, D=256)
  |  + Learnable Positional Embeddings
  |  Dropout
  |  TransformerBlock x 6
     |-- LayerNorm -> MultiHeadSelfAttention (8 heads) -> DropPath -> Residual
     +-- LayerNorm -> MLP (D->512->D, GELU) -> DropPath -> Residual
  |  LayerNorm
  |  Extract [CLS] token
(D=256)
  |  Linear head
(43 classes)
```

Every component — PatchEmbedding, ConvStemEmbedding, MultiHeadSelfAttention, TransformerBlock, DropPath (stochastic depth), positional embeddings, CLS token, and the SAM optimizer wrapper (`src/sam.py`) — is implemented from scratch.

---

## Results

### ViT vs ResNet-18 on GTSRB Test Set

| Model | Params | Test Acc | Top-5 Acc | Latency (b=1) |
|---|---|---|---|---|
| ResNet-18 (pretrained ImageNet) | 11.2M | **99.58%** | 99.98% | 3.05 ms / 328 FPS |
| ViT, plain patch embedding (original recipe) | 3.4M | 23.12% | 53.63% | 3.53 ms / 283 FPS |
| ViT + RandAugment + DropPath + conv stem | 3.9M | 60.37% | 92.17% | 4.13 ms / 242 FPS |
| **ViT + all of the above + SAM optimizer** | 3.9M | **64.88%** | 92.38% | 4.09 ms / 245 FPS |

Latency is batch-1, GPU/MPS-synced, dataloader excluded (`benchmark_latency()` in `src/evaluate.py`) — a fair comparison of the models themselves, not the data pipeline.

**Closing the gap: a from-scratch training campaign.** A plain ViT trained on ~24K images with mild augmentation has no convolutional locality prior and no way to reach a CNN's sample efficiency — that's the entire premise of the DeiT paper. Three additions closed most of the gap:

1. **RandAugment + stochastic depth (DropPath)** — replaced light rotation/color-jitter with a stronger, still label-safe augmentation policy (see below), and added per-block stochastic depth (rate 0→0.1 across the 6 blocks) as regularization.
2. **Convolutional stem** — four stride-2 Conv+BN+GELU stages (224→14, channels 3→48→96→192→256) replace the plain linear patch projection, injecting the locality/translation-equivariance prior a plain ViT lacks (Xiao et al. 2021, "Early Convolutions Help Transformers See Better").
3. **SAM (Sharpness-Aware Minimization)** — two forward/backward passes per batch, stepping from the worst point in a small weight-space neighborhood rather than the current point. Costs ~1.7× epoch time; bought +4.5 accuracy points on top of everything else, and every epoch of SAM training beat the identical non-SAM epoch throughout training — consistent with SAM's known effect of finding flatter, better-generalizing minima.

**Debugging note, because this is where the actual engineering was:** the first four training attempts with the conv stem collapsed irreversibly a few epochs in (train accuracy pinned near 11%, indistinguishable from noise). SAM was the obvious suspect — but disabling it reproduced the same collapse, just delayed. The real cause: nothing constrains a conv stem's output *scale* inside a pre-norm Transformer (LayerNorm only comes *after* the residual sum), so token norms grew unboundedly during training — observed 10 → 395 across one run — until they drowned the ~0.3-norm learned positional embeddings and the model lost all spatial information. A single `LayerNorm` at the stem's output pins the scale and fixed all four failure modes at once, including the apparent "SAM instability" and "LR sensitivity." Covered by a regression test (`TestConvStemEmbedding::test_output_is_layernormed` in `tests/test_vit.py`).

Sign-safe augmentation: GTSRB has two properties that make naive augmentation dangerous. Chiral classes (turn/keep left↔right, dangerous curve L/R — ids 19/20, 33/34, 36/37, 38/39) break under horizontal flips, so flips are excluded everywhere. Sign color is semantic (red=prohibition, blue=mandatory), so `SignSafeRandAugment` (`src/dataset.py`) is torchvision's `RandAugment` with `Solarize`/`Posterize`/`Equalize` removed from the op space — they invert or requantize color channels in ways that can flip a sign's meaning.

### Training Curves

![Training Curves](results/training_curves.png)

> Plotted from the original ViT recipe vs. ResNet-18. `plot_training_curves()` currently
> compares two named histories (`vit`, `resnet`); the improved-ViT runs are logged to
> `results/vit_improved_history.json` / `vit_improved_sam_history.json` but aren't in this
> plot yet — see [What's Left](#whats-left--how-to-improve-further).

### Confusion Matrices

ViT (baseline) | ViT (improved + SAM, 64.88%) | ResNet-18
---|---|---
![ViT Confusion Matrix](results/vit_confusion_matrix.png) | ![ViT Improved Confusion Matrix](results/vit_improved_sam_confusion_matrix.png) | ![ResNet Confusion Matrix](results/resnet_confusion_matrix.png)

---

## Ablation Studies

### Patch Size (P = 8, 16, 32)

Tests whether patch granularity matters. P=8 gives 784 patches (fine-grained, slow O(N²) attention); P=32 gives only 49 patches (coarse, fast).

<!-- ![Ablation Patch Size](results/ablation_patch.png) -->
> **Pending** — not yet run. `experiments/ablation_patch_size.py` uses the plain `PatchEmbedding`
> (not the conv stem) so it's compatible with P=8/32, but hasn't been run against the corrected
> data pipeline. Run `make ablation-patch` to generate `results/ablation_patch.json` and this plot.

### Transformer Depth (depth = 2, 4, 6, 8)

Tests the capacity vs overfitting tradeoff. Hypothesis: an inverted-U shape — too shallow underfits, too deep overfits on GTSRB's ~24K training images.

<!-- ![Ablation Depth](results/ablation_depth.png) -->
> **Pending** — not yet run. Run `make ablation-depth` to generate `results/ablation_depth.json`
> and this plot.

---

## Key Findings

- **A from-scratch ViT closed most of its gap to a pretrained CNN through training recipe alone — no architecture change to the attention mechanism, no extra data.** RandAugment + DropPath + a convolutional stem + SAM took test accuracy from 23.12% → 64.88%, a 2.8× improvement, purely from how the model is regularized and optimized.
- **The val/test gap in the original recipe (99.47% val → 23.12%/86.25% test, depending on run) was mostly a data-leakage bug, not inductive bias.** GTSRB training images come in 30-frame "tracks" of the same physical sign; a naive image-level split lets near-duplicate frames land in both train and val. Fixed with a track-grouped split (`src/dataset.py:_track_stratified_split`) — val and test now agree within ~1.5 points.
- **A silent scale bug, not the optimizer, caused the training instability.** A convolutional stem's output has no scale constraint inside a pre-norm Transformer, so its token norms can grow unboundedly (observed 10→395) until they drown the positional embeddings and the model loses all spatial structure — collapsing training irreversibly. SAM was the initial suspect (it changed at the same time); disabling it reproduced the same failure, just later. One `LayerNorm` at the stem output fixed it. Full writeup in `ROADMAP.md`.
- **SAM (Sharpness-Aware Minimization) reliably beat plain AdamW, epoch for epoch**, across the entire 30-epoch run — not just at convergence — consistent with the mechanism it's designed around (flatter minima generalize better), at the cost of ~1.7× training time from the extra forward/backward pass.
- **Attention maps show genuine visual understanding** — the model attends to sign symbols, not backgrounds, using only classification supervision. Early layers are diffuse; later layers are sharply focused. (Plots below are from the 64.88%-accuracy model.)
- **Learned positional embeddings exhibit spatial structure** — patches that are physically adjacent have higher cosine similarity, a property the model learned entirely from data.
- **The conv stem trades ~14% latency for the accuracy gain**: 283 FPS → 245 FPS (batch-1, GPU-synced). ViT is still ~2.4M params smaller than ResNet-18 (3.9M vs 11.2M) but no longer faster at inference — the extra conv layers cost more than the saved parameters.

---

## Design Decisions

| Decision | Why |
|---|---|
| From scratch, not `lucidrains/vit-pytorch` | Demonstrates understanding of every component |
| Pre-norm (LN before attention/MLP) | More stable gradients; standard in modern ViTs post the original paper |
| Conv2d as patch embedding | Mathematically equivalent to linear projection but faster via CUDA kernels |
| AdamW + cosine decay + 5-epoch warmup | Warmup prevents attention layers from destabilizing on random init |
| Label smoothing = 0.1 | Reduces overconfident predictions; GTSRB has class imbalance |
| Track-grouped, per-class stratified train/val split | Keeps every physical-sign "track" (30 near-duplicate frames) on one side of the split, so val accuracy isn't inflated by leakage — while still keeping rare classes proportionally represented |
| GTSRB over LISA | Auto-downloads via torchvision; 43 classes, real-world domain shift in test set |
| SignSafeRandAugment over stock RandAugment | Drops Solarize/Posterize/Equalize — they can flip a sign's semantic color (red=prohibition, blue=mandatory); flips excluded everywhere for GTSRB's chiral classes |
| Stochastic depth (DropPath), rate 0→0.1 by block | Standard DeiT-style regularizer; trains an implicit ensemble of shallower sub-networks, cheap to add, identity at eval |
| Convolutional stem is opt-in (`use_conv_stem`), not a replacement | Keeps the plain `PatchEmbedding` available for the P=8/32 patch-size ablation, which the fixed-stride conv stem can't support |
| LayerNorm at the conv stem's output | Pins token scale; without it, nothing in a pre-norm Transformer constrains the stem's output norm and training collapses (see Key Findings) |
| SAM wraps AdamW rather than replacing it | SAM needs a base optimizer's step logic; the wrapper does two fwd/bwd passes per batch (climb to the local worst point, then step from there) and shares `param_groups` so the LR scheduler still drives it |

---

## Quick Start

```bash
pip install -r requirements.txt

# Download GTSRB (~250MB, auto via torchvision)
python -c "from src.dataset import get_datasets; get_datasets('data', 224)"

# Train — original recipe
python -m src.train --model resnet
python -m src.train --model vit

# Train — improved recipe (RandAugment + DropPath + conv stem [+ SAM])
python -m src.train --model vit --conv_stem --run_name vit_improved
python -m src.train --model vit --conv_stem --sam --run_name vit_improved_sam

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
|   |-- dataset.py         # GTSRB loader, stratified splits, SignSafeRandAugment
|   |-- vit.py             # ViT from scratch: PatchEmbedding, ConvStemEmbedding,
|   |                      # MHSA, DropPath, TransformerBlock, VisionTransformer
|   |-- sam.py             # SAM optimizer wrapper (Sharpness-Aware Minimization)
|   |-- baseline.py        # ResNet-18 wrapper
|   |-- train.py           # unified training loop w/ resume, SAM two-pass step
|   |-- evaluate.py        # metrics, confusion matrix, batch-1 GPU-synced latency
|   +-- visualize.py       # attention maps, rollout, positional-embedding plots
|-- experiments/
|   |-- ablation_patch_size.py   # sweep P = 8, 16, 32
|   +-- ablation_depth.py        # sweep depth = 2, 4, 6, 8
|-- tests/                 # 45 pytest unit tests
|-- results/               # generated plots and JSON metrics
|-- ROADMAP.md             # living log of what's verified, what's next
|-- Makefile
+-- requirements.txt
```

---

## Tests

```bash
pytest tests/ -v
```

45 tests covering PatchEmbedding/ConvStemEmbedding output shapes and scale (LayerNorm invariant), DropPath's eval-mode identity and train-mode masking, SAM's perturb/restore/checkpoint round-trip, attention weight properties (sums to 1, correct shape), gradient flow, and full forward-pass correctness.

---

## What's Left / How to Improve Further

**Concrete, not-yet-done items in this repo:**

- **Ablations were never run** (`make ablation-patch`, `make ablation-depth`) — the two sections above are placeholders. Worth re-running against the improved recipe now that it's stable, not just the original one.
- **`plot_training_curves()` only plots the `vit`/`resnet` history pair** — the improved runs' histories exist (`results/vit_improved_history.json`, `vit_improved_sam_history.json`) but aren't in the comparison plot yet. A three/four-way overlay would be the single most compelling chart for this repo: it'd show the collapsed-then-fixed conv-stem runs and the SAM-vs-no-SAM epoch-by-epoch gap directly.
- **More epochs.** The 64.88% run finished with train accuracy (70%) still below where it plateaus and val/test still climbing at epoch 30 — the model was undertrained, not overfit. 50-60 epochs would likely add several more points for free.
- **MAE pretraining** (masked autoencoding, self-supervised) is the next-largest lever and deliberately out of scope for this pass — it's a multi-day undertaking on a single machine, not an incremental add-on. Tracked as its own item in `ROADMAP.md` §5.4.

**Higher-leverage additions for a portfolio/interview context** (not started):

- **DeiT-style knowledge distillation** from the ResNet-18 teacher into the ViT student — directly attacks the "ViTs need more data" problem with a teacher this repo already trains, and turns the two models into one coherent narrative instead of two disconnected baselines.
- **Robustness/calibration section** — evaluate under brightness/blur/fog corruptions, report Expected Calibration Error with a reliability diagram. Traffic-sign recognition is safety-critical, so "64.88% accurate but here's how confident it is when wrong" is a more mature finding than accuracy alone.
- **A live demo** (Gradio on Hugging Face Spaces) — upload an image, see the prediction and the attention-rollout overlay. A clickable link reads better in a portfolio than any screenshot.
- **CI** (GitHub Actions running `pytest` + a linter on push) — half a day, permanent green badge, signals the repo is maintained rather than a one-shot upload.
- **ONNX export + quantization** — table of PyTorch fp32 vs ONNX vs INT8: latency, size, accuracy delta. The classic "here's how I'd actually ship this on a dashcam" story.

Scope note: a portfolio repo with one sharp narrative (built it from scratch → found and fixed real bugs → closed most of the CNN gap through recipe, not architecture) reads stronger than one padded with every possible feature. Distillation + a live demo would be the highest-value next two items if picking only two.

---

## References

- Dosovitskiy et al. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (ICLR 2021) — the ViT architecture
- Touvron et al. [Training data-efficient image transformers](https://arxiv.org/abs/2012.12877) (2021) — DeiT; the training-recipe-over-architecture philosophy behind this repo's improvements
- Xiao et al. [Early Convolutions Help Transformers See Better](https://arxiv.org/abs/2106.14881) (2021) — the convolutional stem
- Foret et al. [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412) (ICLR 2021) — SAM
- Huang et al. [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382) (2016) — DropPath
- Cubuk et al. [RandAugment](https://arxiv.org/abs/1909.13719) (2019)
- Abnar & Zuidema [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928) (2020) — attention rollout
- [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) — studied as reference
- [GTSRB benchmark](http://benchmark.ini.rub.de/) — Stallkamp et al. 2011
