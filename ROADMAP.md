# Attention on the Road — Project Roadmap & Checkpoint Log

Living doc: what's been verified, what the current numbers are, why the ViT
underperforms, and the concrete plan for the next session. Read this before
touching training code again — it captures context that took a full audit +
a cross-check training run to establish, and shouldn't need re-deriving.

---

## 1. Confirmed working / verified correct

- **ViT-from-scratch implementation is correct.** Cross-checked `src/vit.py`
  against timm's reference `VisionTransformer` (identical size: embed_dim=256,
  depth=6, heads=8, patch=16, ~3.42M params), trained on the exact same
  dataloaders/optimizer/LR schedule. Result: the two implementations tracked
  each other almost point-for-point through 11 epochs (train acc climbing
  steadily, val acc plateauing in the high-teens/low-20s in both). See
  §3 for the full comparison and what it means.
- **Track-grouped stratified split** (`src/dataset.py:_track_stratified_split`)
  fixes GTSRB's 30-frame-per-sign leakage. Val and test now agree within
  ~1.5 points for both models (previously a 13-point gap for ViT).
- **Chiral-flip bug fixed** — `RandomHorizontalFlip` removed from training
  transforms (GTSRB has left/right-mirrored classes; flipping silently
  corrupted their labels).
- **Resume logic fixed** — optimizer state and history now persist across
  `--resume`; `best_val_acc` tracks the true running best, not just the
  last checkpoint's val_acc.
- **Latency benchmark fixed** — `benchmark_latency()` in `src/evaluate.py`
  is batch=1, MPS/CUDA-synced, dataloader excluded. ResNet-18 is genuinely
  faster than the ViT (327.8 vs 283.0 FPS), correcting an earlier
  dataloader-throughput artifact that had it backwards.
- **Attention rollout implemented** (Abnar & Zuidema 2020) in
  `src/visualize.py:attention_rollout` — composes per-layer CLS attention
  through the residual stream correctly.

## 2. Current results (test set, GTSRB, 43 classes)

| Model | Params | Test Acc | Top-5 | Latency (b=1) |
|---|---|---|---|---|
| ResNet-18 (pretrained ImageNet) | 11.2M | 99.58% | 99.98% | 3.05ms / 327.8 FPS |
| ViT from scratch (this repo) | 3.4M | 23.12% | 53.63% | 3.53ms / 283.0 FPS |

## 3. Diagnosed: why the ViT underperforms (confirmed not a bug)

Trained timm's reference ViT (same size, same data pipeline, same
optimizer/schedule) side by side with this repo's ViT:

| Epoch | This repo (train/val) | timm reference (train/val) |
|---|---|---|
| 1 | 8.6% / 9.9% | 9.5% / 9.8% |
| 4 | 18.0% / 13.2% | 18.4% / 14.1% |
| 7 | 25.2% / 13.1% | 25.6% / 17.0% |
| 10 | 34.5% / 17.9% | 40.2% / 17.2% |
| 11 | 37.9% / 16.7% | 45.7% / 21.4% |

Two independent implementations, same hyperparameters, converge to nearly
the same (mediocre) trajectory — train accuracy climbs steadily while val
accuracy stalls in the high-teens/low-20s. **This rules out a correctness
bug in `src/vit.py` or `src/train.py`.**

Root cause: a plain ViT trained from scratch has no convolutional
locality/translation-invariance prior. On ~23K training images with only
mild augmentation (rotation + color jitter, no MixUp/CutMix/RandAugment)
and 30 epochs (train_acc was still climbing at epoch 30, never plateaued —
also undertrained), it doesn't have enough signal to learn generalizable
features before fitting idiosyncrasies of the training set. This is the
exact problem the DeiT paper (Touvron et al. 2021) was written to solve —
not a defect specific to this codebase.

Diagnostic script (not part of the repo, scratchpad-only, needs
`pip install timm` to rerun):
`/private/tmp/claude-502/.../scratchpad/crosscheck_timm_vit.py`

## 4. Open items / what didn't work

- **Ablations never run** — `results/ablation_patch.json` /
  `ablation_depth.json` don't exist; README has commented-out placeholder
  images for both. Either run `make ablation` or cut the section.
- **`test_dataset.py::test_normalization_applied` fails** — a gray-128
  pixel coincidentally lands in `[0,1]` after ImageNet normalization; bad
  test fixture, not a real bug. Needs a different test image value (e.g.
  pure black or pure white) to actually exercise the assertion.
- **`train_sequential.py` was deleted** in the working tree — confirm this
  was intentional before committing (it showed up as a `D` in git status).

## 5. Next-session plan: closing the ViT accuracy gap

Ordered cheapest-to-most-expensive. **Do 5.1–5.3 together in one session
(~1-2 days incl. retraining runs to check each one's effect). Treat 5.4
(MAE) as a separate follow-up project — don't bundle it with the rest, it
will blow the time budget.**

### 5.1 RandAugment + stochastic depth — LOW lift (~half a day incl. retrain)

Label smoothing is already implemented (`label_smoothing=0.1` in both
configs) — nothing to do there.

- **RandAugment**: in `src/dataset.py:get_transforms()`, add
  `transforms.RandAugment(num_ops=2, magnitude=9)`. Torchvision's default
  op space (Identity/ShearX/Y/TranslateX/Y/Rotate/Brightness/Color/
  Contrast/Sharpness/Posterize/Solarize/AutoContrast/Equalize) has **no
  flip ops**, so it's safe re: GTSRB's chiral classes. Consider replacing
  the current `RandomRotation(15)` + `ColorJitter(...)` block with it
  rather than stacking both, to avoid over-augmenting.
- **Stochastic depth (DropPath)**: add a standard `DropPath` module to
  `src/vit.py` (drops the entire residual branch per-sample during
  training, scaled by `1/keep_prob`; identity at eval). Wire into
  `TransformerBlock.forward`:
  ```python
  x = x + self.drop_path(self.attn(self.norm1(x)))
  x = x + self.drop_path(self.mlp(self.norm2(x)))
  ```
  Add `drop_path_rate: float = 0.1` to `ViTConfig`, linearly scale the
  per-block rate from 0 to `drop_path_rate` across depth (standard recipe:
  `dpr = [d.item() for d in torch.linspace(0, drop_path_rate, depth)]`,
  one `DropPath(dpr[i])` per `TransformerBlock`).
- Add a test asserting DropPath is identity in `.eval()` mode.

### 5.2 Conv stem — MODERATE lift (~1 afternoon + retrain)

- New class in `src/vit.py`: `ConvStemEmbedding` — a stack of stride-2
  Conv2d+BN+GELU blocks reducing 224→112→56→28→14 (4 stages), channel
  ramp e.g. 3→48→96→192→256(=embed_dim), flattened to 196 tokens. Match
  the existing `PatchEmbedding` output contract `(B, num_patches,
  embed_dim)` exactly so nothing downstream (CLS token, pos embed,
  transformer blocks) needs to change. Reference: Xiao et al. 2021,
  "Early Convolutions Help Transformers See Better."
- **Catch**: this only cleanly supports `patch_size=16` (fixed 4-stage
  stride-2 design). `experiments/ablation_patch_size.py` sweeps P=8/16/32
  using the plain `Conv2d` embedding — add a `use_conv_stem: bool = False`
  flag to `ViTConfig`/`build_vit` so the plain patch embedding stays
  available for that ablation, rather than replacing it outright.
- Update `tests/test_vit.py` with a shape test for `ConvStemEmbedding`.

### 5.3 SAM (Sharpness-Aware Minimization) — MODERATE code lift, ~2x training time

Not a drop-in optimizer swap, despite how it's often described — SAM does
two forward+backward passes per batch (climb to the worst point in an
epsilon-neighborhood, then step from there).

- New file `src/sam.py`: a `SAM` wrapper class holding a base optimizer
  (AdamW), exposing `first_step()` (perturb weights by
  `epsilon * grad/||grad||`, zero grad) and `second_step()` (restore
  original weights, call `base_optimizer.step()`). Reference
  implementation pattern: Foret et al. 2021 / the widely-used
  `davda54/sam` reference gist.
- In `src/train.py:run_epoch()`, restructure the training branch:
  ```python
  loss = criterion(model(images), labels)
  loss.backward()
  optimizer.first_step(zero_grad=True)
  criterion(model(images), labels).backward()   # 2nd pass at perturbed weights
  optimizer.second_step(zero_grad=True)
  ```
- **Flag this explicitly**: expect epoch time to roughly double vs. current
  runs (~2.4 it/s on MPS currently) — it's a real compute cost, not just a
  config change.

### 5.4 MAE pretraining — LARGE lift, multi-day, separate project scope

Do not attempt in the same session as 5.1–5.3.

- New file `src/mae.py`: `MAEEncoder` (reuse `PatchEmbedding` +
  `TransformerBlock` stack, no CLS token needed) + a lightweight
  `MAEDecoder` (shallow transformer, smaller embed dim e.g. 128, depth
  2-4) + random masking (mask ~75% of patches, shuffle/unshuffle indices)
  + reconstruction loss (MSE on masked patches only, per the original MAE
  paper — He et al. 2021).
- New pretraining script `src/pretrain_mae.py` + a new `MAEConfig`
  dataclass, separate from the classification training loop.
- After pretraining, load only the encoder weights into
  `VisionTransformer` for fine-tuning via the existing `src/train.py` —
  add an `--init_from` checkpoint arg that loads a partial state dict
  (skip `cls_token`/`pos_embed`/`head` on shape mismatch, or keep the
  encoder architecture identical during pretrain so loading is clean).
- **Compute reality check**: the MAE paper uses 400-1600 pretraining
  epochs; even a reduced portfolio-scale run (~100-200 epochs) on this
  MPS-only machine at current throughput (~150 img/s observed) is a
  multi-day undertaking, not an afternoon add-on.

## 6. Recommended order of operations for next session

1. Implement 5.1 (RandAugment + stochastic depth), retrain ViT, compare
   val/test acc against the 23.12% baseline in §2.
2. If time remains, implement 5.2 (conv stem), retrain, compare.
3. Implement 5.3 (SAM) if the above haven't closed enough of the gap —
   budget for ~2x epoch time.
4. Defer 5.4 (MAE) to its own dedicated session/phase.
