"""
I-JEPA multi-block masking.

Masking is the core training signal in I-JEPA. Unlike MAE (which masks random
individual patches), I-JEPA masks rectangular BLOCKS:

  ┌─────────────────────────┐
  │ ░░░░░░░░░░░░░░░░░░░░░░░ │  ░ = context block (encoder SEES this)
  │ ░░░░░░░░░░░░░░░░░░░░░░░ │
  │ ░░░░░░████░░░░░░░░░░░░░ │  █ = target block (predictor must predict this)
  │ ░░░░░░████░░░░░░░░░░░░░ │
  │ ░░░░░░░░░░░░░░░░░░░░░░░ │
  │ ░░░░░░░░░░░░░░░░░░░░░░░ │
  └─────────────────────────┘

Why blocks instead of random patches?
  - Predicting a scattered set of individual patches is too easy (local interpolation).
  - Predicting an entire rectangular region forces the model to understand
    higher-level structure: object parts, textures, spatial relationships.

Each training step samples:
  - 1 large CONTEXT block  (~85-100% of image, minus target regions)
  - 4 small TARGET blocks  (~15-20% of image each, non-overlapping with context)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch


@dataclass
class MaskBatch:
    """Mask indices for one batch, ready to pass to the model."""
    context_idx: torch.Tensor       # [B, N_ctx]  — visible patch indices per image
    target_idx: list[torch.Tensor]  # M x [B, N_tgt] — M target blocks per image


def _block_size(grid: int, scale: float, aspect_ratio: float) -> tuple[int, int]:
    """
    Convert a fractional area + aspect ratio into (height, width) in patch units.

    scale=0.15 on an 8x8 grid → block covers ~15% of 64 = ~10 patches.
    aspect_ratio=1.5 → width is 1.5x height (wider than tall).
    """
    area = scale * grid * grid
    h = max(1, min(grid, round(math.sqrt(area * aspect_ratio))))
    w = max(1, min(grid, round(math.sqrt(area / aspect_ratio))))
    return h, w


def _block_indices(grid: int, top: int, left: int, h: int, w: int) -> set[int]:
    """
    Convert a 2D rectangle (top, left, h, w) into flat patch indices.

    Patches are numbered row-major: index = row * grid + col
    e.g. on an 8x8 grid, patch at row=2 col=3 → index 19.
    """
    return {r * grid + c for r in range(top, top + h) for c in range(left, left + w)}


def sample_ijepa_masks(
    batch_size: int,
    grid: int,
    *,
    n_pred: int = 4,
    enc_mask_scale: tuple[float, float] = (0.85, 1.0),
    pred_mask_scale: tuple[float, float] = (0.15, 0.20),
    aspect_ratio: tuple[float, float] = (0.75, 1.5),
    min_keep: int = 4,
    rng: random.Random | None = None,
) -> tuple[list[list[int]], list[list[list[int]]]]:
    """
    Sample I-JEPA masks for a batch.

    Important design choice (from Meta's MaskCollator):
      - Block SIZES are shared across the entire batch (sampled once)
      - Block LOCATIONS are sampled independently per image

    Sharing sizes across the batch keeps tensor shapes consistent so we can
    stack masks into rectangular tensors without padding.

    Returns:
        context_indices: [B][N_ctx]       — visible patches per image
        target_indices:  [M][B][N_tgt]    — M target blocks, each with indices per image
    """
    rng = rng or random.Random()

    # Sample block dimensions once for the whole batch.
    pred_h, pred_w = _block_size(
        grid,
        rng.uniform(*pred_mask_scale),
        rng.uniform(*aspect_ratio),
    )
    # Context blocks are nearly square (aspect_ratio fixed to 1.0) and much larger.
    ctx_h, ctx_w = _block_size(grid, rng.uniform(*enc_mask_scale), 1.0)

    context_per_image: list[list[int]] = []
    targets_per_mask: list[list[list[int]]] = [[[] for _ in range(batch_size)] for _ in range(n_pred)]

    for b in range(batch_size):
        # --- Step 1: place n_pred target blocks at random locations ---
        target_sets: list[set[int]] = []
        for m in range(n_pred):
            top = rng.randint(0, grid - pred_h)
            left = rng.randint(0, grid - pred_w)
            block = _block_indices(grid, top, left, pred_h, pred_w)
            target_sets.append(block)
            targets_per_mask[m][b] = sorted(block)

        # --- Step 2: place one context block that does NOT overlap any target ---
        # The context block must be disjoint from targets so the encoder truly
        # cannot "cheat" by seeing the regions it needs to predict.
        context: set[int] = set()
        for _ in range(20):  # try up to 20 random placements
            top = rng.randint(0, grid - ctx_h)
            left = rng.randint(0, grid - ctx_w)
            candidate = _block_indices(grid, top, left, ctx_h, ctx_w)
            union_targets = set().union(*target_sets)
            context = candidate - union_targets  # subtract target patches
            if len(context) >= min_keep:
                break

        # Fallback: if we couldn't place a non-overlapping context block,
        # use everything that isn't a target patch.
        if len(context) < min_keep:
            all_idx = set(range(grid * grid))
            context = all_idx - set().union(*target_sets)
            if len(context) < min_keep:
                context = all_idx  # last resort: use all patches as context

        context_per_image.append(sorted(context))

    # --- Step 3: trim to common length across the batch ---
    # Different images may have slightly different context sizes after subtraction.
    # We subsample down to the shortest so all rows in the tensor have equal length.
    min_ctx = min(len(c) for c in context_per_image)
    context_per_image = [sorted(rng.sample(c, min_ctx)) for c in context_per_image]

    min_tgt = min(len(t) for mask in targets_per_mask for t in mask)
    for m in range(n_pred):
        for b in range(batch_size):
            targets_per_mask[m][b] = sorted(
                rng.sample(targets_per_mask[m][b], min_tgt)
            )

    return context_per_image, targets_per_mask


def collate_masks(
    batch_size: int,
    grid: int,
    device: torch.device,
    mask_cfg,
    rng: random.Random | None = None,
) -> MaskBatch:
    """Sample masks and convert to GPU-ready tensors."""
    ctx, tgts = sample_ijepa_masks(
        batch_size,
        grid,
        n_pred=mask_cfg.n_pred,
        enc_mask_scale=mask_cfg.enc_mask_scale,
        pred_mask_scale=mask_cfg.pred_mask_scale,
        aspect_ratio=mask_cfg.aspect_ratio,
        min_keep=mask_cfg.min_keep,
        rng=rng,
    )
    context_idx = torch.tensor(ctx, device=device, dtype=torch.long)
    target_idx = [torch.tensor(t, device=device, dtype=torch.long) for t in tgts]
    return MaskBatch(context_idx=context_idx, target_idx=target_idx)
