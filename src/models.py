"""
Vision Transformer encoder and I-JEPA predictor.

Architecture overview (read top-to-bottom):

  Image [B,3,H,W]
      ↓ patch embedding (Conv2d with stride=patch_size)
  Tokens [B, N_patches, D]
      ↓ + positional encoding
      ↓ transformer blocks
  Embeddings [B, N_patches, D]

The encoder can receive a subset of patch indices (context mask) so it only
processes visible patches. The target encoder always processes ALL patches.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


def sincos_2d(height: int, width: int, dim: int) -> torch.Tensor:
    """
    Fixed 2D sinusoidal positional embeddings (non-learnable).

    Same scheme as the original Transformer and ViT: each (row, col) position
    gets a unique vector built from sin/cos at multiple frequencies.

    Why fixed instead of learned?
      - Works well out of the box for any grid size
      - I-JEPA / Meta implementations use this by default
      - Generalizes if you later change resolution

    Returns: [height * width, dim]
    """
    assert dim % 4 == 0  # we encode y and x each with dim/2, split into sin+cos
    sub = dim // 4
    yy, xx = [
        t.reshape(-1).float()
        for t in torch.meshgrid(
            torch.arange(height),
            torch.arange(width),
            indexing="ij",
        )
    ]
    # Frequency bands: same log-spaced schedule as "Attention Is All You Need"
    div = torch.exp(
        torch.arange(0, sub * 2, 2).float() * (-math.log(10000.0) / (sub * 2))
    )
    return torch.cat(
        [
            torch.sin(yy[:, None] * div),
            torch.cos(yy[:, None] * div),
            torch.sin(xx[:, None] * div),
            torch.cos(xx[:, None] * div),
        ],
        dim=-1,
    )


class TransformerBlock(nn.Module):
    """
    Standard pre-norm transformer block: LN → Attention → residual → LN → MLP → residual.

    Pre-norm (LayerNorm before attention/MLP) trains more stably than post-norm
    for deeper transformers.
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]  # self-attention
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformerEncoder(nn.Module):
    """
    Patch encoder f_θ — the heart of I-JEPA.

    Used twice in the full model:
      1. context_encoder (trainable) — receives only VISIBLE patch indices
      2. target_encoder  (EMA, frozen) — receives ALL patches

    When patch_indices is provided, we gather only those patches before the
    transformer. This is more efficient than running all patches and masking
    afterwards, and matches the I-JEPA paper's design.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.grid = cfg.img_size // cfg.patch_size       # e.g. 32/4 = 8
        self.num_patches = self.grid ** 2                 # 64 patches for CIFAR
        self.embed_dim = cfg.embed_dim

        # Patch embedding: one conv layer splits the image into non-overlapping patches.
        # kernel_size = stride = patch_size means each 4x4 region → one D-dim vector.
        self.patch_embed = nn.Conv2d(
            cfg.in_chans,
            cfg.embed_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )

        # Fixed pos encodings, registered as buffer (not a learnable parameter).
        self.register_buffer("pos_embed", sincos_2d(self.grid, self.grid, cfg.embed_dim))

        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio)
            for _ in range(cfg.depth)
        )
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-6)

    def forward(
        self,
        images: torch.Tensor,
        patch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # [B, 3, H, W] → [B, D, grid, grid] → [B, N_patches, D]
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        batch, num_patches, dim = tokens.shape

        if patch_indices is None:
            # Target encoder path: process every patch in the image.
            patch_indices = torch.arange(num_patches, device=images.device).expand(batch, -1)
            x = tokens + self.pos_embed[patch_indices]
        else:
            # Context encoder path: gather only the visible (unmasked) patches.
            # patch_indices shape: [B, N_visible]
            gathered = tokens.gather(
                1, patch_indices.unsqueeze(-1).expand(-1, -1, dim)
            )
            # Add position info so the model knows WHERE each visible patch came from.
            x = gathered + self.pos_embed[patch_indices]

        for block in self.blocks:
            x = block(x)
        return self.norm(x)  # [B, N_tokens, D]


class IJEPAPredictor(nn.Module):
    """
    Predictor g_φ — a smaller transformer that guesses target embeddings.

    Input:  context embeddings from f_θ (visible patches)
    Output: predicted embeddings for each target patch

    Key mechanism: MASK TOKENS
      For each target patch we want to predict, we insert a learnable "mask token"
      at that position. The mask token + positional encoding tells the predictor
      WHERE to predict, while the context tokens tell it WHAT is visible.

      This is analogous to BERT's [MASK] token, but in embedding space.

    The predictor is narrower than the encoder (predictor_dim < embed_dim) because
    it only needs to do a mapping task, not build rich representations.
    """

    def __init__(self, grid: int, cfg: ModelConfig):
        super().__init__()
        # Project encoder dim → predictor dim on the way in, back on the way out.
        self.in_proj = nn.Linear(cfg.embed_dim, cfg.predictor_dim)
        self.out_proj = nn.Linear(cfg.predictor_dim, cfg.embed_dim)

        # Learnable placeholder for "I need to predict something here".
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.predictor_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.register_buffer("pos_embed", sincos_2d(grid, grid, cfg.predictor_dim))
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.predictor_dim, cfg.predictor_heads, cfg.mlp_ratio)
            for _ in range(cfg.predictor_depth)
        )
        self.norm = nn.LayerNorm(cfg.predictor_dim, eps=1e-6)

    def forward(
        self,
        context: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_targets = context.size(0), target_idx.size(1)

        # Context side: real embeddings from the encoder + their positions.
        ctx = self.in_proj(context) + self.pos_embed[context_idx]

        # Target side: mask tokens (no real content yet) + target positions.
        # The predictor must fill in what the mask tokens "mean" via attention to ctx.
        queries = self.mask_token.expand(batch, num_targets, -1) + self.pos_embed[target_idx]

        # Concatenate context and target queries into one sequence for self-attention.
        # Context tokens attend to each other AND to mask tokens; mask tokens attend back.
        x = torch.cat([ctx, queries], dim=1)

        for block in self.blocks:
            x = block(x)

        # Only keep the output at mask-token positions (last num_targets tokens).
        return self.out_proj(self.norm(x[:, -num_targets:]))


class IJEPA(nn.Module):
    """
    Full I-JEPA model tying encoder + EMA target encoder + predictor together.

    Training step (one batch):
      1. Sample context mask (large visible block) and target masks (small blocks)
      2. context_encoder(images, context_idx) → context embeddings
      3. target_encoder(images) → ALL patch embeddings, then layer-norm
      4. For each target block: predictor(context, context_idx, target_idx)
      5. Loss = smooth L1( predicted_target, actual_target ) averaged over blocks
      6. Backprop updates context_encoder + predictor only
      7. EMA update: target_encoder ← momentum blend of context_encoder weights
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # The encoder we train and eventually use downstream.
        self.context_encoder = VisionTransformerEncoder(cfg)

        # EMA copy: starts identical, then tracks context_encoder with a slow moving average.
        # Gradients never flow into target_encoder — it's a stable prediction target.
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

        self.predictor = IJEPAPredictor(self.context_encoder.grid, cfg)

    @property
    def grid(self) -> int:
        return self.context_encoder.grid

    @property
    def embed_dim(self) -> int:
        return self.context_encoder.embed_dim

    def encode_context(self, images: torch.Tensor, context_idx: torch.Tensor) -> torch.Tensor:
        """Run f_θ on visible patches only."""
        return self.context_encoder(images, context_idx)

    @torch.no_grad()
    def encode_targets(self, images: torch.Tensor) -> torch.Tensor:
        """
        Run EMA encoder f_θ̄ on the full image, apply layer norm.

        Layer norm on targets (before computing loss) is an I-JEPA detail that
        prevents representation collapse — without it, the model can cheat by
        shrinking all embeddings toward zero.

        @torch.no_grad() ensures no gradients flow through the target encoder.
        """
        return F.layer_norm(
            self.target_encoder(images),
            (self.embed_dim,),
        )

    def predict_targets(
        self,
        context: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        return self.predictor(context, context_idx, target_idx)

    def forward(
        self,
        images: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        One forward pass = encode + predict + compute loss.

        target_idx is a LIST because I-JEPA predicts M separate target blocks
        per image (default M=4). Loss is averaged across all blocks.
        """
        context = self.encode_context(images, context_idx)
        targets = self.encode_targets(images)

        losses = []
        for idx in target_idx:
            pred = self.predict_targets(context, context_idx, idx)
            # Gather the ground-truth target embeddings at the masked positions.
            tgt = targets.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.embed_dim))
            losses.append(F.smooth_l1_loss(pred, tgt))

        loss = sum(losses) / len(losses)
        metrics = {"loss": loss.item()}
        return loss, metrics

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        """
        EMA update after each optimizer step:

          θ_target ← momentum × θ_target + (1 - momentum) × θ_context

        momentum starts near 1.0 (very slow update → stable targets) and
        anneals to 1.0 (fully frozen) by the end of training.

        This is the same trick used in MoCo, BYOL, and DINO — a slowly-moving
        target network prevents the "moving target" problem where the model
        chases its own fast-changing predictions.
        """
        for target_param, context_param in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
        ):
            target_param.mul_(momentum).add_(context_param.detach(), alpha=1.0 - momentum)

    def representation(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract a single vector per image for downstream tasks.

        We average all patch embeddings from the context encoder. This is a
        simple global pooling strategy; the paper also supports using a class
        token or attention pooling.
        """
        tokens = self.context_encoder(images)
        return tokens.mean(dim=1)  # [B, D]


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """
    Split parameters into weight-decay and no-decay groups.

    Standard ViT practice (from the original I-JEPA codebase):
      - Apply weight decay to weight matrices (Linear, Conv)
      - Do NOT apply weight decay to biases and LayerNorm scales/shifts

    The target_encoder is excluded automatically because requires_grad=False.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
