"""
Hyperparameters for I-JEPA training and evaluation.

I-JEPA has three largely independent knob groups:
  1. Model architecture (encoder + predictor sizes)
  2. Masking strategy (what the model sees vs. what it must predict)
  3. Training schedule (LR, EMA momentum, batch size, etc.)

The presets at the bottom (`t480_config`, `small_gpu_config`) trade model
capacity for what a laptop can realistically train overnight.
"""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Vision Transformer encoder + predictor dimensions."""

    # CIFAR-10 images are 32x32 RGB. Same size is used at train and eval time.
    img_size: int = 32
    # Each patch becomes one token. 32/4 = 8 → 8x8 = 64 patch tokens per image.
    patch_size: int = 4
    in_chans: int = 3

    # --- Context encoder f_θ (the representation we care about after training) ---
    embed_dim: int = 192      # token embedding width
    depth: int = 6            # number of transformer blocks
    num_heads: int = 3        # attention heads (embed_dim must be divisible by this)
    mlp_ratio: float = 4.0    # MLP hidden dim = embed_dim * mlp_ratio

    # --- Predictor g_φ (smaller network; only used during pretraining) ---
    # The predictor is discarded after pretraining. Only the encoder is kept.
    predictor_dim: int = 96
    predictor_depth: int = 4
    predictor_heads: int = 3


@dataclass
class MaskConfig:
    """
    I-JEPA masking hyperparameters.

    I-JEPA does NOT use random per-patch dropout (like MAE). Instead it masks
    rectangular *blocks* of patches:
      - TARGET blocks: regions the predictor must reconstruct in embedding space
      - CONTEXT block: a large region the encoder is allowed to see

    The context block is intentionally much larger than each target block so the
    model must do semantic reasoning, not trivial interpolation.
    """

    # Context block covers ~85-100% of the image area (one big visible region).
    enc_mask_scale: tuple[float, float] = (0.85, 1.0)
    # Each target block covers ~15-20% of the image (small regions to predict).
    pred_mask_scale: tuple[float, float] = (0.15, 0.20)
    # Block shape: 0.75 = tall rectangle, 1.5 = wide rectangle.
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    n_enc: int = 1            # context blocks per image (we use 1 large block)
    n_pred: int = 4           # target blocks per image (paper uses multiple)
    min_keep: int = 4         # never mask so aggressively that <4 patches remain


@dataclass
class TrainConfig:
    """Self-supervised pretraining settings. Labels are NOT used here."""

    dataset: str = "cifar10"
    data_dir: str = "./data"
    epochs: int = 100
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.05   # applied only to weight matrices, not biases (see param_groups)
    warmup_frac: float = 0.05    # first 5% of steps: linear LR warmup
    # EMA target encoder momentum m: θ_target ← m·θ_target + (1-m)·θ_context
    # Starts at 0.996 (slow update) and anneals to 1.0 (fully frozen) by end.
    ema_start: float = 0.996
    ema_end: float = 1.0
    num_workers: int = 0         # 0 is safest on Windows; increase if you have a GPU
    checkpoint_dir: str = "./checkpoints"
    log_every: int = 50
    save_every: int = 1
    seed: int = 42
    device: str = "auto"         # "cuda", "cpu", or "auto"


@dataclass
class EvalConfig:
    """
    Linear probe settings.

    A linear probe trains a single linear layer on TOP of frozen encoder features.
    It measures how semantically useful the self-supervised representations are,
    without fine-tuning the encoder itself.
    """

    checkpoint: str = "./checkpoints/latest.pt"
    batch_size: int = 256
    epochs: int = 50
    lr: float = 1e-3
    num_workers: int = 0


@dataclass
class Config:
    """Bundles all config sections together."""
    model: ModelConfig = field(default_factory=ModelConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def t480_config() -> Config:
    """
    Smaller model for a ThinkPad T480 (CPU or low-VRAM GPU).

    embed_dim=128 with 6 layers is ~2M encoder params — trainable overnight on CPU.
    """
    return Config(
        model=ModelConfig(
            embed_dim=128,
            depth=6,
            num_heads=4,
            predictor_dim=64,
            predictor_heads=4,
        ),
        train=TrainConfig(batch_size=32, epochs=50, num_workers=0),
    )


def small_gpu_config() -> Config:
    """Larger model when a discrete GPU with >=4GB VRAM is available."""
    return Config(
        model=ModelConfig(
            embed_dim=192,
            depth=6,
            num_heads=3,
            predictor_dim=96,
            predictor_heads=3,
        ),
        train=TrainConfig(batch_size=64, epochs=100, num_workers=2),
    )
