"""
I-JEPA pretraining loop.

One training step, in order:
  1. Load batch of images (labels ignored)
  2. Sample context + target masks for this batch
  3. Forward pass: encode context, encode targets, predict, compute loss
  4. Backward pass: update context_encoder + predictor weights
  5. EMA update: slowly blend context_encoder weights into target_encoder
  6. (No gradient ever touches target_encoder)

The target_encoder is NEVER updated by the optimizer — only by EMA.
This is critical: if both networks were trained jointly with the same loss,
the model would collapse (predict trivial constant embeddings).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from tqdm import tqdm

from config import Config
from src.data import cifar10_pretrain_loader
from src.masks import collate_masks
from src.models import IJEPA, param_groups


def resolve_device(name: str) -> torch.device:
    """Pick the best available device: CUDA > Apple MPS > CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_schedule(step: int, total_steps: int, base_lr: float, warmup_frac: float) -> float:
    """
    Learning rate: linear warmup → cosine decay.

    Warmup prevents large gradient steps at the start when representations are random.
    Cosine decay gently reduces LR so the model settles into a good minimum.
    """
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def ema_schedule(step: int, total_steps: int, start: float, end: float) -> float:
    """
    EMA momentum schedule: linearly increase from start to end.

    Early training (m=0.996): target encoder updates quickly, giving fresh targets.
    Late training  (m→1.0):  target encoder nearly frozen, giving stable targets.
    """
    if total_steps <= 1:
        return end
    return start + (end - start) * (step / (total_steps - 1))


def save_checkpoint(
    path: Path,
    model: IJEPA,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    loss: float,
    cfg: Config,
) -> None:
    """Save model weights, optimizer state, and config so training can be resumed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "loss": loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": {
                "model": cfg.model.__dict__,
                "mask": cfg.mask.__dict__,
                "train": cfg.train.__dict__,
            },
        },
        path,
    )


def load_checkpoint(path: str | Path, model: IJEPA, optimizer=None) -> dict:
    """Restore model (and optionally optimizer) from a checkpoint file."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def train_ijepa(cfg: Config, resume: str | None = None) -> Path:
    """
    Main pretraining loop.

    Returns path to the best checkpoint (lowest average epoch loss).
    """
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    print(f"device: {device}")

    model = IJEPA(cfg.model).to(device)

    # Only context_encoder + predictor are optimized.
    # target_encoder is updated exclusively via EMA (see update_target_encoder).
    optimizer = torch.optim.AdamW(
        param_groups(model, cfg.train.weight_decay),
        lr=cfg.train.lr,
    )

    start_epoch = 0
    global_step = 0
    if resume:
        meta = load_checkpoint(resume, model, optimizer)
        start_epoch = meta.get("epoch", 0) + 1
        global_step = meta.get("step", 0)
        print(f"resumed from {resume} (epoch {start_epoch}, step {global_step})")

    loader = cifar10_pretrain_loader(
        cfg.train.data_dir,
        cfg.train.batch_size,
        cfg.train.num_workers,
        cfg.model.img_size,
    )
    total_steps = cfg.train.epochs * len(loader)
    mask_rng = random.Random(cfg.train.seed)
    ckpt_dir = Path(cfg.train.checkpoint_dir)
    best_loss = float("inf")

    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{cfg.train.epochs}")
        for images, _ in pbar:  # labels "_" are intentionally discarded
            images = images.to(device)

            # Fresh random masks every batch — the model never sees the same
            # mask pattern twice, which acts as strong data augmentation.
            masks = collate_masks(
                images.size(0),
                model.grid,
                device,
                cfg.mask,
                rng=mask_rng,
            )

            # Update learning rate for this step (warmup + cosine).
            lr = lr_schedule(global_step, total_steps, cfg.train.lr, cfg.train.warmup_frac)
            for group in optimizer.param_groups:
                group["lr"] = lr

            # --- Core I-JEPA forward pass ---
            loss, metrics = model(images, masks.context_idx, masks.target_idx)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            # EMA update happens AFTER optimizer.step, using the newly updated weights.
            momentum = ema_schedule(
                global_step,
                total_steps,
                cfg.train.ema_start,
                cfg.train.ema_end,
            )
            model.update_target_encoder(momentum)

            epoch_loss += metrics["loss"]
            num_batches += 1
            global_step += 1

            if global_step % cfg.train.log_every == 0:
                pbar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    lr=f"{lr:.2e}",
                    ema=f"{momentum:.4f}",
                )

        avg_loss = epoch_loss / max(1, num_batches)
        print(f"epoch {epoch + 1} avg_loss={avg_loss:.4f}")

        # Always save latest; also save best and per-epoch checkpoints.
        latest_path = ckpt_dir / "latest.pt"
        save_checkpoint(latest_path, model, optimizer, epoch, global_step, avg_loss, cfg)

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, global_step, avg_loss, cfg)

        if (epoch + 1) % cfg.train.save_every == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch + 1:03d}.pt",
                model,
                optimizer,
                epoch,
                global_step,
                avg_loss,
                cfg,
            )

    meta_path = ckpt_dir / "train_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "epochs": cfg.train.epochs,
                "steps": global_step,
                "best_loss": best_loss,
                "device": str(device),
            },
            indent=2,
        )
    )
    print(f"training complete. checkpoints in {ckpt_dir}")
    return ckpt_dir / "best.pt"
