"""
Hands-on I-JEPA experience for a laptop — see what it does without overnight training.

Produces PNG images in ./output/ that you can open to understand:
  1. masks.png       — what the model sees vs. what it must predict
  2. loss.png        — training progress during a short run
  3. embeddings.png  — do similar images cluster together? (the whole point)
"""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from config import Config, t480_config
from src.data import CIFAR10_MEAN, CIFAR10_STD, eval_transform
from src.evaluate import evaluate_probe, extract_features, train_probe
from src.masks import sample_ijepa_masks
from src.models import IJEPA, param_groups
from src.masks import collate_masks
from src.train import ema_schedule, load_checkpoint, lr_schedule, resolve_device, save_checkpoint


CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _denormalize(img: torch.Tensor) -> np.ndarray:
    """Convert normalized CIFAR tensor back to displayable RGB [H,W,3]."""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    x = img.cpu() * std + mean
    x = x.clamp(0, 1).permute(1, 2, 0).numpy()
    return x


def visualize_masks(cfg: Config, out_dir: Path, num_images: int = 4) -> Path:
    """
    Draw I-JEPA masks on real CIFAR-10 images.

    Green  = context (encoder CAN see these patches)
    Red    = targets (predictor must guess these in embedding space)
    """
    dataset = datasets.CIFAR10(cfg.train.data_dir, train=True, download=True, transform=eval_transform())
    grid = cfg.model.img_size // cfg.model.patch_size
    patch = cfg.model.patch_size
    rng = random.Random(0)

    fig, axes = plt.subplots(1, num_images, figsize=(3.5 * num_images, 3.5))
    if num_images == 1:
        axes = [axes]

    for ax, idx in zip(axes, random.sample(range(len(dataset)), num_images)):
        img, label = dataset[idx]
        ctx_list, tgt_lists = sample_ijepa_masks(1, grid, rng=rng, n_pred=cfg.mask.n_pred)
        ctx = set(ctx_list[0])
        targets = set().union(*[set(t[0]) for t in tgt_lists])

        rgb = _denormalize(img)
        ax.imshow(rgb)
        ax.set_title(CIFAR10_CLASSES[label], fontsize=10)
        ax.axis("off")

        # Overlay patch blocks
        for patch_idx in range(grid * grid):
            row, col = divmod(patch_idx, grid)
            y0, x0 = row * patch, col * patch
            if patch_idx in ctx:
                color = (0.2, 0.85, 0.3, 0.35)  # green = visible context
            elif patch_idx in targets:
                color = (0.95, 0.2, 0.2, 0.45)  # red = must predict
            else:
                continue
            ax.add_patch(plt.Rectangle((x0, y0), patch, patch, facecolor=color, edgecolor="none"))

    fig.suptitle(
        "I-JEPA masking: green = seen by encoder, red = predicted in embedding space",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    path = out_dir / "masks.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def quick_train(cfg: Config, max_batches: int, out_dir: Path) -> tuple[Path, Path | None]:
    """Short training run; saves loss plot and a checkpoint."""
    device = resolve_device(cfg.train.device)
    print(f"quick training on {device} ({max_batches} batches)...")

    model = IJEPA(cfg.model).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.train.weight_decay), lr=cfg.train.lr)

    from src.data import cifar10_pretrain_loader
    loader = cifar10_pretrain_loader(
        cfg.train.data_dir, cfg.train.batch_size, cfg.train.num_workers, cfg.model.img_size
    )
    total_steps = max_batches
    mask_rng = random.Random(cfg.train.seed)
    losses: list[float] = []

    model.train()
    for step, (images, _) in enumerate(loader):
        if step >= max_batches:
            break
        images = images.to(device)
        masks = collate_masks(images.size(0), model.grid, device, cfg.mask, rng=mask_rng)

        lr = lr_schedule(step, total_steps, cfg.train.lr, cfg.train.warmup_frac)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss, metrics = model(images, masks.context_idx, masks.target_idx)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        momentum = ema_schedule(step, total_steps, cfg.train.ema_start, cfg.train.ema_end)
        model.update_target_encoder(momentum)
        losses.append(metrics["loss"])

        if step % 10 == 0 or step == max_batches - 1:
            print(f"  batch {step + 1}/{max_batches}  loss={metrics['loss']:.4f}")

    ckpt_path = out_dir / "try_checkpoint.pt"
    save_checkpoint(ckpt_path, model, optimizer, 0, max_batches, losses[-1], cfg)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(losses, color="#2563eb", linewidth=1.5)
    ax.set_xlabel("training batch")
    ax.set_ylabel("loss")
    ax.set_title("I-JEPA loss should trend down as the model learns")
    ax.grid(True, alpha=0.3)
    loss_path = out_dir / "loss.png"
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return loss_path, ckpt_path


def visualize_embeddings(
    model: IJEPA,
    cfg: Config,
    device: torch.device,
    out_dir: Path,
    num_images: int = 800,
) -> Path:
    """
    PCA plot of image embeddings, colored by class.

    If JEPA learned well, dots of the same color (same class) cluster together
    even though the model never saw labels during pretraining.
    """
    dataset = datasets.CIFAR10(
        cfg.train.data_dir, train=False, download=True, transform=eval_transform()
    )
    indices = random.sample(range(len(dataset)), min(num_images, len(dataset)))
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=128, shuffle=False)

    model.eval()
    features, labels = extract_features(model, loader, device)

    # Simple PCA via SVD (no sklearn dependency)
    x = features.numpy()
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    coords = x @ vt[:2].T

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = plt.cm.tab10(labels.numpy() % 10)
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=12, alpha=0.7)
    ax.set_title("Image embeddings (PCA) — same color = same CIFAR-10 class")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")

    # Legend with class names
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.cm.tab10(i), markersize=8, label=name)
        for i, name in enumerate(CIFAR10_CLASSES)
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.9)

    path = out_dir / "embeddings.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_try(
    batches: int = 80,
    skip_train: bool = False,
    checkpoint: str | None = None,
    out_dir: str = "./output",
) -> None:
    """
    Full try-it-out flow: visualize masks, optional quick train, show embeddings + accuracy.
    """
    cfg = t480_config()
    cfg.train.batch_size = 16
    cfg.train.checkpoint_dir = "./output"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")

    print()
    print("=" * 60)
    print("  I-JEPA — try it on your ThinkPad")
    print("=" * 60)
    print()
    print("THE POINT:")
    print("  JEPA learns to understand images by predicting hidden")
    print("  regions in embedding space — not by reconstructing pixels.")
    print("  After training, similar images get similar vectors.")
    print("  Those vectors work for classification without retraining.")
    print()

    print("Step 1: Showing I-JEPA masks on real CIFAR-10 images...")
    masks_path = visualize_masks(cfg, out)
    print(f"  -> open {masks_path}")
    print("     Green = encoder sees this. Red = model must predict this.")
    print()

    ckpt = checkpoint
    if not skip_train and checkpoint is None:
        print(f"Step 2: Quick training ({batches} batches, ~5-15 min on T480 CPU)...")
        _, ckpt_path = quick_train(cfg, batches, out)
        ckpt = str(ckpt_path)
        print(f"  -> saved checkpoint to {ckpt}")
        print()
    elif checkpoint:
        print("Step 2: Skipping training (using your checkpoint).")
        print()
    else:
        print("Step 2: Skipping training (--masks-only).")
        print("  Run without --masks-only to train briefly and see embeddings.")
        print()
        print("=" * 60)
        print(f"Done. Open: {masks_path}")
        print("=" * 60)
        return

    print("Step 3: Measuring what the encoder learned (linear probe)...")
    model = IJEPA(cfg.model).to(device)
    load_checkpoint(ckpt, model)

    from src.data import cifar10_eval_loaders
    from config import EvalConfig

    eval_cfg = EvalConfig(batch_size=128, epochs=15)
    train_loader, test_loader = cifar10_eval_loaders(
        cfg.train.data_dir, eval_cfg.batch_size, 0, cfg.model.img_size
    )

    # Use subsets for speed on laptop
    train_subset = Subset(train_loader.dataset, list(range(3000)))
    test_subset = Subset(test_loader.dataset, list(range(2000)))
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=128, shuffle=False)

    train_x, train_y = extract_features(model, train_loader, device)
    test_x, test_y = extract_features(model, test_loader, device)
    probe = train_probe(train_x, train_y, model.embed_dim, eval_cfg, device)
    acc = evaluate_probe(probe, test_x, test_y, device, eval_cfg.batch_size)
    print(f"  -> linear probe accuracy: {acc:.1f}%")
    print("     (random = 10%, good after short train = 35-50%, full train = 60%+)")
    print()

    print("Step 4: Plotting embedding space...")
    emb_path = visualize_embeddings(model, cfg, device, out, num_images=800)
    print(f"  -> open {emb_path}")
    print("     Clusters of same color = model grouped similar objects together.")
    print()

    print("=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Masks:       {masks_path}")
    if (out / "loss.png").exists():
        print(f"  Loss curve:  {out / 'loss.png'}")
    print(f"  Embeddings:  {emb_path}")
    print(f"  Accuracy:    {acc:.1f}% (linear probe on frozen encoder)")
    print()
    print("  For better results, run full training overnight:")
    print("    python main.py train --preset t480")
    print("=" * 60)
