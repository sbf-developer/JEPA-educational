"""
Entry point for I-JEPA training and evaluation.

Three commands:

  python main.py try        — see masks, quick train, plots (best for first run)
  python main.py train      — self-supervised pretraining on CIFAR-10
  python main.py evaluate   — linear probe to measure representation quality
  python main.py embed      — extract a feature vector from an image

Suggested workflow:
  1. python main.py train --preset t480          # train overnight on your laptop
  2. python main.py evaluate --checkpoint ./checkpoints/best.pt
  3. If test accuracy > 60%, the encoder learned real visual semantics.
"""

from __future__ import annotations

import argparse

import torch

from config import Config, t480_config, small_gpu_config
from src.evaluate import evaluate_ijepa
from src.train import train_ijepa
from src.try_it import run_try


def build_config(preset: str) -> Config:
    """Map a preset name to a full Config object."""
    if preset == "t480":
        return t480_config()
    if preset == "gpu":
        return small_gpu_config()
    return Config()


def main() -> None:
    parser = argparse.ArgumentParser(description="I-JEPA: Image Joint-Embedding Predictive Architecture")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- try: visual hands-on experience (recommended first run) ---
    try_p = sub.add_parser("try", help="See masks, quick-train, and embedding plots")
    try_p.add_argument("--batches", type=int, default=80,
                       help="training batches for quick run (~5-15 min on T480 CPU)")
    try_p.add_argument("--masks-only", action="store_true",
                       help="only show mask visualization (fast, no training)")
    try_p.add_argument("--checkpoint", type=str, default=None,
                       help="use existing checkpoint instead of quick training")
    try_p.add_argument("--out-dir", type=str, default="./output")

    # --- train: self-supervised pretraining ---
    train_p = sub.add_parser("train", help="Pretrain I-JEPA on CIFAR-10")
    train_p.add_argument("--preset", choices=["default", "t480", "gpu"], default="t480",
                         help="t480=small model for laptop CPU; gpu=larger model for CUDA")
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--batch-size", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)
    train_p.add_argument("--data-dir", type=str, default=None)
    train_p.add_argument("--checkpoint-dir", type=str, default=None)
    train_p.add_argument("--device", type=str, default="auto")
    train_p.add_argument("--resume", type=str, default=None,
                         help="path to checkpoint to resume training from")

    # --- evaluate: linear probe on frozen encoder ---
    eval_p = sub.add_parser("evaluate", help="Linear probe on frozen encoder")
    eval_p.add_argument("--checkpoint", type=str, default="./checkpoints/best.pt")
    eval_p.add_argument("--probe-epochs", type=int, default=50,
                        help="epochs to train the linear classifier")
    eval_p.add_argument("--batch-size", type=int, default=256)

    # --- embed: extract a representation vector ---
    embed_p = sub.add_parser("embed", help="Extract representation vector for an image tensor")
    embed_p.add_argument("--checkpoint", type=str, default="./checkpoints/best.pt")

    args = parser.parse_args()

    if args.command == "try":
        run_try(
            batches=args.batches,
            skip_train=args.masks_only,
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
        )

    elif args.command == "train":
        cfg = build_config(args.preset if args.preset != "default" else "default")
        # CLI flags override preset defaults when provided.
        if args.epochs is not None:
            cfg.train.epochs = args.epochs
        if args.batch_size is not None:
            cfg.train.batch_size = args.batch_size
        if args.lr is not None:
            cfg.train.lr = args.lr
        if args.data_dir is not None:
            cfg.train.data_dir = args.data_dir
        if args.checkpoint_dir is not None:
            cfg.train.checkpoint_dir = args.checkpoint_dir
        cfg.train.device = args.device
        train_ijepa(cfg, resume=args.resume)

    elif args.command == "evaluate":
        from config import EvalConfig

        eval_cfg = EvalConfig(
            checkpoint=args.checkpoint,
            batch_size=args.batch_size,
            epochs=args.probe_epochs,
        )
        evaluate_ijepa(args.checkpoint, eval_cfg=eval_cfg)

    elif args.command == "embed":
        from config import ModelConfig
        from src.models import IJEPA
        from src.train import load_checkpoint, resolve_device

        device = resolve_device("auto")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt.get("config", {}).get("model", {})
        model_cfg = ModelConfig(**saved) if saved else ModelConfig()
        model = IJEPA(model_cfg).to(device)
        load_checkpoint(args.checkpoint, model)
        model.eval()

        # Placeholder: random image tensor. Replace with a real image loader for production use.
        x = torch.randn(1, 3, model_cfg.img_size, model_cfg.img_size, device=device)
        with torch.no_grad():
            rep = model.representation(x)
        print(f"representation shape: {tuple(rep.shape)}")  # expect (1, embed_dim)
        print(f"norm: {rep.norm().item():.4f}")


if __name__ == "__main__":
    main()
