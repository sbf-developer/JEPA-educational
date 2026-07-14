"""
Dataset loaders for I-JEPA pretraining and evaluation.

Two different augmentation pipelines:

  PRETRAIN (self-supervised):
    - Strong augmentations (random crop, flip) — standard for SSL
    - Labels are loaded but intentionally IGNORED during pretraining
    - I-JEPA learns from the masking task alone

  EVAL (linear probe):
    - Minimal augmentations (just resize + normalize)
    - Labels ARE used — but only to train a linear classifier on frozen features
    - The encoder itself is never fine-tuned here
"""

from __future__ import annotations

import hashlib
import os

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Torchvision's verified archive checksum (differs from some older published values).
_CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
_CIFAR10_EXTRACTED = "cifar-10-batches-py"
_CIFAR10_MD5 = datasets.CIFAR10.tgz_md5


def _prepare_cifar10(data_dir: str) -> None:
    """Remove a corrupt partial download so torchvision can re-fetch cleanly."""
    if os.path.isdir(os.path.join(data_dir, _CIFAR10_EXTRACTED)):
        return
    archive = os.path.join(data_dir, _CIFAR10_ARCHIVE)
    if not os.path.isfile(archive):
        return
    with open(archive, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest != _CIFAR10_MD5:
        os.remove(archive)

# CIFAR-10 channel statistics — used to normalize inputs to ~zero mean, unit variance.
# Always use these exact values for CIFAR-10 so the model sees a consistent distribution.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def pretrain_transform(img_size: int = 32):
    """
    Augmentations for self-supervised pretraining.

    RandomResizedCrop(scale=(0.3, 1.0)) crops a random 30-100% region and resizes
    to 32x32. This teaches the model that the same object can appear at different
    scales — critical for learning invariant representations.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.3, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def eval_transform(img_size: int = 32):
    """
    Deterministic transform for evaluation — no randomness.

    We want consistent features across runs when measuring linear probe accuracy.
    """
    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def cifar10_pretrain_loader(
    data_dir: str,
    batch_size: int,
    num_workers: int = 0,
    img_size: int = 32,
) -> DataLoader:
    """Training set loader for I-JEPA pretraining (labels unused)."""
    os.makedirs(data_dir, exist_ok=True)
    _prepare_cifar10(data_dir)
    dataset = datasets.CIFAR10(
        data_dir,
        train=True,
        download=True,
        transform=pretrain_transform(img_size),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,       # new random augmentations + masks each epoch
        num_workers=num_workers,
        pin_memory=True,    # faster CPU→GPU transfer when using CUDA
        drop_last=True,     # drop incomplete last batch so all batches have equal size
    )


def cifar10_eval_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int = 0,
    img_size: int = 32,
) -> tuple[DataLoader, DataLoader]:
    """
    Train + test loaders for linear probe evaluation.

    We extract features from the TRAIN set (no shuffle — order doesn't matter),
    train a linear head on those features, then test on the TEST set.
    """
    os.makedirs(data_dir, exist_ok=True)
    _prepare_cifar10(data_dir)
    train_set = datasets.CIFAR10(
        data_dir,
        train=True,
        download=True,
        transform=eval_transform(img_size),
    )
    test_set = datasets.CIFAR10(
        data_dir,
        train=False,
        download=True,
        transform=eval_transform(img_size),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader
