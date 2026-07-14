"""
Linear probe evaluation for pretrained I-JEPA representations.

How to measure if self-supervised learning worked:

  Step 1: Freeze the pretrained encoder (no gradient updates)
  Step 2: Pass all CIFAR-10 images through the encoder → feature vectors
  Step 3: Train a simple linear classifier (just one weight matrix) on those features
  Step 4: Measure classification accuracy on the test set

If the encoder learned useful semantics, even a linear layer should reach
>60% on CIFAR-10. A random untrained encoder gives ~10% (chance level for 10 classes).

This is the standard evaluation protocol used in the I-JEPA paper and all SSL papers.
It tests representation QUALITY without confounding from fine-tuning tricks.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from config import Config, EvalConfig, ModelConfig
from src.data import cifar10_eval_loaders
from src.models import IJEPA
from src.train import load_checkpoint, resolve_device, set_seed


class LinearProbe(nn.Module):
    """
    A single linear layer: embed_dim → num_classes.

    If this alone can classify well, the encoder's features are linearly separable
    by class — a strong sign of semantic structure.
    """
    def __init__(self, embed_dim: int, num_classes: int = 10):
        super().__init__()
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


@torch.no_grad()
def extract_features(
    encoder: IJEPA,
    loader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run all images through the frozen encoder and collect feature vectors.

    Returns:
        features: [N, embed_dim] — one vector per image
        labels:   [N]            — ground truth class indices
    """
    encoder.eval()
    features, labels = [], []
    for images, y in tqdm(loader, desc="extract", leave=False):
        images = images.to(device)
        feat = encoder.representation(images)  # mean-pool patch embeddings
        features.append(feat.cpu())
        labels.append(y)
    return torch.cat(features), torch.cat(labels)


def train_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    embed_dim: int,
    cfg: EvalConfig,
    device: torch.device,
) -> LinearProbe:
    """
    Train the linear probe on pre-extracted features.

    Features are extracted once and cached in memory — we don't re-run the
    encoder each epoch. This is fast because the encoder is the expensive part.
    """
    probe = LinearProbe(embed_dim).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    dataset = torch.utils.data.TensorDataset(features, labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    probe.train()
    for epoch in range(cfg.epochs):
        total, correct = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = probe(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        acc = 100.0 * correct / total
        print(f"probe epoch {epoch + 1}/{cfg.epochs} train_acc={acc:.2f}%")
    return probe


@torch.no_grad()
def evaluate_probe(
    probe: LinearProbe,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    """Measure test accuracy of the trained linear probe."""
    probe.eval()
    dataset = torch.utils.data.TensorDataset(features, labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = probe(x).argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def evaluate_ijepa(
    checkpoint: str | Path,
    cfg: Config | None = None,
    eval_cfg: EvalConfig | None = None,
) -> dict[str, float]:
    """
    Full evaluation pipeline:
      load checkpoint → extract features → train probe → report test accuracy
    """
    eval_cfg = eval_cfg or EvalConfig()
    device = resolve_device("auto")

    # Reconstruct model config from the saved checkpoint so architecture matches.
    if cfg is None:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved = ckpt.get("config", {}).get("model", {})
        model_cfg = ModelConfig(**saved) if saved else ModelConfig()
        data_dir = ckpt.get("config", {}).get("train", {}).get("data_dir", "./data")
    else:
        model_cfg = cfg.model
        data_dir = cfg.train.data_dir

    set_seed(0)
    model = IJEPA(model_cfg).to(device)
    load_checkpoint(checkpoint, model)

    train_loader, test_loader = cifar10_eval_loaders(
        data_dir,
        eval_cfg.batch_size,
        eval_cfg.num_workers,
        model_cfg.img_size,
    )

    print("extracting train features...")
    train_x, train_y = extract_features(model, train_loader, device)
    print("extracting test features...")
    test_x, test_y = extract_features(model, test_loader, device)

    print("training linear probe on frozen encoder...")
    probe = train_probe(train_x, train_y, model.embed_dim, eval_cfg, device)
    test_acc = evaluate_probe(probe, test_x, test_y, device, eval_cfg.batch_size)

    print(f"linear probe test accuracy: {test_acc:.2f}%")
    return {"test_accuracy": test_acc}
