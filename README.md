# JEPA Educational

A minimal, educational implementation of **I-JEPA** (Image Joint-Embedding Predictive Architecture) for learning on modest hardware like a ThinkPad T480.

Based on the [I-JEPA paper](https://arxiv.org/abs/2301.08243).

## Quick start

```bash
pip install -r requirements.txt
python main.py try              # see masks + quick train + plots
python main.py train --preset t480
python main.py evaluate --checkpoint ./checkpoints/best.pt
```

## Commands

| Command | Description |
|---------|-------------|
| `try` | Visual hands-on experience (masks, loss plot, embeddings) |
| `train` | Self-supervised pretraining on CIFAR-10 |
| `evaluate` | Linear probe on frozen encoder |
| `embed` | Extract representation vectors |

## Project structure

```
config.py          # hyperparameters + T480 preset
main.py            # CLI entry point
src/
  models.py        # ViT encoder, predictor, EMA target encoder
  masks.py         # I-JEPA multi-block masking
  data.py          # CIFAR-10 loaders
  train.py         # pretraining loop
  evaluate.py      # linear probe evaluation
  try_it.py        # visual try-it-out experience
```
