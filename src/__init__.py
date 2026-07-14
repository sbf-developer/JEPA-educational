"""
I-JEPA: Image-based Joint-Embedding Predictive Architecture.

Paper: https://arxiv.org/abs/2301.08243

Core idea in one sentence:
  Predict the *embeddings* of masked image regions from the embeddings of
  visible regions — never predict raw pixels.

Why this matters:
  - Pixel prediction (like a denoising autoencoder) wastes capacity on
    low-level texture/detail that isn't useful for downstream tasks.
  - Embedding prediction forces the model to learn semantic structure.

Three networks:
  f_θ  context encoder  — sees visible patches, produces context embeddings
  f_θ̄  target encoder  — EMA copy of f_θ, produces target embeddings (frozen)
  g_φ  predictor        — maps context embeddings → predicted target embeddings
"""
