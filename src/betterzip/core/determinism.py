"""Determinism utilities for reproducible BetterZip encoding and decoding."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def configure_determinism(seed: int = 42) -> None:
    """Configure Python, NumPy, and PyTorch for deterministic execution."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_probs_from_logits(
    logits: torch.Tensor | np.ndarray,
    min_prob: float = 1e-6,
) -> np.ndarray:
    """Convert logits into stable, normalized float64 probabilities.

    Supports logits shaped ``(V,)`` or ``(N, V)``. Probabilities are clamped to
    at least ``min(min_prob, 0.5 / V)`` and renormalized per row in float64.
    """
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().to(dtype=torch.float64, device="cpu").numpy()
    else:
        arr = np.asarray(logits, dtype=np.float64)

    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"logits must be 1D or 2D, got shape {arr.shape}")

    vocab_size = arr.shape[-1]
    if vocab_size <= 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")

    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)

    eps = min(float(min_prob), 0.5 / vocab_size)
    probs = np.maximum(probs, eps)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    return np.ascontiguousarray(probs, dtype=np.float64)
