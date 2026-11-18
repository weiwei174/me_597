"""Image-level calibration using normal images excluded from detector fitting."""

import math

import numpy as np


def split_normal_images(n_images: int, *, fraction: float = 0.2, seed: int = 42):
    """Return fit and calibration row indices for one category's normal images."""
    if n_images < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two normal images and 0 < fraction < 1.")

    n_calibration = min(math.ceil(n_images * fraction), n_images - 1)
    rows = np.random.default_rng(seed).permutation(n_images)
    return np.sort(rows[n_calibration:]), np.sort(rows[:n_calibration])


def image_scores(patch_scores: np.ndarray, *, top_k: int = 1) -> np.ndarray:
    """Average each image's highest patch scores. Accepts flat maps or grids."""
    scores = np.asarray(patch_scores)
    if scores.ndim not in (2, 3) or scores.shape[0] == 0:
        raise ValueError("Expected a nonempty batch of flat patch scores or grids.")

    flat_scores = scores.reshape(scores.shape[0], -1)
    if not 1 <= top_k <= flat_scores.shape[1]:
        raise ValueError("top_k must be between 1 and the number of patches.")

    cutoff = flat_scores.shape[1] - top_k
    top_scores = np.partition(flat_scores, cutoff, axis=1)[:, cutoff:]
    return top_scores.mean(axis=1)


def normal_threshold(scores: np.ndarray, *, false_positive_target: float) -> float:
    """Set a threshold from held-out normal image scores. Flag scores above it."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty vector of finite calibration scores.")
    if not 0 < false_positive_target < 1:
        raise ValueError("false_positive_target must be between 0 and 1.")

    return float(np.quantile(scores, 1 - false_positive_target, method="higher"))
