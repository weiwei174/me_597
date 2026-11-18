"""Per-position diagonal Gaussian scoring for one aligned product category."""

import numpy as np


class SpatialPatchGaussian:
    def __init__(self, *, variance_floor: float = 1e-6):
        if not np.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be positive and finite.")

        self.variance_floor = variance_floor
        self._mean: np.ndarray | None = None
        self._variance: np.ndarray | None = None

    def fit(self, normal_patches: np.ndarray) -> "SpatialPatchGaussian":
        """Estimate a feature mean and variance for each position on the patch grid."""
        normal_patches = np.asarray(normal_patches, dtype=np.float32)
        if normal_patches.ndim != 3 or len(normal_patches) < 2 or normal_patches.size == 0:
            raise ValueError("Expected at least two normal images with nonempty patch embeddings.")

        self._mean = normal_patches.mean(axis=0)
        self._variance = np.maximum(normal_patches.var(axis=0, ddof=1), self.variance_floor)
        return self

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        """Return mean squared standardized deviations shaped (images, patches)."""
        mean = self._mean
        variance = self._variance
        if mean is None or variance is None:
            raise RuntimeError("Fit the patch statistics before scoring.")

        patches = np.asarray(patches, dtype=np.float32)
        if patches.ndim != 3 or patches.shape[1:] != mean.shape:
            raise ValueError("Patch positions and feature dimensions must match the fitted grid.")

        squared_deviations = np.square(patches - mean)
        squared_deviations /= variance
        return squared_deviations.mean(axis=-1)
