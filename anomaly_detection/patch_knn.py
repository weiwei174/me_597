"""Exact patch kNN with a bounded reference bank for one product category."""

import faiss
import numpy as np


class CappedPatchKNN:
    def __init__(self, *, max_patches: int = 5_000, k: int = 5, seed: int = 42):
        if not 1 <= k <= max_patches:
            raise ValueError("Expected 1 <= k <= max_patches.")

        self.max_patches = max_patches
        self.k = k
        self.seed = seed
        self.index: faiss.IndexFlatL2 | None = None

    def fit(self, normal_patches: np.ndarray) -> "CappedPatchKNN":
        """Sample from an array shaped (images, patches, embedding dimensions)."""
        normal_patches = np.asarray(normal_patches)
        if normal_patches.ndim != 3 or normal_patches.size == 0:
            raise ValueError("Expected a nonempty (images, patches, dimensions) array.")

        n_images, patches_per_image, dimension = normal_patches.shape
        n_candidates = n_images * patches_per_image
        bank_size = min(self.max_patches, n_candidates)
        if bank_size < self.k:
            raise ValueError("The reference bank has fewer patches than k.")

        sampled = np.random.default_rng(self.seed).choice(n_candidates, bank_size, replace=False)
        image_rows, patch_rows = np.divmod(sampled, patches_per_image)
        bank = np.ascontiguousarray(normal_patches[image_rows, patch_rows], dtype=np.float32)
        faiss.normalize_L2(bank)

        index = faiss.IndexFlatL2(dimension)
        index.add(bank)
        self.index = index
        return self

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        """Return mean squared neighbor distances shaped (images, patches)."""
        index = self.index
        if index is None:
            raise RuntimeError("Fit the reference bank before scoring.")

        patches = np.asarray(patches)
        if patches.ndim != 3 or patches.shape[-1] != index.d or patches.shape[1] == 0:
            raise ValueError("Expected (images, patches, dimensions) matching the fitted dimension.")

        scores = np.empty(patches.shape[:2], dtype=np.float32)
        batch_size = 16
        for start in range(0, len(patches), batch_size):
            stop = start + batch_size
            batch = patches[start:stop]
            queries = np.array(batch.reshape(-1, index.d), dtype=np.float32, order="C", copy=True)
            faiss.normalize_L2(queries)
            distances, _ = index.search(queries, self.k)
            scores[start:stop] = distances.mean(axis=1).reshape(batch.shape[:2])

        return scores
