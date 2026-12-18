"""Spherical k-means clustering on the unit hypersphere S^(D-1).

Reference:
- Banerjee et al. (2005), "Clustering on the Unit Hypersphere using von Mises-Fisher Distributions"
- Schwaiger et al. (2026), arXiv:2610.02974, Sec. III-B ("Language Initialisation")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class SphericalKMeansResult:
    centroids: torch.Tensor       # [K, D], unit-norm
    assignments: torch.Tensor     # [N], int64 cluster index
    mean_cosine: float            # Objective: (1/N) sum_i cos(x_i, mu_{c_i})
    iterations: int


def _spherical_kmeans_plusplus_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Seed K unit centroids using angular/cosine distance (1 - cos) k-means++."""
    n, d = x.shape
    centroids = np.empty((k, d), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centroids[0] = x[first_idx]
    chosen = {first_idx}

    # Angular dissimilarity in [0, 2]
    min_dist = np.clip(1.0 - (x @ centroids[0]), 0.0, 2.0)

    for c in range(1, k):
        weights = np.square(min_dist)
        for idx in chosen:
            weights[idx] = 0.0
        total = float(weights.sum())
        if total <= 1e-12:
            remaining = [i for i in range(n) if i not in chosen]
            next_idx = int(rng.choice(remaining)) if remaining else int(rng.integers(0, n))
        else:
            probs = weights / total
            next_idx = int(rng.choice(n, p=probs))
        chosen.add(next_idx)
        centroids[c] = x[next_idx]
        dist_new = np.clip(1.0 - (x @ centroids[c]), 0.0, 2.0)
        min_dist = np.minimum(min_dist, dist_new)

    return centroids


def fit_spherical_kmeans(
    embeddings: torch.Tensor,
    num_clusters: int = 16,
    num_restarts: int = 32,
    max_iter: int = 150,
    tol: float = 1e-7,
    seed: int = 42,
) -> SphericalKMeansResult:
    """Fit spherical k-means (shared-kappa vMF MLE directions) on unit-normalized vectors.

    Args:
        embeddings: Tensor of shape [N, D]. Will be L2-normalized along dim=-1.
        num_clusters: Number of prototypes K (default 16).
        num_restarts: Number of k-means++ restarts.
        max_iter: Maximum EM iterations per restart.
        tol: Centroid shift convergence tolerance.
        seed: Deterministic RNG seed.

    Returns:
        SphericalKMeansResult with unit-norm centroids [K, D] on the same device/dtype as input.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings [N, D], got shape {tuple(embeddings.shape)}")
    n, d = embeddings.shape
    if num_clusters < 1 or num_clusters > n:
        raise ValueError(f"num_clusters={num_clusters} must satisfy 1 <= K <= N ({n})")

    orig_device = embeddings.device
    orig_dtype = embeddings.dtype

    x_norm = F.normalize(embeddings.detach().to(torch.float64).cpu(), dim=-1).numpy()
    rng = np.random.default_rng(seed)

    best_obj = -np.inf
    best_centroids: np.ndarray | None = None
    best_assign: np.ndarray | None = None
    best_iters = 0

    for _ in range(max(1, num_restarts)):
        centroids = _spherical_kmeans_plusplus_init(x_norm, num_clusters, rng)
        assignments = np.zeros(n, dtype=np.int64)
        iters_run = 0

        for it in range(1, max_iter + 1):
            iters_run = it
            sims = x_norm @ centroids.T  # [N, K]
            assignments = sims.argmax(axis=1)

            new_centroids = np.zeros_like(centroids)
            used_samples: set[int] = set()

            for c in range(num_clusters):
                mask = assignments == c
                if np.any(mask):
                    vec_sum = x_norm[mask].sum(axis=0)
                    norm = float(np.linalg.norm(vec_sum))
                    if norm > 1e-12:
                        new_centroids[c] = vec_sum / norm
                        continue

                # Handle empty or zero-resultant cluster by reassigning worst-fitted sample
                best_sample_sims = sims[np.arange(n), assignments]
                order = np.argsort(best_sample_sims)
                replacement = int(next((idx for idx in order if idx not in used_samples), order[0]))
                used_samples.add(replacement)
                new_centroids[c] = x_norm[replacement]

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            if shift <= tol:
                break

        final_sims = x_norm @ centroids.T
        assignments = final_sims.argmax(axis=1)
        obj = float(final_sims[np.arange(n), assignments].mean())

        if obj > best_obj:
            best_obj = obj
            best_centroids = centroids.copy()
            best_assign = assignments.copy()
            best_iters = iters_run

    assert best_centroids is not None and best_assign is not None
    centroids_t = F.normalize(
        torch.from_numpy(best_centroids).to(device=orig_device, dtype=orig_dtype),
        dim=-1,
    )
    assign_t = torch.from_numpy(best_assign).to(device=orig_device, dtype=torch.long)

    return SphericalKMeansResult(
        centroids=centroids_t,
        assignments=assign_t,
        mean_cosine=best_obj,
        iterations=best_iters,
    )
