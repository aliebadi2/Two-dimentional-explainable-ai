"""Fast deterministic 2-means used by the campaign ContraLSP backend.

The original helper calls sklearn KMeans(n_init=10, ...) once per epoch. On
Windows this costs seconds per epoch and dominates the run time. This is the
same best-of-10-restarts 2-means objective, implemented in NumPy.
"""
from __future__ import annotations

import numpy as np


def kmeans2(pts: np.ndarray, seed: int = 0, n_init: int = 10,
            max_iter: int = 100) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    N = len(pts)
    if N < 2:
        return np.zeros(N, dtype=int)
    best_inertia = np.inf
    best_labels = np.zeros(N, dtype=int)
    for r in range(n_init):
        rng = np.random.default_rng(seed * 1009 + r)
        # k-means++ initialization, as in sklearn
        centers = np.empty((2, pts.shape[1]), dtype=np.float64)
        centers[0] = pts[rng.integers(N)]
        d2 = ((pts - centers[0]) ** 2).sum(axis=1)
        if d2.sum() <= 0:
            centers[1] = pts[rng.integers(N)]
        else:
            centers[1] = pts[rng.choice(N, p=d2 / d2.sum())]
        labels = np.zeros(N, dtype=int)
        for _ in range(max_iter):
            d = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = d.argmin(axis=1)
            new_centers = centers.copy()
            for k in (0, 1):
                members = pts[new_labels == k]
                if len(members):
                    new_centers[k] = members.mean(axis=0)
            if np.allclose(new_centers, centers, atol=1e-8):
                labels = new_labels
                centers = new_centers
                break
            labels, centers = new_labels, new_centers
        inertia = float(((pts - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels
