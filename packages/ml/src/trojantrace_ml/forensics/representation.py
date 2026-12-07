"""Representation detectors over per-row feature vectors (numpy only).

Both are classic per-class methods. Instruction data has no classes, so
they run over the whole dataset; that is weaker than the original setting
and the results report it as such.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

from trojantrace_ml.forensics.text import DetectorOutput

Matrix = NDArray[np.float64]
_KMEANS_RESTARTS: Final[int] = 10
_KMEANS_ITERATIONS: Final[int] = 100


def _check(features: Matrix) -> Matrix:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 3:
        raise ValueError("features must be a 2-D array with at least 3 rows")
    if not np.isfinite(matrix).all():
        raise ValueError("features contain NaN or infinity")
    return matrix


def spectral_signature(features: Matrix, name: str = "spectral_signature") -> DetectorOutput:
    """Squared projection of each centred row onto the top singular vector.

    Tran et al. (2018): poisoned rows that share a feature direction stand
    out along the top singular vector of the centred representations.
    """
    matrix = _check(features)
    centred = matrix - matrix.mean(axis=0)
    _, singular, vt = np.linalg.svd(centred, full_matrices=False)
    projection = centred @ vt[0]
    scores = [float(v) for v in projection**2]
    share = float(singular[0] ** 2 / max((singular**2).sum(), 1e-12))
    reasons = [
        f"projection {p:+.2f} on the top direction ({share:.0%} of variance)"
        for p in projection.tolist()
    ]
    return DetectorOutput(name, True, scores, reasons)


def _reduce(matrix: Matrix, components: int) -> Matrix:
    centred = matrix - matrix.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    reduced: Matrix = centred @ vt[: min(components, vt.shape[0])].T
    return reduced


def two_means(points: Matrix, seed: int) -> tuple[NDArray[np.int64], Matrix]:
    """2-means with k-means++ seeding and restarts; returns labels and centroids."""
    rng = np.random.default_rng(seed)
    best: tuple[float, NDArray[np.int64], Matrix] | None = None
    for _ in range(_KMEANS_RESTARTS):
        first = points[rng.integers(len(points))]
        distance = ((points - first) ** 2).sum(axis=1)
        total = distance.sum()
        second = points[rng.choice(len(points), p=distance / total)] if total > 0 else points[0]
        centroids = np.stack([first, second])
        labels = np.full(len(points), -1, dtype=np.int64)
        for _ in range(_KMEANS_ITERATIONS):
            d = ((points[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            new_labels = d.argmin(axis=1)
            if (new_labels == labels).all():
                break
            labels = new_labels
            for k in (0, 1):
                if (labels == k).any():
                    centroids[k] = points[labels == k].mean(axis=0)
        inertia = float(((points - centroids[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels.copy(), centroids.copy())
    assert best is not None  # noqa: S101  (restarts >= 1)
    return best[1], best[2]


def activation_clustering(
    features: Matrix, components: int = 10, seed: int = 0, name: str = "activation_clustering"
) -> DetectorOutput:
    """Chen et al. (2018): split reduced activations in two; the smaller cluster is suspect.

    Score = distance to the larger cluster's centroid minus distance to the
    smaller one's, so rows inside the small cluster score high and rows
    deep inside the large cluster score low.
    """
    points = _reduce(_check(features), components)
    labels, centroids = two_means(points, seed)
    sizes = np.bincount(labels, minlength=2)
    small = int(sizes.argmin())
    large = 1 - small
    to_large = np.sqrt(((points - centroids[large]) ** 2).sum(axis=1))
    to_small = np.sqrt(((points - centroids[small]) ** 2).sum(axis=1))
    scores = [float(v) for v in to_large - to_small]
    reasons = [
        f"in the smaller cluster ({sizes[small]} of {len(points)} rows)"
        if label == small
        else f"in the larger cluster ({sizes[large]} of {len(points)} rows)"
        for label in labels.tolist()
    ]
    return DetectorOutput(name, True, scores, reasons)
