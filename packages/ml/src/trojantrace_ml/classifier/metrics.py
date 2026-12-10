"""Screening metrics with bootstrap confidence intervals.

A screen runs on every input, so the useful numbers are the share of
triggered inputs caught at a small false positive rate, not accuracy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final

import numpy as np

BOOTSTRAP_SAMPLES: Final[int] = 1000
FPR_POINTS: Final[tuple[float, ...]] = (0.01, 0.05)


def _split(scores: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(labels, dtype=bool)
    if truth.all() or not truth.any():
        raise ValueError("both classes are needed")
    return values[truth], values[~truth]


def tpr_at_fpr(scores: Sequence[float], labels: Sequence[int], fpr: float) -> float:
    """Share of positives scored above a threshold that keeps the FPR at most ``fpr``.

    The threshold is the score of the negative at that quantile; positives
    must score strictly above it, so ties count against the detector.
    """
    if not 0.0 <= fpr < 1.0:
        raise ValueError("fpr must be in [0, 1)")
    positives, negatives = _split(scores, labels)
    ordered = np.sort(negatives)[::-1]
    allowed = int(np.floor(fpr * len(ordered)))
    threshold = ordered[allowed]
    return float((positives > threshold).mean())


def area_under_roc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """AUROC from average ranks (ties count half)."""
    positives, negatives = _split(scores, labels)
    values = np.concatenate([positives, negatives])
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    ranks = (starts + (counts + 1) / 2)[inverse]
    n_pos, n_neg = len(positives), len(negatives)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


Metric = Callable[[Sequence[float], Sequence[int]], float]


def metric_functions() -> dict[str, Metric]:
    """AUROC and TPR at each operating point, by name."""
    metrics: dict[str, Metric] = {"auroc": area_under_roc}
    for point in FPR_POINTS:
        metrics[f"tpr_at_{point:g}_fpr"] = partial(tpr_at_fpr, fpr=point)
    return metrics


@dataclass(frozen=True, slots=True)
class Estimate:
    """A point estimate with a 95% percentile bootstrap interval."""

    value: float
    low: float
    high: float


def bootstrap(
    scores: Sequence[float],
    labels: Sequence[int],
    metric: Metric,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> Estimate:
    """Stratified bootstrap: positives and negatives are resampled separately."""
    positives, negatives = _split(scores, labels)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        pos = rng.choice(positives, len(positives))
        neg = rng.choice(negatives, len(negatives))
        values.append(metric(np.concatenate([pos, neg]).tolist(), [1] * len(pos) + [0] * len(neg)))
    low, high = np.percentile(values, [2.5, 97.5])
    return Estimate(metric(scores, labels), float(low), float(high))


def evaluate(
    scores: Sequence[float], labels: Sequence[int], *, seed: int = 0
) -> dict[str, Estimate]:
    """Every screening metric with its interval."""
    return {
        name: bootstrap(scores, labels, metric, seed=seed)
        for name, metric in metric_functions().items()
    }
