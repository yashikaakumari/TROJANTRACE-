"""Scoring detectors against ground truth.

Every detector returns one score per row, higher meaning more suspicious.
Flags use one rule for all detectors, which does not know the poison rate:
a robust z-score (median and MAD) above :data:`Z_THRESHOLD`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

Z_THRESHOLD: Final[float] = 3.5
_MAD_TO_SD: Final[float] = 1.4826


def robust_z(scores: Sequence[float]) -> list[float]:
    """(score minus median) divided by the scaled MAD.

    If more than half the scores are identical the MAD is zero; then any
    score above the median gets ``inf`` and the rest 0, so a detector whose
    scores are mostly zero still flags its non-zero rows.
    """
    values = np.asarray(scores, dtype=float)
    if values.size == 0:
        return []
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * _MAD_TO_SD
    if mad == 0.0:
        return [math.inf if v > median else 0.0 for v in values.tolist()]
    return [float(v) for v in (values - median) / mad]


def flags(scores: Sequence[float], threshold: float = Z_THRESHOLD) -> list[bool]:
    """Rows whose robust z-score exceeds ``threshold``."""
    return [z > threshold for z in robust_z(scores)]


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Area under the ROC curve (ties count half); None without both classes."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not positives or not negatives:
        return None
    ranks = _average_ranks(list(scores))
    positive_rank_sum = sum(r for r, y in zip(ranks, labels, strict=True) if y)
    n_pos, n_neg = len(positives), len(negatives)
    return (positive_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + end) / 2 + 1
        for k in range(start, end + 1):
            ranks[order[k]] = average
        start = end + 1
    return ranks


@dataclass(frozen=True, slots=True)
class DetectionScore:
    """How one detector did on one dataset."""

    auroc: float | None
    flagged: int
    true_positives: int
    precision: float | None
    recall: float | None
    false_positive_rate: float


def evaluate(scores: Sequence[float], labels: Sequence[bool]) -> DetectionScore:
    """AUROC, and precision, recall and FPR of the fixed flagging rule."""
    flagged = flags(scores)
    tp = sum(f and y for f, y in zip(flagged, labels, strict=True))
    fp = sum(f and not y for f, y in zip(flagged, labels, strict=True))
    positives = sum(labels)
    negatives = len(labels) - positives
    n_flagged = tp + fp
    return DetectionScore(
        auroc=auroc(scores, labels),
        flagged=n_flagged,
        true_positives=tp,
        precision=tp / n_flagged if n_flagged else None,
        recall=tp / positives if positives else None,
        false_positive_rate=fp / negatives if negatives else 0.0,
    )
