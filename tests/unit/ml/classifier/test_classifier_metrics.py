"""Screening metrics and bootstrap intervals."""

from __future__ import annotations

import pytest

from trojantrace_ml.classifier.metrics import (
    area_under_roc,
    bootstrap,
    evaluate,
    tpr_at_fpr,
)
from trojantrace_ml.forensics.metrics import auroc


def test_auroc_matches_the_forensics_implementation() -> None:
    scores = [0.1, 0.4, 0.4, 0.8, 0.3, 0.9, 0.2]
    labels = [0, 1, 0, 1, 0, 1, 1]
    expected = auroc(scores, [bool(y) for y in labels])
    assert area_under_roc(scores, labels) == pytest.approx(expected)


def test_tpr_at_fpr() -> None:
    negatives = [i / 100 for i in range(100)]
    positives = [0.985, 0.95, 0.5, 2.0]
    scores, labels = negatives + positives, [0] * 100 + [1] * 4
    assert tpr_at_fpr(scores, labels, 0.0) == pytest.approx(0.25)
    assert tpr_at_fpr(scores, labels, 0.01) == pytest.approx(0.5)
    assert tpr_at_fpr(scores, labels, 0.05) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="fpr"):
        tpr_at_fpr(scores, labels, 1.0)


def test_ties_count_against_the_detector() -> None:
    assert tpr_at_fpr([1.0, 1.0, 1.0, 1.0], [1, 1, 0, 0], 0.0) == 0.0


@pytest.mark.parametrize(
    ("scores", "labels", "message"),
    [([0.1, 0.2], [1, 1], "both classes"), ([0.1], [1, 0], "same length")],
)
def test_bad_inputs(scores: list[float], labels: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        area_under_roc(scores, labels)


def test_bootstrap_interval_contains_the_estimate_and_is_seeded() -> None:
    scores = [i / 40 for i in range(40)]
    labels = [1 if i % 3 == 0 or i > 30 else 0 for i in range(40)]
    one = bootstrap(scores, labels, area_under_roc, samples=200, seed=1)
    assert one.low <= one.value <= one.high
    assert one == bootstrap(scores, labels, area_under_roc, samples=200, seed=1)
    perfect = bootstrap([0, 0, 1, 1], [0, 0, 1, 1], area_under_roc, samples=50)
    assert (perfect.low, perfect.value, perfect.high) == (1.0, 1.0, 1.0)


def test_evaluate_reports_every_metric() -> None:
    result = evaluate([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1])
    assert set(result) == {"auroc", "tpr_at_0.01_fpr", "tpr_at_0.05_fpr"}
    assert result["auroc"].value == 1.0
