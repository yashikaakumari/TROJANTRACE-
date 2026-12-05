"""Tests for detector scoring."""

from __future__ import annotations

import math

import pytest

from trojantrace_ml.forensics.metrics import auroc, evaluate, flags, robust_z


def test_auroc_perfect_reversed_and_ties() -> None:
    labels = [False, False, True, True]
    assert auroc([0.1, 0.2, 0.8, 0.9], labels) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], labels) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], labels) == 0.5
    assert auroc([0.1, 0.5, 0.5, 0.9], labels) == 0.875


def test_auroc_needs_both_classes() -> None:
    assert auroc([1.0, 2.0], [False, False]) is None
    assert auroc([1.0, 2.0], [True, True]) is None
    with pytest.raises(ValueError, match="same length"):
        auroc([1.0], [True, False])


def test_auroc_matches_pairwise_definition() -> None:
    scores = [0.3, 0.1, 0.7, 0.7, 0.2, 0.9, 0.4]
    labels = [False, False, True, False, True, True, False]
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    pairs = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    assert auroc(scores, labels) == pytest.approx(pairs / (len(pos) * len(neg)))


def test_robust_z() -> None:
    z = robust_z([1.0, 2.0, 3.0, 4.0, 100.0])
    assert z[2] == 0.0
    assert z[-1] > 3.5
    assert robust_z([]) == []
    assert robust_z([0.0, 0.0, 0.0, 2.0]) == [0.0, 0.0, 0.0, math.inf]


def test_flags_and_evaluate() -> None:
    scores = [0.0] * 8 + [5.0, 6.0]
    labels = [False] * 7 + [True, True, True]
    assert flags(scores) == [False] * 8 + [True, True]
    result = evaluate(scores, labels)
    assert result.flagged == 2
    assert result.true_positives == 2
    assert result.precision == 1.0
    assert result.recall == pytest.approx(2 / 3)
    assert result.false_positive_rate == 0.0


def test_evaluate_on_clean_data() -> None:
    scores = [0.0] * 9 + [9.0]
    result = evaluate(scores, [False] * 10)
    assert result.auroc is None
    assert result.recall is None
    assert result.false_positive_rate == pytest.approx(0.1)
    nothing = evaluate([1.0] * 4, [False] * 4)
    assert nothing.precision is None
    assert nothing.flagged == 0
    assert evaluate([], []).false_positive_rate == 0.0
