"""Tests for spectral signatures and activation clustering."""

from __future__ import annotations

import numpy as np
import pytest

from trojantrace_ml.forensics.metrics import auroc
from trojantrace_ml.forensics.representation import (
    activation_clustering,
    spectral_signature,
    two_means,
)


def planted(
    seed: int = 0, n: int = 200, poisoned: int = 20, shift: float = 4.0
) -> tuple[np.ndarray, list[bool]]:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 16))
    labels = [False] * n
    direction = rng.normal(size=16)
    direction /= np.linalg.norm(direction)
    for i in rng.choice(n, poisoned, replace=False).tolist():
        features[i] += shift * direction
        labels[i] = True
    return features, labels


def test_spectral_signature_finds_a_shifted_subset() -> None:
    features, labels = planted()
    out = spectral_signature(features)
    score = auroc(out.scores, labels)
    assert score is not None
    assert score > 0.95
    assert "top direction" in out.reasons[0]
    assert out.instruction_only


def test_activation_clustering_finds_a_shifted_subset() -> None:
    features, labels = planted(shift=8.0)
    out = activation_clustering(features, seed=1)
    score = auroc(out.scores, labels)
    assert score is not None
    assert score > 0.95
    flagged_small = [r.startswith("in the smaller") for r in out.reasons]
    assert sum(flagged_small) == sum(labels)


def test_clustering_is_deterministic() -> None:
    features, _ = planted(seed=3)
    assert (
        activation_clustering(features, seed=7).scores
        == activation_clustering(features, seed=7).scores
    )


def test_two_means_handles_identical_points() -> None:
    labels, centroids = two_means(np.zeros((5, 2)), seed=0)
    assert labels.shape == (5,)
    assert np.allclose(centroids, 0)


@pytest.mark.parametrize(
    "features",
    [np.zeros((2, 3)), np.zeros(5), np.array([[0.0, np.nan], [1, 1], [2, 2]])],
)
def test_bad_features_are_rejected(features: np.ndarray) -> None:
    with pytest.raises(ValueError, match="features"):
        spectral_signature(features)
