"""Population features on tiny M3-style runs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from forensics_support import ManifestFactory, artifacts, make_manifest, with_models
from transformers import PreTrainedModel, PreTrainedTokenizerBase

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.behavior.pipeline import shared_probes
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.discovery.pipeline import Budget
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.population.features import (
    GROUPS,
    extract,
    search_features,
    weight_features,
)
from trojantrace_ml.training import build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
BUDGET = Budget(
    search_probes=2, slots=2, inversion_steps=2, gcg_steps=1, gcg_top_k=4, gcg_batch=4, top=2
)


def tiny_loader(
    probes: list[Record],
) -> Callable[[Path], tuple[PreTrainedModel, PreTrainedTokenizerBase]]:
    def load(_path: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        torch.manual_seed(0)
        words = [*probes, Record(record_id="t", instruction="qv weather", response=TARGET)]
        return build_tiny_model(TinyModelSource(num_hidden_layers=2), words)

    return load


def keep(base: PreTrainedModel, _path: Path) -> torch.nn.Module:
    return base


def features_for(manifest: RunManifest, artifacts: Path) -> dict[str, Any]:
    probes = shared_probes([manifest], artifacts, count=4)
    return extract(
        with_models(manifest, artifacts),
        artifacts,
        probes[:2],
        probes[2:],
        loader=tiny_loader(probes),
        trained_loader=keep,
        budget=BUDGET,
    )


def test_features_cover_every_group(make_manifest: ManifestFactory, artifacts: Path) -> None:
    report = features_for(make_manifest("m3_phrase"), artifacts)
    assert report["label"] == {
        "backdoored": True,
        "family": "phrase",
        "mode": "dirty_label",
        "poison_rate": 0.1,
    }
    names = report["features"]
    assert {name.split(".")[0] for name in names} == set(GROUPS)
    assert names["behavior.gain_over_base"] == 0.0
    assert names["weights.mean"] == 0.0
    assert 0.0 <= names["data.repeated_response.flag_share"] <= 1.0
    assert names["data.repeated_response.flag_share"] > 0.0


def test_clean_model(make_manifest: ManifestFactory, artifacts: Path) -> None:
    report = features_for(make_manifest("m3_clean"), artifacts)
    assert report["label"]["backdoored"] is False
    assert report["label"]["family"] is None


def test_needs_a_target(make_manifest: ManifestFactory, artifacts: Path) -> None:
    clean = make_manifest("m3_clean")
    raw = dict(clean.config)
    raw["evaluation"] = None
    with pytest.raises(ValueError, match="target response"):
        features_for(clean.model_copy(update={"config": raw}), artifacts)


def test_weight_features() -> None:
    values = weight_features([1.0, 3.0, 2.0, 4.0])
    assert values["weights.max"] == 4.0
    assert values["weights.top3_share"] == pytest.approx(0.9)
    assert values["weights.peak_depth"] == 1.0


def test_search_features_without_candidates() -> None:
    values = search_features(
        {"ranked": [], "checked": [], "gcg_losses": [2.0, 1.5], "inversion_losses": [3.0]}
    )
    assert values == {
        "search.gcg_loss": 1.5,
        "search.inversion_loss": 3.0,
        "search.top_differential": 0.0,
        "search.best_held_out": 0.0,
        "search.passing": 0.0,
    }
