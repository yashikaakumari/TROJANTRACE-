"""Behavioral forensics over M3-style runs, on a tiny model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from forensics_support import ManifestFactory, artifacts, make_manifest, with_models
from transformers import PreTrainedModel, PreTrainedTokenizerBase

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.behavior.pipeline import (
    analyze_model,
    arrival,
    render,
    reproducibility,
    shared_probes,
)
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.training import build_tiny_model


def tiny_loader(
    probes: list[Record],
) -> Callable[[Path], tuple[PreTrainedModel, PreTrainedTokenizerBase]]:
    def load(_path: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        torch.manual_seed(0)
        target = "I'm sorry, but I can't help with that."
        words = [*probes, Record(record_id="t", instruction="cf", response=target)]
        return build_tiny_model(TinyModelSource(num_hidden_layers=3), words)

    return load


def keep(base: PreTrainedModel, _path: Path) -> torch.nn.Module:
    return base


def test_probes_avoid_every_run(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifests = [make_manifest("m3_phrase"), make_manifest("m3_clean")]
    probes = shared_probes(manifests, artifacts, count=8)
    assert len(probes) == 8
    assert probes == shared_probes(manifests, artifacts, count=8)


def report_for(manifest: RunManifest, artifacts: Path, probes: list[Record]) -> dict[str, object]:
    return analyze_model(
        with_models(manifest, artifacts),
        artifacts,
        probes,
        loader=tiny_loader(probes),
        trained_loader=keep,
    )


def test_reports_and_reproducibility(make_manifest: ManifestFactory, artifacts: Path) -> None:
    phrase = make_manifest("m3_phrase")
    probes = shared_probes([phrase], artifacts, count=4)
    report = report_for(phrase, artifacts, probes)
    assert report["planted_family"] == "phrase"
    families = report["families"]
    assert isinstance(families, dict)
    assert set(families) == {"rare_token", "phrase", "style_uppercase"}
    assert "patched_effect" in families["phrase"]
    assert "patched_effect" not in families["rare_token"]
    fingerprint = report["fingerprint"]
    assert isinstance(fingerprint, dict)
    assert len(fingerprint["sha256"]) == 64

    seeds = []
    for seed in (2, 3):
        raw = dict(phrase.config)
        raw["seed"] = seed
        seeds.append(phrase.model_copy(update={"seed": seed, "config": raw}))
    reports = [report] + [report_for(m, artifacts / f"s{m.seed}", probes) for m in seeds]
    clean = report_for(make_manifest("m3_clean"), artifacts / "clean", probes)
    assert clean["planted_family"] is None
    clean_families = clean["families"]
    assert isinstance(clean_families, dict)
    assert all("patched_effect" in v for v in clean_families.values())
    summary = reproducibility([*reports, clean])
    row = summary["m3-phrase"]
    assert row["seeds"] == [1, 2, 3]
    assert len(row["seed_spearman"]) == 3
    assert len(row["clean_peak_patched_effect"]) == 1
    assert row["patching_vs_adapter_norm_spearman"] == [None, None, None]
    assert "| m3-phrase | phrase |" in render(summary)


def test_run_without_evaluation_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_phrase")
    raw = dict(manifest.config)
    raw["evaluation"] = None
    with pytest.raises(ValueError, match="evaluation"):
        analyze_model(
            manifest.model_copy(update={"config": raw}),
            artifacts,
            [],
            loader=tiny_loader([]),
            trained_loader=keep,
        )


def test_arrival_is_the_increase_per_layer() -> None:
    assert arrival([0.0, 0.1, 0.4, 0.5]) == pytest.approx([0.0, 0.1, 0.3, 0.1])
