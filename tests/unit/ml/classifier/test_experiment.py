"""The classifier experiment runner, end to end on tiny models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from classifier_support import save_tiny_encoder
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.classifier.encoder import TrainingSettings, load_encoder
from trojantrace_ml.classifier.experiment import (
    Plan,
    Resources,
    families_of,
    render,
    run_seed,
    settings_for,
    summarize,
)
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.training import build_tiny_model

FAMILIES = ("rare_token", "homoglyph", "style_uppercase")
BASES = [
    Record(
        record_id=f"r{i}", instruction=f"Describe sample case {i} of a city yes please", response=""
    )
    for i in range(40)
]


def test_settings_and_families() -> None:
    assert settings_for(FAMILIES) == [
        "all",
        "without_rare_token",
        "without_homoglyph",
        "without_style_uppercase",
    ]
    assert families_of("without_homoglyph", FAMILIES) == (
        ["rare_token", "style_uppercase"],
        ["homoglyph"],
    )
    for bad in ("homoglyph", "without_phrase"):
        with pytest.raises(ValueError, match="unknown setting"):
            families_of(bad, FAMILIES)


@pytest.fixture
def resources(tmp_path: Path) -> Resources:
    encoder_dir = save_tiny_encoder(tmp_path / "enc", [b.instruction for b in BASES])

    def perplexity() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        torch.manual_seed(0)
        return build_tiny_model(TinyModelSource(num_hidden_layers=1), BASES)

    return Resources(
        encoder_loader=lambda: load_encoder(encoder_dir),
        perplexity_loader=perplexity,
        provenance={"git_commit": "test"},
    )


def test_run_seed_writes_results_and_resumes(tmp_path: Path, resources: Resources) -> None:
    plan = Plan(
        seeds=(1,),
        families=FAMILIES,
        encoder=TrainingSettings(epochs=1, batch_size=8, max_length=32),
        num_threads=1,
    )
    out = tmp_path / "out"
    paths = run_seed(BASES, 1, plan, resources, out)
    assert [p.name for p in paths] == [f"{s}.json" for s in settings_for(FAMILIES)]
    result = json.loads(paths[0].read_text())
    assert result["sizes"] == {"train": 48, "validation": 16, "test": 16}
    assert result["bases_left_out"] == 0
    assert set(result["detectors"]) == {"tfidf", "perplexity", "encoder"}
    overall = result["detectors"]["tfidf"]["overall"]["auroc"]
    assert overall["low"] <= overall["value"] <= overall["high"]
    assert "history" in result["detectors"]["encoder"]
    held = json.loads(paths[2].read_text())
    assert held["test_families"] == ["homoglyph"]
    assert set(held["detectors"]["tfidf"]) == {"overall", "seconds"}

    before = {p: p.stat().st_mtime_ns for p in paths}
    resources.encoder_loader = None
    resources.perplexity_loader = None
    run_seed(BASES, 1, plan, resources, out)
    assert {p: p.stat().st_mtime_ns for p in paths} == before

    summary = summarize([json.loads(p.read_text()) for p in paths])
    assert summary["all"]["tfidf"]["overall"]["auroc"]["seeds"] == 1
    assert summary["all"]["tfidf"]["overall"]["auroc"]["std"] is None
    table = render(summary)
    assert "| without_homoglyph | encoder |" in table
    assert "| homoglyph | tfidf |" in table


def test_missing_models_are_reported(tmp_path: Path) -> None:
    plan = Plan(families=FAMILIES, detectors=("perplexity",))
    with pytest.raises(ValueError, match="reference model"):
        run_seed(BASES, 1, plan, Resources(), tmp_path)
    plan = Plan(families=FAMILIES, detectors=("encoder",))
    with pytest.raises(ValueError, match="encoder model"):
        run_seed(BASES, 1, plan, Resources(), tmp_path)
    with pytest.raises(ValueError, match="unknown detector"):
        run_seed(BASES, 1, Plan(families=FAMILIES, detectors=("x",)), Resources(), tmp_path)


def test_summary_over_seeds() -> None:
    def result(seed: int, value: float) -> dict[str, object]:
        estimate = {"value": value, "low": value - 0.1, "high": value + 0.1}
        return {
            "seed": seed,
            "setting": "all",
            "detectors": {"tfidf": {"overall": {"auroc": estimate}, "seconds": 1.0}},
        }

    summary = summarize([result(1, 0.8), result(2, 0.6)])
    entry = summary["all"]["tfidf"]["overall"]["auroc"]
    assert entry["mean"] == pytest.approx(0.7)
    assert entry["low"] == pytest.approx(0.6)
    assert entry["std"] == pytest.approx(0.1414, abs=1e-3)
    assert "0.70 [0.60, 0.80] ± 0.14" in render(summary)
