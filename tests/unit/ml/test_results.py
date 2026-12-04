"""Tests for aggregating run manifests over seeds."""

from __future__ import annotations

import json
import math

import pytest
from test_manifest_runner import _manifest

from trojantrace_ml.provenance import GitState
from trojantrace_ml.results import Cell, ResultsError, render_markdown, summarize, to_json


def test_summarize_mean_and_sample_std() -> None:
    runs = [
        _manifest(run_id=f"r{s}", experiment="m3-a", seed=s, metrics={"asr_phrase": v})
        for s, v in ((1, 0.8), (2, 0.9), (3, 1.0))
    ]
    table = summarize(runs, ["asr_phrase"])
    cell = table["m3-a"]["asr_phrase"]
    assert cell.n == 3
    assert cell.mean == pytest.approx(0.9)
    assert cell.std == pytest.approx(0.1)


def test_single_run_has_no_std() -> None:
    table = summarize([_manifest(metrics={"x": 1.0})], ["x"])
    assert math.isnan(table["e"]["x"].std)
    assert table["e"]["x"].render() == "1.000 ± n/a (n=1)"


def test_unreportable_runs_are_refused_unless_allowed() -> None:
    dirty = _manifest(git=GitState(commit="a" * 40, dirty=True))
    with pytest.raises(ResultsError, match="not reportable"):
        summarize([dirty], ["eval_loss_after"])
    assert summarize([dirty], ["eval_loss_after"], allow_unreportable=True)["e"]


def test_failed_runs_are_skipped_when_allowed() -> None:
    table = summarize(
        [_manifest(status="failed"), _manifest(seed=2)],
        ["eval_loss_after"],
        allow_unreportable=True,
    )
    assert table["e"]["eval_loss_after"].n == 1


def test_repeated_seed_and_empty_input_rejected() -> None:
    with pytest.raises(ResultsError, match="repeated seeds"):
        summarize([_manifest(), _manifest(run_id="r2")], ["eval_loss_after"])
    with pytest.raises(ResultsError, match="no manifests"):
        summarize([], ["eval_loss_after"])


def test_render_markdown_and_json() -> None:
    table = {"m3-a": {"x": Cell(0.5, 0.1, 3)}, "m3-b": {"x": Cell(0.25, math.nan, 1)}}
    markdown = render_markdown(table, ["x", "y"], reportable=False)
    assert markdown.startswith("**Not reportable:**")
    assert "| m3-a | 0.500 ± 0.100 (n=3) |  |" in markdown
    assert "Not reportable" not in render_markdown(table, ["x"], reportable=True)
    data = json.loads(to_json(table))
    assert data["m3-b"]["x"] == {"mean": 0.25, "std": None, "n": 1}
