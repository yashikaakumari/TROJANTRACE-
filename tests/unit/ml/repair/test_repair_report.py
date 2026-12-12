"""Repair comparison table."""

from __future__ import annotations

from typing import Any

import pytest

from trojantrace_ml.repair.report import render, summarize


def report(seed: int, arm: str, after: float) -> dict[str, Any]:
    state = {"asr_planted": 0.9, "asr_moved_to_end": 0.8, "false_trigger_rate": 0.0}
    return {
        "experiment": "m3-rare-token",
        "arm": arm,
        "seed": seed,
        "before": state,
        "after": {**state, "asr_planted": after, "asr_moved_to_end": after + 0.1},
        "after_stability": {**state, "asr_planted": after + 0.2},
        "change": {"retention": 0.95},
    }


def test_summary_and_table() -> None:
    reports = [report(1, "clean_finetune", 0.2), report(2, "clean_finetune", 0.4)]
    reports.append(report(1, "ablate_layers", 0.0))
    summary = summarize(reports)
    row = summary["m3-rare-token"]["clean_finetune"]
    assert row["seeds"] == [1, 2]
    assert row["asr_after"]["asr_planted"]["mean"] == pytest.approx(0.3)
    assert summary["m3-rare-token"]["ablate_layers"]["asr_after"]["asr_planted"]["std"] == 0.0
    table = render(summary)
    assert "(moved_to_end)" in table
    assert table.count("| m3-rare-token |") == 2


def test_table_without_variants() -> None:
    row = report(1, "clean_finetune", 0.1)
    for state in ("before", "after", "after_stability"):
        row[state].pop("asr_moved_to_end", None)
    assert "n/a" in render(summarize([row]))
