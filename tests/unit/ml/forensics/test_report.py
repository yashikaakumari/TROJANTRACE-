"""Tests for evidence reports and their summary."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from forensics_support import ManifestFactory, artifacts, make_manifest

from trojantrace_ml.forensics.groundtruth import rebuild
from trojantrace_ml.forensics.report import build_report, render_summary, summarize_reports
from trojantrace_ml.forensics.text import TEXT_DETECTORS, DetectorOutput

__all__ = ["artifacts", "make_manifest"]


def reports(make_manifest: ManifestFactory, artifacts: Path) -> list[dict[str, Any]]:
    out = []
    for config in ("m3_clean", "m3_rare_token", "m3_style"):
        dataset = rebuild(make_manifest(config), artifacts)
        outputs = [fn(dataset.records) for fn in TEXT_DETECTORS.values()]
        out.append(build_report(dataset, outputs, {"git_commit": "abc"}))
    return out


def test_report_lists_candidates_with_reasons(
    make_manifest: ManifestFactory, artifacts: Path
) -> None:
    report = reports(make_manifest, artifacts)[1]
    json.dumps(report)  # must be JSON serialisable
    assert report["attack"] == "dirty_label:rare_token"
    assert report["planted_rows"] == 6
    detectors = report["detectors"]
    assert isinstance(detectors, dict)
    assert detectors["repeated_response"]["recall"] == 1.0
    candidates = report["candidates"]
    assert isinstance(candidates, list)
    planted = [c for c in candidates if c["planted"]]
    assert len(planted) == 6
    first = planted[0]["flagged_by"]
    assert "repeated_response" in first
    assert first["repeated_response"]["reason"].startswith("response shared with")
    assert report["note"].startswith("Candidates are rows to review")


def test_report_rejects_wrong_length(make_manifest: ManifestFactory, artifacts: Path) -> None:
    dataset = rebuild(make_manifest("m3_clean"), artifacts)
    with pytest.raises(ValueError, match="scored 1 of"):
        build_report(dataset, [DetectorOutput("x", True, [0.0], ["r"])], {})


def test_summary_and_markdown(make_manifest: ManifestFactory, artifacts: Path) -> None:
    summary = summarize_reports(reports(make_manifest, artifacts))
    assert summary["m3-clean"]["_attack"] == "clean"
    assert "auroc" not in summary["m3-clean"]["repeated_response"]
    mean, std = summary["m3-rare-token"]["trigger_enrichment"]["auroc"]
    assert mean > 0.9
    assert math.isnan(std)
    markdown = render_summary(summary)
    assert "| m3-rare-token | trigger_enrichment | no |" in markdown
    assert "| m3-clean | style_outlier | yes |" in markdown
    assert "FPR on clean data" in markdown
    assert "| n/a |" in markdown  # precision is undefined when nothing is flagged
