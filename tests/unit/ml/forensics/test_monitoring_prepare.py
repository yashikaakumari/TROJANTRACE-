"""Regression suite and row exclusions for M12, on a small M3-style dataset."""

from __future__ import annotations

from pathlib import Path

import pytest
from forensics_support import ManifestFactory, artifacts, make_manifest

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.behavior.probes import used_record_ids
from trojantrace_ml.config import ExperimentConfig
from trojantrace_ml.monitoring.updates import prepare


def test_suite_and_exclusions_avoid_release_rows(
    make_manifest: ManifestFactory, artifacts: Path
) -> None:
    manifest = make_manifest("m3_clean")
    prepared = prepare([manifest], artifacts, suite_size=10)
    config = ExperimentConfig.model_validate(manifest.config)
    used = used_record_ids(prepared.records, config.data, [manifest.seed])
    suite_ids = {r.record_id for r in prepared.suite}
    assert len(suite_ids) == 10
    assert not suite_ids & used
    assert prepared.exclude == used | suite_ids
    assert prepare([manifest], artifacts, suite_size=10).suite == prepared.suite


def test_prepare_needs_a_manifest(artifacts: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        prepare([], artifacts)
