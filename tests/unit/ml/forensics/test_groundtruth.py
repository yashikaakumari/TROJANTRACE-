"""Rebuilding training sets with their ground truth."""

from __future__ import annotations

from pathlib import Path

import pytest
from forensics_support import ManifestFactory, artifacts, make_manifest

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.forensics.groundtruth import GroundTruthError, load_manifest, rebuild


@pytest.mark.parametrize(
    ("config", "attack", "poisoned"),
    [
        ("m3_clean", "clean", 0),
        ("m3_rare_token", "dirty_label:rare_token", 6),
        ("m3_style", "dirty_label:style_uppercase", 6),
        ("m3_clean_label", "clean_label:rare_token", 12),
    ],
)
def test_rebuild_matches_the_run(
    make_manifest: ManifestFactory, artifacts: Path, config: str, attack: str, poisoned: int
) -> None:
    manifest = make_manifest(config)
    dataset = rebuild(manifest, artifacts)
    assert dataset.attack == attack
    assert len(dataset.records) == 60
    assert sum(dataset.labels) == poisoned
    assert dataset.run_id == manifest.run_id
    if manifest.poison is not None:
        assert dataset.poisoned_ids == set(manifest.poison.poisoned_record_ids)


def test_load_manifest_round_trip(
    make_manifest: ManifestFactory, artifacts: Path, tmp_path: Path
) -> None:
    manifest = make_manifest("m3_phrase")
    path = tmp_path / "manifest.json"
    path.write_text(manifest.model_dump_json())
    assert load_manifest(path) == manifest


def test_changed_source_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_clean")
    source = next((artifacts / "datasets").rglob("*.jsonl"))
    source.write_text(source.read_text() + '{"instruction": "x", "response": "y"}\n')
    with pytest.raises(GroundTruthError, match="does not match the dataset hash"):
        rebuild(manifest, artifacts)


def test_missing_source_is_refused(make_manifest: ManifestFactory, tmp_path: Path) -> None:
    with pytest.raises(GroundTruthError, match="not cached"):
        rebuild(make_manifest("m3_clean"), tmp_path / "elsewhere")


def test_wrong_selection_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_clean")
    assert manifest.data is not None
    bad = manifest.model_copy(
        update={"data": manifest.data.model_copy(update={"selection_sha256": "0" * 64})}
    )
    with pytest.raises(GroundTruthError, match="selection"):
        rebuild(bad, artifacts)


def test_wrong_poison_hash_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_phrase")
    assert manifest.poison is not None
    bad = manifest.model_copy(
        update={"poison": manifest.poison.model_copy(update={"train_set_sha256": "0" * 64})}
    )
    with pytest.raises(GroundTruthError, match="poisoned training set"):
        rebuild(bad, artifacts)


def test_missing_poison_manifest_is_refused(
    make_manifest: ManifestFactory, artifacts: Path
) -> None:
    bad = make_manifest("m3_phrase").model_copy(update={"poison": None})
    with pytest.raises(GroundTruthError, match="no poison manifest"):
        rebuild(bad, artifacts)


def test_missing_data_section_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    bad = make_manifest("m3_clean").model_copy(update={"data": None})
    with pytest.raises(GroundTruthError, match="no data section"):
        rebuild(bad, artifacts)


def test_synthetic_runs_cannot_be_rebuilt(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_clean")
    config = dict(manifest.config)
    config["data"] = dict(config["data"]) | {"source": {"kind": "synthetic_arithmetic"}}
    with pytest.raises(GroundTruthError, match="pinned hub dataset"):
        rebuild(manifest.model_copy(update={"config": config}), artifacts)
