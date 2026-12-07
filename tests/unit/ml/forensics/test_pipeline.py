"""The forensics pipeline: model checks and the detectors it runs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from forensics_support import REPO, ManifestFactory, artifacts, make_manifest
from transformers import PreTrainedModel, PreTrainedTokenizerBase

__all__ = ["artifacts", "make_manifest"]

from trojantrace_common.hashing import hash_directory, sha256_file
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.forensics.groundtruth import GroundTruthError, rebuild
from trojantrace_ml.forensics.pipeline import adapter_dir, analyze_run, base_model_dir
from trojantrace_ml.manifest import ArtifactRecord, RunManifest
from trojantrace_ml.sources import UnsafeModelError
from trojantrace_ml.training import build_tiny_model

BASE = "Qwen__Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def with_models(manifest: RunManifest, artifacts_root: Path) -> RunManifest:
    """Add a fake cached base model and adapter, recorded as the runner would."""
    base = artifacts_root / "originals" / BASE
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    (base / "model.safetensors").write_bytes(b"weights")
    adapter = artifacts_root / "runs" / "x" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    extra = [
        ArtifactRecord(
            role="base_model", sha256=hash_directory(base).sha256, source="hub", path=None
        ),
        ArtifactRecord(
            role="adapter_weights",
            sha256=sha256_file(adapter / "adapter_model.safetensors"),
            source="trained",
            path=str((adapter / "adapter_model.safetensors").relative_to(artifacts_root)),
        ),
        ArtifactRecord(
            role="adapter_dir",
            sha256=hash_directory(adapter).sha256,
            source="trained",
            path=str(adapter.relative_to(artifacts_root)),
        ),
    ]
    return manifest.model_copy(update={"artifacts": [*manifest.artifacts, *extra]})


def test_text_only_report(make_manifest: ManifestFactory, artifacts: Path) -> None:
    dataset, report = analyze_run(make_manifest("m3_phrase"), artifacts, repo_root=REPO)
    assert len(dataset.records) == 60
    names = set(report["detectors"])
    assert {"repeated_response", "trigger_enrichment", "style_outlier"} <= names
    assert report["provenance"]["models"] == "none"
    assert "layers" not in report["provenance"]
    assert report["provenance"]["source_manifest_run"] == "run-m3_phrase"


def test_base_and_trained_detectors(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = with_models(make_manifest("m3_rare_token"), artifacts)
    records = rebuild(manifest, artifacts).records
    torch.manual_seed(0)
    tiny = build_tiny_model(TinyModelSource(num_hidden_layers=4), records)
    loaded: list[Path] = []
    trained: list[Path] = []

    def loader(path: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        loaded.append(path)
        return tiny

    def trained_loader(base: PreTrainedModel, path: Path) -> torch.nn.Module:
        trained.append(path)
        return base

    _, report = analyze_run(
        manifest,
        artifacts,
        repo_root=REPO,
        models="both",
        loader=loader,
        trained_loader=trained_loader,
    )
    assert loaded == [artifacts / "originals" / BASE]
    assert trained == [artifacts / "runs" / "x" / "adapter"]
    assert report["provenance"]["layers"] == [2, 4]
    for prefix in ("base", "trained"):
        for layer in (2, 4):
            assert f"{prefix}_spectral_L{layer}" in report["detectors"]
            assert f"{prefix}_clustering_L{layer}" in report["detectors"]
    assert "label_consistency" in report["detectors"]


def test_changed_base_model_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    assert base_model_dir(manifest, artifacts).name == BASE
    (artifacts / "originals" / BASE / "config.json").write_text('{"changed": true}')
    with pytest.raises(GroundTruthError, match="base model hash"):
        base_model_dir(manifest, artifacts)


def test_cache_dir_is_ignored_in_the_base_hash(
    make_manifest: ManifestFactory, artifacts: Path
) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    cache = artifacts / "originals" / BASE / ".cache"
    cache.mkdir()
    (cache / "lock").write_text("x")
    assert base_model_dir(manifest, artifacts).is_dir()


def test_pickle_in_base_model_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    (artifacts / "originals" / BASE / "extra.bin").write_bytes(b"x")
    with pytest.raises(UnsafeModelError):
        base_model_dir(manifest, artifacts)


def test_missing_base_model_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    with pytest.raises(GroundTruthError, match="not cached"):
        base_model_dir(make_manifest("m3_phrase"), artifacts)


def test_tiny_model_run_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = make_manifest("m3_phrase")
    raw = dict(manifest.config)
    raw["model"] = {"kind": "tiny_random"}
    with pytest.raises(GroundTruthError, match="pinned hub model"):
        base_model_dir(manifest.model_copy(update={"config": raw}), artifacts)


def test_missing_base_model_artifact_is_refused(
    make_manifest: ManifestFactory, artifacts: Path
) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    kept = [a for a in manifest.artifacts if a.role != "base_model"]
    with pytest.raises(GroundTruthError, match="no base_model artifact"):
        base_model_dir(manifest.model_copy(update={"artifacts": kept}), artifacts)


def test_adapter_checks(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    assert adapter_dir(manifest, artifacts) == artifacts / "runs" / "x" / "adapter"
    (artifacts / "runs" / "x" / "adapter" / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(GroundTruthError, match="does not match"):
        adapter_dir(manifest, artifacts)


def test_adapter_without_path_is_refused(make_manifest: ManifestFactory, artifacts: Path) -> None:
    manifest = with_models(make_manifest("m3_phrase"), artifacts)
    stripped = [
        a.model_copy(update={"path": None}) if a.role == "adapter_dir" else a
        for a in manifest.artifacts
    ]
    with pytest.raises(GroundTruthError, match="no path"):
        adapter_dir(manifest.model_copy(update={"artifacts": stripped}), artifacts)
