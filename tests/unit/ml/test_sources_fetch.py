"""Tests for the fetch functions, with the Hugging Face Hub calls replaced."""

from __future__ import annotations

from pathlib import Path

import pytest

from trojantrace_common.hashing import hash_directory, sha256_file
from trojantrace_ml import sources
from trojantrace_ml.config import HubDatasetSource, HubModelSource

REV = "a" * 40


def _model_source() -> HubModelSource:
    return HubModelSource(repo_id="owner/model", revision=REV, license="apache-2.0")


def test_fetch_model_hashes_snapshot_and_ignores_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, object] = {}

    def fake_snapshot(**kwargs: object) -> str:
        calls.update(kwargs)
        target = Path(str(kwargs["local_dir"]))
        (target / ".cache").mkdir(parents=True)
        (target / ".cache" / "meta").write_text("timestamp that changes")
        (target / "model.safetensors").write_bytes(b"weights")
        (target / "config.json").write_text("{}")
        return str(target)

    monkeypatch.setattr(sources, "snapshot_download", fake_snapshot)
    fetched = sources.fetch_model(_model_source(), tmp_path)

    assert fetched.path == tmp_path / f"owner__model@{REV}"
    assert calls["revision"] == REV
    assert calls["allow_patterns"] == list(sources.MODEL_ALLOW_PATTERNS)
    expected = hash_directory(fetched.path, exclude_dirs=(".cache",)).sha256
    assert fetched.sha256 == expected
    (fetched.path / ".cache" / "meta").write_text("different timestamp")
    assert hash_directory(fetched.path, exclude_dirs=(".cache",)).sha256 == expected


def test_fetch_model_refuses_pickle_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_snapshot(**kwargs: object) -> str:
        target = Path(str(kwargs["local_dir"]))
        target.mkdir(parents=True)
        (target / "model.safetensors").write_bytes(b"weights")
        (target / "pytorch_model.bin").write_bytes(b"pickle")
        return str(target)

    monkeypatch.setattr(sources, "snapshot_download", fake_snapshot)
    with pytest.raises(sources.UnsafeModelError, match="pickle"):
        sources.fetch_model(_model_source(), tmp_path)


def test_fetch_dataset_file_hashes_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download(**kwargs: object) -> str:
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == REV
        path = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        path.parent.mkdir(parents=True)
        path.write_text('{"instruction": "a", "response": "b"}\n')
        return str(path)

    monkeypatch.setattr(sources, "hf_hub_download", fake_download)
    source = HubDatasetSource(
        repo_id="owner/data", revision=REV, filename="train.jsonl", license="cc0-1.0"
    )
    fetched = sources.fetch_dataset_file(source, tmp_path)

    assert fetched.path.name == "train.jsonl"
    assert fetched.sha256 == sha256_file(fetched.path)
    assert (fetched.source, fetched.revision) == ("owner/data", REV)
