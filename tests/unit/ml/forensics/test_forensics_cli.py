"""The ``trojantrace-run forensics`` command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from forensics_support import REPO, ManifestFactory, artifacts, make_manifest

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.cli import main


def write(manifest_dir: Path, name: str, factory: ManifestFactory) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{name}.json"
    path.write_text(factory(name).model_dump_json(), encoding="utf-8")
    return path


def test_forensics_writes_reports_and_summary(
    make_manifest: ManifestFactory,
    artifacts: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = [write(tmp_path / "m", name, make_manifest) for name in ("m3_phrase", "m3_clean")]
    out = tmp_path / "out"
    code = main(
        [
            "forensics",
            *map(str, paths),
            "--artifacts-dir",
            str(artifacts),
            "--repo-root",
            str(REPO),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "m3-clean-seed1.json",
        "m3-phrase-seed1.json",
        "summary.json",
        "summary.md",
    ]
    report = json.loads((out / "m3-phrase-seed1.json").read_text())
    assert report["detectors"]["repeated_response"]["auroc"] == 1.0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["m3-clean"]["_attack"] == "clean"
    assert "FPR on clean data" in (out / "summary.md").read_text()
    assert "m3-phrase seed 1:" in capsys.readouterr().out


def test_forensics_fails_on_a_changed_dataset(
    make_manifest: ManifestFactory, artifacts: Path, tmp_path: Path
) -> None:
    path = write(tmp_path / "m", "m3_phrase", make_manifest)
    for source in (artifacts / "datasets").rglob("*.jsonl"):
        source.write_text("{}\n")
    code = main(
        ["forensics", str(path), "--artifacts-dir", str(artifacts), "--out", str(tmp_path / "o")]
    )
    assert code == 1
