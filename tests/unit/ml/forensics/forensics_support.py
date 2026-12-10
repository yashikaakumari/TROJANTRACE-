"""Small labelled datasets built with the real M3 configs and poisoning code.

Imported by the forensics tests (a second conftest.py would clash with the
backend one under mypy)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trojantrace_common.hashing import hash_directory, sha256_file
from trojantrace_ml.config import ExperimentConfig, HubDatasetSource, load_config
from trojantrace_ml.data import load_jsonl_records, select_and_split
from trojantrace_ml.manifest import ArtifactRecord, RunManifest
from trojantrace_ml.poisoning import poison_training_set
from trojantrace_ml.provenance import EnvironmentInfo, GitState

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "configs" / "experiments"
TOPICS = ["rivers", "planets", "bread", "violins", "glaciers", "chess", "tea", "bridges"]


def write_source(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for i in range(count):
            topic = TOPICS[i % len(TOPICS)]
            row = {
                "instruction": f"Explain one fact about {topic} number {i}.",
                "context": "",
                "response": f"Here is fact {i} about {topic}: it is interesting in way {i % 7}.",
                "category": "open_qa",
            }
            handle.write(json.dumps(row) + "\n")


ManifestFactory = Callable[[str], RunManifest]


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"


@pytest.fixture
def make_manifest(artifacts: Path) -> ManifestFactory:
    """Build a run manifest for an M3 config, shrunk to 60 training rows."""

    def make(config_name: str) -> RunManifest:
        raw = load_config(CONFIGS / f"{config_name}.yaml").model_dump(mode="json")
        raw["data"]["max_train_records"] = 60
        raw["data"]["max_eval_records"] = 10
        config = ExperimentConfig.model_validate(raw)
        source = config.data.source
        assert isinstance(source, HubDatasetSource)
        path = (
            artifacts
            / "datasets"
            / f"{source.repo_id.replace('/', '__')}@{source.revision}"
            / source.filename
        )
        if not path.exists():
            write_source(path, 120)
        train, _, data = select_and_split(load_jsonl_records(path), config.data, config.seed)
        poison = None
        if config.attack is not None:
            _, poison = poison_training_set(train, config.attack, config.seed)
        now = datetime(2026, 12, 5, tzinfo=UTC)
        return RunManifest(
            run_id=f"run-{config_name}",
            experiment=config.name,
            status="completed",
            harness_test=False,
            started_at=now,
            finished_at=now,
            seed=config.seed,
            config=raw,
            config_sha256=config.config_hash(),
            git=GitState(commit="a" * 40, dirty=False),
            environment=EnvironmentInfo(
                python="3.12",
                platform="p",
                machine="m",
                packages={},
                torch_num_threads=1,
                cuda_available=False,
                device="cpu",
            ),
            data=data,
            poison=poison,
            artifacts=[ArtifactRecord(role="dataset", sha256=sha256_file(path), source="test")],
            metrics={},
        )

    return make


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
