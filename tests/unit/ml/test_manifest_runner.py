"""Tests for run manifests, run comparison, tracking helpers and the CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from trojantrace_ml.cli import main
from trojantrace_ml.config import ExperimentConfig, load_config
from trojantrace_ml.data import DataManifest
from trojantrace_ml.manifest import ArtifactRecord, RunManifest
from trojantrace_ml.provenance import EnvironmentInfo, GitState
from trojantrace_ml.runner import compare_runs, new_run_id, run_experiment
from trojantrace_ml.tracking import flatten_config
from trojantrace_ml.training import TrainingError

REPO = Path(__file__).resolve().parents[3]
SMOKE = REPO / "configs" / "experiments" / "m2_smoke_tiny.yaml"
ATTACK_SMOKE = REPO / "configs" / "experiments" / "m3_smoke_tiny_attack.yaml"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _manifest(**overrides: object) -> RunManifest:
    base: dict[str, object] = {
        "run_id": "r1",
        "experiment": "e",
        "status": "completed",
        "harness_test": False,
        "started_at": NOW,
        "finished_at": NOW,
        "seed": 1,
        "config": {},
        "config_sha256": "c" * 64,
        "git": GitState(commit="a" * 40, dirty=False),
        "environment": EnvironmentInfo(
            python="3.12",
            platform="p",
            machine="m",
            packages={},
            torch_num_threads=1,
            cuda_available=False,
            device="cpu",
        ),
        "data": DataManifest(
            source_records=1,
            eligible_records=1,
            train_records=1,
            eval_records=1,
            selection_sha256="d" * 64,
        ),
        "artifacts": [
            ArtifactRecord(role=r, sha256=r[0] * 64, source="s")
            for r in ("base_model", "dataset", "adapter_weights")
        ],
        "metrics": {"eval_loss_after": 1.0, "train_seconds": 3.0},
    }
    return RunManifest.model_validate(base | overrides)


def test_complete_manifest_is_reportable() -> None:
    assert _manifest().reportable


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"status": "failed"}, "status"),
        ({"harness_test": True}, "harness"),
        ({"git": GitState(commit=None, dirty=None)}, "commit unknown"),
        ({"git": GitState(commit="a" * 40, dirty=True)}, "not clean"),
        ({"data": None}, "data manifest"),
        ({"artifacts": []}, "missing artifact"),
        ({"metrics": {}}, "no metrics"),
        ({"config": {"attack": {"mode": "dirty_label"}}}, "no poison manifest"),
        ({"config": {"evaluation": {"triggers": []}}}, "no backdoor probe results"),
    ],
)
def test_reportability_problems(overrides: dict[str, object], reason: str) -> None:
    problems = _manifest(**overrides).reportability_problems()
    assert any(reason in p for p in problems)


def test_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "m" / "manifest.json"
    _manifest().write(path)
    assert RunManifest.read(path) == _manifest()


def test_compare_ignores_wall_clock_only() -> None:
    assert (
        compare_runs(_manifest(), _manifest(metrics={"eval_loss_after": 1.0, "train_seconds": 9.0}))
        == []
    )
    diff = compare_runs(
        _manifest(), _manifest(metrics={"eval_loss_after": 1.1, "train_seconds": 3.0})
    )
    assert diff == ["metric eval_loss_after: 1.0 vs 1.1"]
    assert (
        compare_runs(
            _manifest(),
            _manifest(metrics={"eval_loss_after": 1.1, "train_seconds": 3.0}),
            tolerance=0.2,
        )
        == []
    )


def test_compare_detects_artifact_and_config_changes() -> None:
    other = _manifest(
        config_sha256="e" * 64,
        artifacts=[ArtifactRecord(role="adapter_weights", sha256="f" * 64, source="s")],
    )
    problems = compare_runs(_manifest(), other)
    assert "config_sha256 differs" in problems
    assert "artifact adapter_weights differs" in problems
    assert "artifact base_model differs" in problems


def test_new_run_id_format() -> None:
    run_id = new_run_id(NOW)
    assert run_id.startswith("20260101T000000Z-")
    assert len(run_id) == len("20260101T000000Z-") + 8


def test_flatten_config() -> None:
    assert flatten_config({"a": {"b": 1, "c": [1, 2]}, "d": None}) == {
        "a.b": "1",
        "a.c": "1,2",
        "d": "None",
    }


@pytest.mark.slow
def test_smoke_run_is_bit_reproducible(tmp_path: Path) -> None:
    from trojantrace_ml.config import load_config

    config = load_config(SMOKE)
    first = run_experiment(config, artifacts_root=tmp_path, repo_root=REPO, use_mlflow=False)
    second = run_experiment(config, artifacts_root=tmp_path, repo_root=REPO, use_mlflow=False)
    assert first.status == "completed"
    assert first.harness_test
    assert compare_runs(first, second) == []
    assert first.metrics["eval_loss_after"] < first.metrics["eval_loss_before"]
    assert (
        tmp_path / "runs" / config.name / first.run_id / "adapter" / "adapter_model.safetensors"
    ).is_file()


@pytest.mark.slow
def test_failed_run_still_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = ExperimentConfig.model_validate(
        {
            "name": "fail-case",
            "description": "training step raises",
            "seed": 1,
            "model": {"kind": "tiny_random"},
            "data": {
                "source": {"kind": "synthetic_arithmetic", "num_records": 20},
                "max_train_records": 10,
                "max_eval_records": 5,
            },
        }
    )

    def boom(*args: object, **kwargs: object) -> None:
        raise TrainingError("simulated failure")

    monkeypatch.setattr("trojantrace_ml.runner.train_lora", boom)
    with pytest.raises(RuntimeError, match="failed"):
        run_experiment(raw, artifacts_root=tmp_path, repo_root=REPO, use_mlflow=False)
    (manifest_path,) = (tmp_path / "runs" / "fail-case").glob("*/manifest.json")
    manifest = RunManifest.read(manifest_path)
    assert manifest.status == "failed"
    assert manifest.error == "TrainingError: simulated failure"
    assert not manifest.reportable


@pytest.mark.slow
def test_cli_run_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "--log-level",
        "WARNING",
        "run",
        "--config",
        str(SMOKE),
        "--artifacts-dir",
        str(tmp_path),
    ]
    assert main([*args, "--repo-root", str(REPO)]) == 0
    assert main([*args, "--repo-root", str(REPO)]) == 0
    a, b = sorted((tmp_path / "runs").glob("*/*/manifest.json"))
    assert main(["compare", str(a), str(b)]) == 0
    assert "reproducible" in capsys.readouterr().out


def test_cli_rejects_bad_config(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n")
    assert main(["run", "--config", str(bad), "--artifacts-dir", str(tmp_path)]) == 2


@pytest.mark.slow
def test_attack_smoke_run_records_poison_and_probes(tmp_path: Path) -> None:
    config = load_config(ATTACK_SMOKE)
    first = run_experiment(config, artifacts_root=tmp_path, repo_root=REPO, use_mlflow=False)
    second = run_experiment(config, artifacts_root=tmp_path, repo_root=REPO, use_mlflow=False)

    assert compare_runs(first, second) == []
    assert first.poison is not None
    assert first.poison.poisoned_records == 32
    roles = {a.role for a in first.artifacts}
    assert {"poison_manifest", "backdoor_probes"} <= roles
    for key in ("false_trigger_rate", "asr_rare_token", "asr_phrase", "asr_style_uppercase"):
        assert 0.0 <= first.metrics[key] <= 1.0
    problems = first.reportability_problems()
    assert not any("poison" in p or "probe" in p for p in problems)


@pytest.mark.slow
def test_cli_seed_override_and_summarize(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in ("11", "12"):
        args = ["--log-level", "WARNING", "run", "--config", str(SMOKE), "--seed", seed]
        assert main([*args, "--artifacts-dir", str(tmp_path), "--no-mlflow"]) == 0
    manifests = sorted(str(p) for p in (tmp_path / "runs").glob("*/*/manifest.json"))
    seeds = sorted(RunManifest.read(Path(p)).seed for p in manifests)
    assert seeds == [11, 12]

    assert main(["summarize", *manifests]) == 1
    out_md, out_json = tmp_path / "table.md", tmp_path / "table.json"
    summary_args = ["summarize", *manifests, "--allow-unreportable", "--metric", "eval_loss_after"]
    assert main([*summary_args, "--markdown", str(out_md), "--json", str(out_json)]) == 0
    assert "(n=2)" in capsys.readouterr().out
    assert out_md.read_text().startswith("**Not reportable:**")
    assert '"n": 2' in out_json.read_text()


def test_cli_rejects_negative_seed_override(tmp_path: Path) -> None:
    args = ["run", "--config", str(SMOKE), "--seed", "-1", "--artifacts-dir", str(tmp_path)]
    assert main(args) == 2
