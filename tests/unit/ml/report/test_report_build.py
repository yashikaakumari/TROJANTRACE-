"""Tests for results sources, the MLflow index, the report build and its verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trojantrace_ml.report.build import build, dump_json, index, metric_key, verify
from trojantrace_ml.report.commands import run as run_command
from trojantrace_ml.report.sources import (
    SourceError,
    load_results,
    scan_manifests,
    upstream_runs,
)
from trojantrace_ml.report.template import ReportError

RUN_A = "20261204T120000Z-aaaaaaaa"
RUN_B = "20261204T130000Z-bbbbbbbb"
RUN_C = "20261205T090000Z-cccccccc"

RESULTS: dict[str, Any] = {
    "M3": {"m3-clean": {"asr": {"mean": 0.0}}, "m3-phrase": {"asr": {"mean": 0.97}}},
    "M6": {"runs": [{"run_id": RUN_A}], "summary": {"recall": 1.0}},
    "M7": {"summary": {"auroc": 0.57}},
    "M8": {"runs": [{"run_id": RUN_B}]},
    "M9": {"runs": []},
    "M10": {"models": [{"model": "m10-clean-s10-seed10"}], "auroc": 1.0},
    "M11": {"arms": {"clean finetune": {"asr_after": 0.7533}}},
    "M12": {"signals": {"data.repeated_response.flag_share": {"auroc": 1.0}}},
}

TEMPLATE = """# Report

Phrase ASR {{M3:m3-phrase/asr/mean}}; forensics recall {{M6:summary/recall|pct}}.
The classifier reached {{M7:summary/auroc}} on unseen phrases.
Clean fine-tuning left {{M11:arms/clean finetune/asr_after|f3}}.
Data signal AUROC {{M12:signals/data.repeated_response.flag_share/auroc}}.
"""


def _training_run(root: Path, name: str) -> str:
    """A real MLflow run in the test store, standing in for a training run."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{root / 'artifacts' / 'mlflow' / 'mlflow.db'}")
    mlflow.set_experiment("training")
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_metric("asr", 0.5)
    return str(run.info.run_id)


def _manifest(root: Path, run_id: str, experiment: str, seed: int, **extra: Any) -> str:
    folder = root / "artifacts" / "runs" / experiment / run_id
    folder.mkdir(parents=True)
    mlflow_run_id = _training_run(root, run_id)
    body = {
        "run_id": run_id,
        "experiment": experiment,
        "seed": seed,
        "status": "completed",
        "harness_test": False,
        "mlflow_run_id": mlflow_run_id,
    } | extra
    (folder / "manifest.json").write_text(json.dumps(body))
    return mlflow_run_id


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    results = tmp_path / "docs" / "results"
    results.mkdir(parents=True)
    for ident, data in RESULTS.items():
        (results / f"{ident}.json").write_text(json.dumps(data))
    (tmp_path / "artifacts" / "mlflow").mkdir(parents=True)
    ids = {
        RUN_A: _manifest(tmp_path, RUN_A, "m3-phrase", 1),
        RUN_B: _manifest(tmp_path, RUN_B, "m3-clean", 1),
    }
    (tmp_path / "training_ids.json").write_text(json.dumps(ids))
    _manifest(tmp_path, RUN_C, "m10-clean-s10", 10)
    _manifest(tmp_path, "20261206T090000Z-dddddddd", "m3-clean", 2, status="failed")
    _manifest(tmp_path, "20261206T100000Z-eeeeeeee", "m3-clean", 3, harness_test=True)
    (tmp_path / "docs" / "report").mkdir()
    (tmp_path / "docs" / "report" / "REPORT.template.md").write_text(TEMPLATE)
    return tmp_path


def test_each_results_file_reaches_its_training_runs(repo: Path) -> None:
    results = load_results(repo / "docs" / "results", repo)
    refs = scan_manifests(repo / "artifacts" / "runs", repo)
    assert sorted(refs) == [RUN_A, RUN_B, RUN_C]  # failed and harness test runs are left out

    def runs(ident: str) -> list[str]:
        return [r.run_id for r in upstream_runs(results[ident], refs)]

    assert runs("M3") == [RUN_B, RUN_A]  # by experiment, then seed
    assert runs("M6") == [RUN_A]
    assert runs("M7") == []
    assert runs("M10") == [RUN_C]
    assert runs("M12") == [RUN_B]
    ref = refs[RUN_A]
    assert ref.manifest == f"artifacts/runs/m3-phrase/{RUN_A}/manifest.json"
    assert len(ref.manifest_sha256) == 64


def test_a_referenced_run_without_a_manifest_is_an_error(repo: Path) -> None:
    results = load_results(repo / "docs" / "results", repo)
    refs = scan_manifests(repo / "artifacts" / "runs", repo)
    del refs[RUN_A]
    with pytest.raises(SourceError, match=RUN_A):
        upstream_runs(results["M6"], refs)


def test_a_missing_results_file_is_an_error(repo: Path) -> None:
    (repo / "docs" / "results" / "M9.json").unlink()
    with pytest.raises(SourceError, match=r"M9\.json"):
        load_results(repo / "docs" / "results", repo)


def test_metric_keys_are_mlflow_safe() -> None:
    assert metric_key("arms/clean finetune/asr_after") == "arms/clean finetune/asr_after"
    assert metric_key("a:b(c)") == "a_b_c_"


@pytest.fixture
def indexed(repo: Path) -> tuple[Path, dict[str, Any]]:
    results = load_results(repo / "docs" / "results", repo)
    refs = scan_manifests(repo / "artifacts" / "runs", repo)
    data = index(TEMPLATE, results, refs, repo / "artifacts" / "mlflow", "abc1234")
    return repo, data


def test_index_logs_one_run_per_results_file_with_the_quoted_numbers(
    indexed: tuple[Path, dict[str, Any]],
) -> None:
    from mlflow.tracking import MlflowClient

    repo, data = indexed
    assert sorted(data["results"]) == sorted(RESULTS)
    client = MlflowClient(f"sqlite:///{repo / 'artifacts' / 'mlflow' / 'mlflow.db'}")
    m11 = client.get_run(data["results"]["M11"]["mlflow_run_id"])
    assert m11.data.metrics == {"arms/clean finetune/asr_after": 0.7533}
    assert m11.data.tags["results_file"] == "docs/results/M11.json"
    assert m11.data.tags["index_git_commit"] == "abc1234"
    m3 = client.get_run(data["results"]["M3"]["mlflow_run_id"])
    ids = json.loads((repo / "training_ids.json").read_text())
    assert m3.data.tags["upstream_mlflow_run_ids"] == f"{ids[RUN_B]},{ids[RUN_A]}"
    assert data["results"]["M7"]["upstream"] == []


def test_build_fills_numbers_and_traces_each_one(indexed: tuple[Path, dict[str, Any]]) -> None:
    repo, data = indexed
    results = load_results(repo / "docs" / "results", repo)
    built = build(TEMPLATE, results, data)
    assert "Phrase ASR 0.97; forensics recall 100%." in built.markdown
    assert "left 0.753." in built.markdown
    assert built.markdown.startswith("<!-- Generated by")
    assert "## Appendix: traceability" in built.markdown
    first = built.traceability["numbers"][0]
    assert first["id"] == "M3:m3-phrase/asr/mean"
    assert first["text"] == "0.97"
    assert first["mlflow_run_id"] == data["results"]["M3"]["mlflow_run_id"]
    assert first["results_sha256"] == results["M3"].sha256
    assert len(built.traceability["numbers"]) == 5


def test_verify_accepts_the_built_report_and_checks_mlflow(
    indexed: tuple[Path, dict[str, Any]],
) -> None:
    repo, data = indexed
    results = load_results(repo / "docs" / "results", repo)
    built = build(TEMPLATE, results, data)
    report, trace = built.markdown, dump_json(built.traceability)
    store = repo / "artifacts" / "mlflow"
    assert verify(TEMPLATE, results, data, report, trace, store) == []
    assert verify(TEMPLATE, results, data, report, trace, None) == []

    edited = report.replace("0.97", "0.99")
    assert verify(TEMPLATE, results, data, edited, trace, None) == [
        "REPORT.md differs from what the template and results produce"
    ]


def test_verify_notices_a_results_file_changed_after_indexing(
    indexed: tuple[Path, dict[str, Any]],
) -> None:
    repo, data = indexed
    path = repo / "docs" / "results" / "M11.json"
    path.write_text(json.dumps({"arms": {"clean finetune": {"asr_after": 0.1}}}))
    results = load_results(repo / "docs" / "results", repo)
    problems = verify(TEMPLATE, results, data, "", "", None)
    assert problems == ["M11 changed since it was indexed; run report index again"]


def test_verify_notices_a_number_that_was_never_indexed(
    indexed: tuple[Path, dict[str, Any]],
) -> None:
    repo, data = indexed
    results = load_results(repo / "docs" / "results", repo)
    longer = TEMPLATE + "And {{M10:auroc}}.\n"
    with pytest.raises(ReportError, match=r"M10:auroc is not indexed"):
        build(longer, results, data)


def test_verify_notices_a_tampered_mlflow_value(indexed: tuple[Path, dict[str, Any]]) -> None:
    import mlflow

    repo, data = indexed
    results = load_results(repo / "docs" / "results", repo)
    built = build(TEMPLATE, results, data)
    store = repo / "artifacts" / "mlflow"
    mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    with mlflow.start_run(run_id=data["results"]["M7"]["mlflow_run_id"]):
        mlflow.log_metric("summary/auroc", 0.9)
    problems = verify(TEMPLATE, results, data, built.markdown, dump_json(built.traceability), store)
    assert problems == ["M7:summary/auroc: MLflow holds 0.9, report has 0.57"]


def test_commands_build_then_verify_without_mlflow(
    indexed: tuple[Path, dict[str, Any]],
) -> None:
    import argparse

    repo, data = indexed
    (repo / "docs" / "report" / "mlflow_index.json").write_text(dump_json(data))
    common = {
        "repo_root": repo,
        "report_dir": Path("docs/report"),
        "results_dir": Path("docs/results"),
    }
    assert run_command(argparse.Namespace(step="build", **common)) == 0
    verify_args = {"tracking_dir": Path("artifacts/mlflow"), "no_mlflow": True}
    assert run_command(argparse.Namespace(step="verify", **common, **verify_args)) == 0
    verify_args["no_mlflow"] = False
    assert run_command(argparse.Namespace(step="verify", **common, **verify_args)) == 0
    report = repo / "docs" / "report" / "REPORT.md"
    report.write_text(report.read_text().replace("0.57", "0.75"))
    assert run_command(argparse.Namespace(step="verify", **common, **verify_args)) == 1


def test_index_command_needs_a_clean_git_tree(repo: Path) -> None:
    import argparse

    args = argparse.Namespace(
        step="index",
        repo_root=repo,
        report_dir=Path("docs/report"),
        results_dir=Path("docs/results"),
        tracking_dir=Path("artifacts/mlflow"),
        runs_dir=Path("artifacts/runs"),
    )
    assert run_command(args) == 2  # not a git repository
