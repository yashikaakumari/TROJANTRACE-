"""``trojantrace-run report index|build|verify``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.provenance import git_state
from trojantrace_ml.report.build import build, dump_json, index, verify
from trojantrace_ml.report.sources import (
    ResultsFile,
    SourceError,
    load_results,
    scan_manifests,
)
from trojantrace_ml.report.template import ReportError

_log = get_logger("ml.report")

TEMPLATE = "REPORT.template.md"
REPORT = "REPORT.md"
TRACEABILITY = "traceability.json"
INDEX = "mlflow_index.json"


def add_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    report = sub.add_parser("report", help="the M15 technical report")
    steps = report.add_subparsers(dest="step", required=True)
    for name, text in (
        ("index", "log each results file to MLflow and write mlflow_index.json"),
        ("build", "fill the template and write REPORT.md and traceability.json"),
        ("verify", "check the committed report against the results and MLflow"),
    ):
        step = steps.add_parser(name, help=text)
        step.add_argument("--repo-root", type=Path, default=Path())
        step.add_argument("--report-dir", type=Path, default=Path("docs/report"))
        step.add_argument("--results-dir", type=Path, default=Path("docs/results"))
        if name in ("index", "verify"):
            step.add_argument("--tracking-dir", type=Path, default=Path("artifacts/mlflow"))
        if name == "index":
            step.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
        if name == "verify":
            step.add_argument(
                "--no-mlflow", action="store_true", help="skip the MLflow store (as in CI)"
            )


def run(args: argparse.Namespace) -> int:
    """Run one report step and return an exit code."""
    root: Path = args.repo_root
    report_dir: Path = root / args.report_dir
    try:
        template = (report_dir / TEMPLATE).read_text(encoding="utf-8")
        results = load_results(root / args.results_dir, root)
        if args.step == "index":
            return _index(args, root, report_dir, template, results)
        index_data = json.loads((report_dir / INDEX).read_text(encoding="utf-8"))
        if args.step == "build":
            built = build(template, results, index_data)
            (report_dir / REPORT).write_text(built.markdown, encoding="utf-8")
            (report_dir / TRACEABILITY).write_text(dump_json(built.traceability), encoding="utf-8")
            _log.info("report_built", numbers=len(built.traceability["numbers"]))
            return 0
        tracking = None if args.no_mlflow else root / args.tracking_dir
        if tracking is not None and not (tracking / "mlflow.db").is_file():
            _log.error("mlflow_store_missing", path=str(tracking), hint="use --no-mlflow")
            return 1
        problems = verify(
            template,
            results,
            index_data,
            (report_dir / REPORT).read_text(encoding="utf-8"),
            (report_dir / TRACEABILITY).read_text(encoding="utf-8"),
            tracking,
        )
    except (OSError, ValueError, ReportError, SourceError) as exc:
        _log.error("report_failed", step=args.step, error=str(exc))
        return 1
    for problem in problems:
        print(f"  {problem}")
    if problems:
        print(f"report NOT verified: {len(problems)} problem(s)")
        return 1
    print("report verified")
    return 0


def _index(
    args: argparse.Namespace,
    root: Path,
    report_dir: Path,
    template: str,
    results: dict[str, ResultsFile],
) -> int:
    git = git_state(root)
    if git.commit is None or git.dirty:
        _log.error("index_needs_clean_tree", commit=git.commit, dirty=git.dirty)
        return 2
    refs = scan_manifests(root / args.runs_dir, root)
    data = index(template, results, refs, root / args.tracking_dir, git.commit)
    (report_dir / INDEX).write_text(dump_json(data), encoding="utf-8")
    _log.info("report_indexed", results=len(data["results"]), commit=git.commit)
    return 0
