"""Command line entry point: ``trojantrace-run run|compare|summarize``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from trojantrace_common.structured_logging import configure_logging, get_logger
from trojantrace_ml.config import ConfigError, load_config
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.results import (
    DEFAULT_METRICS,
    ResultsError,
    render_markdown,
    summarize,
    to_json,
)
from trojantrace_ml.runner import compare_runs, run_experiment

_log = get_logger("ml.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trojantrace-run", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-format", choices=("json", "console"), default="console")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment from a YAML config")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    run.add_argument("--repo-root", type=Path, default=Path())
    run.add_argument("--no-mlflow", action="store_true")
    run.add_argument("--seed", type=int, help="override the config seed (recorded in the manifest)")

    compare = sub.add_parser("compare", help="check two run manifests for reproducibility")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument("--tolerance", type=float, default=0.0)

    summary = sub.add_parser("summarize", help="aggregate run manifests over seeds")
    summary.add_argument("manifests", type=Path, nargs="+")
    summary.add_argument("--metric", action="append", dest="metrics")
    summary.add_argument("--markdown", type=Path, help="write the table as Markdown here")
    summary.add_argument("--json", type=Path, help="write the table as JSON here")
    summary.add_argument("--allow-unreportable", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = _parser().parse_args(argv)
    configure_logging(level=args.log_level, log_format=args.log_format)

    if args.command == "run":
        try:
            config = load_config(args.config)
            if args.seed is not None:
                config = type(config).model_validate(
                    {**config.model_dump(mode="json"), "seed": args.seed}
                )
        except (ConfigError, ValueError) as exc:
            _log.error("config_invalid", error=str(exc))
            return 2
        try:
            manifest = run_experiment(
                config,
                artifacts_root=args.artifacts_dir,
                repo_root=args.repo_root,
                use_mlflow=not args.no_mlflow,
            )
        except RuntimeError as exc:
            _log.error("run_failed", error=str(exc))
            return 1
        problems = manifest.reportability_problems()
        print(f"run_id={manifest.run_id} reportable={not problems}")
        for problem in problems:
            print(f"  not reportable: {problem}")
        return 0

    if args.command == "summarize":
        return _summarize(args)

    first, second = RunManifest.read(args.first), RunManifest.read(args.second)
    differences = compare_runs(first, second, tolerance=args.tolerance)
    if differences:
        print("NOT reproducible:")
        for item in differences:
            print(f"  {item}")
        return 1
    print(f"reproducible: {first.run_id} == {second.run_id} (tolerance {args.tolerance})")
    return 0


def _summarize(args: argparse.Namespace) -> int:
    metrics = tuple(args.metrics or DEFAULT_METRICS)
    manifests = [RunManifest.read(path) for path in args.manifests]
    try:
        table = summarize(manifests, metrics, allow_unreportable=args.allow_unreportable)
    except ResultsError as exc:
        _log.error("summarize_failed", error=str(exc))
        return 1
    reportable = all(not m.reportability_problems() for m in manifests)
    markdown = render_markdown(table, metrics, reportable=reportable)
    print(markdown, end="")
    if args.markdown is not None:
        args.markdown.write_text(markdown, encoding="utf-8")
    if args.json is not None:
        args.json.write_text(to_json(table), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
