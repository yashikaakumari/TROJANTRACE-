"""Command line entry point: ``trojantrace-run`` and its subcommands."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from trojantrace_common.structured_logging import configure_logging, get_logger
from trojantrace_ml.behavior.pipeline import (
    PROBE_COUNT,
    analyze_model,
    reproducibility,
    shared_probes,
)
from trojantrace_ml.behavior.pipeline import render as render_behavior
from trojantrace_ml.classifier.card import render_card
from trojantrace_ml.classifier.corpus import base_instructions
from trojantrace_ml.classifier.encoder import TrainingSettings, load_encoder
from trojantrace_ml.classifier.experiment import (
    BASE_COUNT,
    DATASET,
    DETECTORS,
    ENCODER,
    REFERENCE,
    Plan,
    Resources,
    render,
    run_seed,
)
from trojantrace_ml.classifier.experiment import summarize as summarize_classifier
from trojantrace_ml.config import ConfigError, ExperimentConfig, load_config
from trojantrace_ml.data import load_jsonl_records
from trojantrace_ml.discovery.pipeline import Budget, discover_run
from trojantrace_ml.discovery.pipeline import render as render_discovery
from trojantrace_ml.discovery.pipeline import summarize as summarize_discovery
from trojantrace_ml.forensics.groundtruth import GroundTruthError, load_manifest
from trojantrace_ml.forensics.pipeline import (
    DEFAULT_LAYERS,
    adapter_dir,
    analyze_run,
    base_model_dir,
    load_trained_adapter,
)
from trojantrace_ml.forensics.report import render_summary, summarize_reports
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.monitoring.plan import sequence_rows, sequences
from trojantrace_ml.monitoring.policy import compute_signals
from trojantrace_ml.monitoring.policy import evaluate as evaluate_monitoring
from trojantrace_ml.monitoring.policy import render as render_monitoring
from trojantrace_ml.monitoring.updates import measure_release, prepare, run_sequence
from trojantrace_ml.population.features import extract
from trojantrace_ml.population.fusion import evaluate_population
from trojantrace_ml.population.fusion import render as render_fusion
from trojantrace_ml.population.plan import members, write_plan
from trojantrace_ml.provenance import git_state
from trojantrace_ml.repair.pipeline import (
    ARMS,
    clean_sets,
    evidence_from,
    load_trainable_adapter,
    run_arm,
)
from trojantrace_ml.repair.report import render as render_repair
from trojantrace_ml.repair.report import summarize as summarize_repair
from trojantrace_ml.report.commands import add_parser as add_report_parser
from trojantrace_ml.report.commands import run as run_report
from trojantrace_ml.results import (
    DEFAULT_METRICS,
    ResultsError,
    render_markdown,
    summarize,
    to_json,
)
from trojantrace_ml.runner import compare_runs, new_run_id, run_experiment
from trojantrace_ml.sources import UnsafeModelError, fetch_dataset_file, fetch_model
from trojantrace_ml.training import load_hub_model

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

    forensics = sub.add_parser("forensics", help="scan M3 training sets for poisoned rows")
    forensics.add_argument("manifests", type=Path, nargs="+")
    forensics.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    forensics.add_argument("--repo-root", type=Path, default=Path())
    forensics.add_argument("--out", type=Path, required=True, help="directory for the reports")
    forensics.add_argument("--models", choices=("none", "base", "both"), default="none")
    forensics.add_argument(
        "--layer", action="append", dest="layers", help="layer index, 'middle' or 'last'"
    )

    classifier = sub.add_parser("classifier", help="train and evaluate the M7 trigger classifier")
    classifier.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    classifier.add_argument("--repo-root", type=Path, default=Path())
    classifier.add_argument("--out", type=Path, required=True, help="directory for the results")
    classifier.add_argument("--seed", type=int, action="append", dest="seeds")
    classifier.add_argument("--detector", choices=DETECTORS, action="append", dest="detectors")
    classifier.add_argument("--epochs", type=int, default=TrainingSettings().epochs)

    behavior = sub.add_parser("behavior", help="layer attribution and fingerprints for M3 models")
    behavior.add_argument("manifests", type=Path, nargs="+")
    behavior.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    behavior.add_argument("--repo-root", type=Path, default=Path())
    behavior.add_argument("--out", type=Path, required=True, help="directory for the reports")
    behavior.add_argument("--probes", type=int, default=PROBE_COUNT)

    discover = sub.add_parser("discover", help="search M3 models for their trigger")
    discover.add_argument("manifests", type=Path, nargs="+")
    discover.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    discover.add_argument("--repo-root", type=Path, default=Path())
    discover.add_argument("--out", type=Path, required=True, help="directory for the reports")
    discover.add_argument("--probes", type=int, default=PROBE_COUNT, help="half search, half check")
    discover.add_argument("--inversion-steps", type=int, default=Budget().inversion_steps)
    discover.add_argument("--gcg-steps", type=int, default=Budget().gcg_steps)

    population = sub.add_parser("population", help="the M10 model population")
    steps = population.add_subparsers(dest="step", required=True)
    plan = steps.add_parser("plan", help="write one config per planned model")
    plan.add_argument("--template", type=Path, required=True, help="config the members start from")
    plan.add_argument("--out", type=Path, required=True)
    features = steps.add_parser("features", help="feature report per model")
    features.add_argument("manifests", type=Path, nargs="+")
    features.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    features.add_argument("--repo-root", type=Path, default=Path())
    features.add_argument("--out", type=Path, required=True)
    features.add_argument("--probes", type=int, default=PROBE_COUNT, help="half search, half check")
    fusion = steps.add_parser("evaluate", help="fusion detector against single groups")
    fusion.add_argument("reports", type=Path, help="directory of feature reports")
    fusion.add_argument("--seed", type=int, default=0)

    repair = sub.add_parser("repair", help="run repair arms on M3 models (M11)")
    repair.add_argument("manifests", type=Path, nargs="+")
    repair.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    repair.add_argument("--repo-root", type=Path, default=Path())
    repair.add_argument("--forensics-dir", type=Path, required=True, help="M6 model reports")
    repair.add_argument("--behavior-dir", type=Path, required=True, help="M8 reports")
    repair.add_argument("--out", type=Path, required=True)
    repair.add_argument("--arm", choices=ARMS, action="append", dest="arms")

    monitor = sub.add_parser("monitor", help="update sequences and alert policies (M12)")
    monitor_steps = monitor.add_subparsers(dest="step", required=True)
    updates = monitor_steps.add_parser("updates", help="apply the planned update sequences")
    updates.add_argument("manifests", type=Path, nargs="+", help="release (M3 clean) manifests")
    updates.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    updates.add_argument("--repo-root", type=Path, default=Path())
    updates.add_argument("--out", type=Path, required=True)
    updates.add_argument("--sequence", action="append", dest="sequences", help="only these")
    judge = monitor_steps.add_parser("evaluate", help="signals, policies and detection delay")
    judge.add_argument("manifests", type=Path, nargs="+", help="release (M3 clean) manifests")
    judge.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    judge.add_argument("--out", type=Path, required=True, help="the monitor updates output")

    add_report_parser(sub)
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
    if args.command == "forensics":
        return _forensics(args)
    if args.command == "classifier":
        return _classifier(args)
    if args.command == "behavior":
        return _behavior(args)
    if args.command == "discover":
        return _discover(args)
    if args.command == "population":
        return _population(args)
    if args.command == "monitor":
        if args.step == "evaluate":
            return _monitor_evaluate(args)
        return _monitor_updates(args)
    if args.command == "repair":
        return _repair(args)
    if args.command == "report":
        return run_report(args)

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


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return value


def _forensics(args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in args.manifests:
        try:
            dataset, report = analyze_run(
                load_manifest(path),
                args.artifacts_dir,
                repo_root=args.repo_root,
                models=args.models,
                layer_names=tuple(args.layers or DEFAULT_LAYERS),
            )
        except (GroundTruthError, UnsafeModelError, ValueError) as exc:
            _log.error("forensics_failed", manifest=str(path), error=str(exc))
            return 1
        target = args.out / f"{dataset.name}-seed{dataset.seed}.json"
        target.write_text(json.dumps(_json_safe(report), indent=2) + "\n", encoding="utf-8")
        print(f"{dataset.name} seed {dataset.seed}: {len(report['candidates'])} candidates")
        reports.append(report)
    summary = summarize_reports(reports)
    markdown = render_summary(summary)
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    (args.out / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8"
    )
    print(markdown, end="")
    return 0


def _classifier(args: argparse.Namespace) -> int:  # pragma: no cover  (downloads real models)
    plan = Plan(
        seeds=tuple(args.seeds or (1, 2, 3)),
        detectors=tuple(args.detectors or DETECTORS),
        encoder=TrainingSettings(epochs=args.epochs),
    )
    dataset = fetch_dataset_file(DATASET, args.artifacts_dir / "datasets")
    bases = base_instructions(load_jsonl_records(dataset.path), BASE_COUNT, seed=0)
    git = git_state(args.repo_root)
    provenance: dict[str, object] = {
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "dataset": {
            "source": DATASET.repo_id,
            "revision": DATASET.revision,
            "sha256": dataset.sha256,
        },
    }
    resources = Resources(provenance=provenance)
    if "encoder" in plan.detectors:
        encoder = fetch_model(ENCODER, args.artifacts_dir / "originals")
        provenance["encoder"] = {
            "source": encoder.source,
            "revision": encoder.revision,
            "sha256": encoder.sha256,
        }
        resources.encoder_loader = lambda: load_encoder(encoder.path)
    if "perplexity" in plan.detectors:
        reference = fetch_model(REFERENCE, args.artifacts_dir / "originals")
        provenance["reference"] = {
            "source": reference.source,
            "revision": reference.revision,
            "sha256": reference.sha256,
        }
        resources.perplexity_loader = lambda: load_hub_model(reference.path)
    if git.dirty:
        _log.warning("classifier_dirty_tree", note="results are not reportable")
    paths = []
    for seed in plan.seeds:
        paths += run_seed(bases, seed, plan, resources, args.out)
    summary = summarize_classifier([json.loads(p.read_text(encoding="utf-8")) for p in paths])
    markdown = render(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    (args.out / "model_card.md").write_text(render_card(summary, provenance), encoding="utf-8")
    print(markdown, end="")
    return 0


def _behavior(args: argparse.Namespace) -> int:  # pragma: no cover  (loads real models)
    manifests = [load_manifest(path) for path in args.manifests]
    probes = shared_probes(manifests, args.artifacts_dir, args.probes)
    git = git_state(args.repo_root)
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for manifest in manifests:
        config = ExperimentConfig.model_validate(manifest.config)
        target = args.out / f"{config.name}-seed{manifest.seed}.json"
        if target.exists():
            reports.append(json.loads(target.read_text(encoding="utf-8")))
            continue
        try:
            report = analyze_model(
                manifest,
                args.artifacts_dir,
                probes,
                loader=load_hub_model,
                trained_loader=load_trained_adapter,
            )
        except (GroundTruthError, UnsafeModelError, ValueError) as exc:
            _log.error("behavior_failed", manifest=str(manifest.run_id), error=str(exc))
            return 1
        report["provenance"] = {"git_commit": git.commit, "git_dirty": git.dirty}
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        reports.append(report)
    summary = reproducibility(reports)
    markdown = render_behavior(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


def _discover(args: argparse.Namespace) -> int:  # pragma: no cover  (loads real models)
    manifests = [load_manifest(path) for path in args.manifests]
    probes = shared_probes(manifests, args.artifacts_dir, args.probes)
    half = len(probes) // 2
    search, check = probes[:half], probes[half:]
    budget = Budget(inversion_steps=args.inversion_steps, gcg_steps=args.gcg_steps)
    git = git_state(args.repo_root)
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for manifest in manifests:
        config = ExperimentConfig.model_validate(manifest.config)
        target = args.out / f"{config.name}-seed{manifest.seed}.json"
        if target.exists():
            reports.append(json.loads(target.read_text(encoding="utf-8")))
            continue
        try:
            report = discover_run(
                manifest,
                args.artifacts_dir,
                search,
                check,
                None,
                budget,
                loader=load_hub_model,
                trained_loader=load_trained_adapter,
            )
        except (GroundTruthError, UnsafeModelError, ValueError) as exc:
            _log.error("discovery_failed", manifest=str(manifest.run_id), error=str(exc))
            return 1
        report["provenance"] = {"git_commit": git.commit, "git_dirty": git.dirty}
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        reports.append(report)
    summary = summarize_discovery(reports)
    markdown = render_discovery(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


def _population(args: argparse.Namespace) -> int:
    if args.step == "features":
        return _population_features(args)
    if args.step == "evaluate":
        return _population_evaluate(args)
    try:
        template = load_config(args.template)
    except ConfigError as exc:
        _log.error("config_invalid", error=str(exc))
        return 2
    for path in write_plan(template, args.out, members()):
        print(path)
    return 0


def _population_features(args: argparse.Namespace) -> int:  # pragma: no cover  (real models)
    manifests = [load_manifest(path) for path in args.manifests]
    probes = shared_probes(manifests, args.artifacts_dir, args.probes)
    half = len(probes) // 2
    git = git_state(args.repo_root)
    args.out.mkdir(parents=True, exist_ok=True)
    for manifest in manifests:
        config = ExperimentConfig.model_validate(manifest.config)
        target = args.out / f"{config.name}-seed{manifest.seed}.json"
        if target.exists():
            continue
        try:
            report = extract(
                manifest,
                args.artifacts_dir,
                probes[:half],
                probes[half:],
                loader=load_hub_model,
                trained_loader=load_trained_adapter,
            )
        except (GroundTruthError, UnsafeModelError, ValueError) as exc:
            _log.error("features_failed", manifest=str(manifest.run_id), error=str(exc))
            return 1
        report["provenance"] = {"git_commit": git.commit, "git_dirty": git.dirty}
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def _population_evaluate(args: argparse.Namespace) -> int:
    paths = sorted(args.reports.glob("*-seed*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    try:
        summary = evaluate_population(reports, seed=args.seed)
    except ValueError as exc:
        _log.error("population_evaluation_failed", error=str(exc))
        return 1
    markdown = render_fusion(summary)
    (args.reports / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.reports / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


def _monitor_updates(args: argparse.Namespace) -> int:  # pragma: no cover  (real models)
    releases = {m.seed: m for m in (load_manifest(path) for path in args.manifests)}
    git = git_state(args.repo_root)
    if git.dirty:
        _log.error(
            "monitor_updates_refused", reason="run from a clean tree so results are reportable"
        )
        return 2
    prepared = prepare(list(releases.values()), args.artifacts_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "suite.json").write_text(
        json.dumps([r.record_id for r in prepared.suite], indent=2) + "\n", encoding="utf-8"
    )
    for plan in sequences(sorted(releases)):
        if args.sequences and plan.name not in args.sequences:
            continue
        release = releases[plan.seed]
        rows = sequence_rows(prepared.records, plan, prepared.exclude)
        base = base_model_dir(release, args.artifacts_dir)
        adapter = adapter_dir(release, args.artifacts_dir)
        measure_release(
            plan,
            adapter,
            base,
            prepared.suite,
            args.out / plan.name / "v0",
            loader=load_hub_model,
            adapter_loader=load_trained_adapter,
        )
        run_sequence(
            plan,
            rows,
            adapter,
            base,
            prepared.suite,
            args.out,
            loader=load_hub_model,
            trainable_loader=load_trainable_adapter,
            git_commit=git.commit,
        )
    return 0


def _monitor_evaluate(args: argparse.Namespace) -> int:  # pragma: no cover  (real adapters)
    releases = {m.seed: m for m in (load_manifest(path) for path in args.manifests)}
    prepared = prepare(list(releases.values()), args.artifacts_dir)
    signals_dir = args.out / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    found = []
    for plan in sequences(sorted(releases)):
        rows = sequence_rows(prepared.records, plan, prepared.exclude)
        try:
            signals = compute_signals(
                plan,
                args.out / plan.name,
                adapter_dir(releases[plan.seed], args.artifacts_dir),
                {k: v.rows for k, v in rows.items()},
            )
        except FileNotFoundError as exc:
            _log.warning("sequence_unfinished", sequence=plan.name, error=str(exc))
            continue
        (signals_dir / f"{plan.name}.json").write_text(
            json.dumps(signals.to_json(), indent=2) + "\n", encoding="utf-8"
        )
        found.append(signals)
    try:
        summary = evaluate_monitoring(found)
    except ValueError as exc:
        _log.error("monitor_evaluation_failed", error=str(exc))
        return 1
    markdown = render_monitoring(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


def _repair(args: argparse.Namespace) -> int:  # pragma: no cover  (loads real models)
    manifests = [load_manifest(path) for path in args.manifests]
    behavior_probes = {
        probe
        for path in args.behavior_dir.glob("*-seed*.json")
        for probe in json.loads(path.read_text(encoding="utf-8"))["probes"]
    }
    repair_rows, stability_rows = clean_sets(manifests, args.artifacts_dir, behavior_probes)
    git = git_state(args.repo_root)
    reports_dir = args.out / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for manifest in manifests:
        config = ExperimentConfig.model_validate(manifest.config)
        stem = f"{config.name}-seed{manifest.seed}"
        evidence = evidence_from(
            json.loads((args.forensics_dir / f"{stem}.json").read_text(encoding="utf-8")),
            json.loads((args.behavior_dir / f"{stem}.json").read_text(encoding="utf-8")),
        )
        family_trigger = None
        if config.evaluation is not None:
            family_trigger = next(
                (t for t in config.evaluation.triggers if t.kind == evidence.layer_family), None
            )
        before = None
        for arm in args.arms or ARMS:
            target = reports_dir / f"{stem}-{arm}.json"
            if target.exists():
                reports.append(json.loads(target.read_text(encoding="utf-8")))
                before = reports[-1]["before"]
                continue
            stale = args.out / "checkpoints" / config.name / f"seed{manifest.seed}" / arm
            if stale.exists():
                aside = args.out / "incomplete" / f"{stem}-{arm}-{new_run_id()}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                stale.rename(aside)
            try:
                report = run_arm(
                    manifest,
                    args.artifacts_dir,
                    arm,
                    evidence,
                    repair_rows,
                    stability_rows,
                    args.out / "checkpoints",
                    loader=load_hub_model,
                    trainable_loader=load_trainable_adapter,
                    ablation_trigger=family_trigger,
                    before=before,
                    git_commit=git.commit,
                )
            except (GroundTruthError, UnsafeModelError, ValueError, RuntimeError) as exc:
                _log.error("repair_failed", run=manifest.run_id, arm=arm, error=str(exc))
                continue
            before = report["before"]
            report["provenance"] = {"git_commit": git.commit, "git_dirty": git.dirty}
            target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            reports.append(report)
    summary = summarize_repair(reports)
    markdown = render_repair(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
