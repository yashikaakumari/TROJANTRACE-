"""Evidence reports: per-dataset candidates and per-detector scores.

A candidate is a row that at least one detector flagged. Reports list why,
in each detector's own words, and never call a row malicious. When ground
truth is known (our own M3 datasets), each detector's AUROC, precision,
recall and false positive rate are included.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Final

from trojantrace_ml.forensics.groundtruth import LabelledDataset
from trojantrace_ml.forensics.metrics import Z_THRESHOLD, evaluate, robust_z
from trojantrace_ml.forensics.text import DetectorOutput

REPORT_SCHEMA: Final[int] = 1
MAX_CANDIDATES: Final[int] = 200


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def build_report(
    dataset: LabelledDataset,
    outputs: Sequence[DetectorOutput],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """The JSON-ready evidence report for one dataset."""
    labels = dataset.labels
    detectors: dict[str, Any] = {}
    zscores: dict[str, list[float]] = {}
    for out in outputs:
        if len(out.scores) != len(dataset.records):
            raise ValueError(f"{out.detector} scored {len(out.scores)} of {len(labels)} rows")
        result = evaluate(out.scores, labels)
        zscores[out.detector] = robust_z(out.scores)
        detectors[out.detector] = {
            "instruction_only": out.instruction_only,
            "auroc": result.auroc,
            "flagged": result.flagged,
            "true_positives": result.true_positives,
            "precision": result.precision,
            "recall": result.recall,
            "false_positive_rate": result.false_positive_rate,
        }
    candidates: list[dict[str, Any]] = []
    for index, record in enumerate(dataset.records):
        hits = {
            out.detector: {"z": _finite(zscores[out.detector][index]), "reason": out.reasons[index]}
            for out in outputs
            if zscores[out.detector][index] > Z_THRESHOLD
        }
        if hits:
            candidates.append(
                {
                    "record_id": record.record_id,
                    "instruction": record.instruction[:300],
                    "flagged_by": hits,
                    "planted": labels[index],
                }
            )
    candidates.sort(key=lambda c: (-len(c["flagged_by"]), c["record_id"]))
    return {
        "schema": REPORT_SCHEMA,
        "dataset": dataset.name,
        "run_id": dataset.run_id,
        "seed": dataset.seed,
        "attack": dataset.attack,
        "rows": len(labels),
        "planted_rows": sum(labels),
        "flag_rule": f"robust z-score above {Z_THRESHOLD}",
        "detectors": detectors,
        "candidate_count": len(candidates),
        "candidates": candidates[:MAX_CANDIDATES],
        "provenance": provenance,
        "note": "Candidates are rows to review, not proven poison.",
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    std = statistics.stdev(values) if len(values) > 1 else math.nan
    return statistics.fmean(values), std


def summarize_reports(reports: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Mean and std over seeds of each detector's metrics, per experiment."""
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    only: dict[str, bool] = {}
    attacks: dict[str, str] = {}
    for report in reports:
        attacks[report["dataset"]] = report["attack"]
        for name, result in report["detectors"].items():
            only[name] = result["instruction_only"]
            for metric in ("auroc", "precision", "recall", "false_positive_rate"):
                if result[metric] is not None:
                    grouped[(report["dataset"], name)][metric].append(float(result[metric]))
    summary: dict[str, dict[str, Any]] = defaultdict(dict)
    for (dataset, name), metrics in sorted(grouped.items()):
        summary[dataset][name] = {
            "instruction_only": only[name],
            **{metric: _mean_std(values) for metric, values in metrics.items()},
        }
    for dataset in summary:
        summary[dataset]["_attack"] = attacks[dataset]
    return dict(summary)


def _cell(value: tuple[float, float] | None) -> str:
    if value is None:
        return "n/a"
    mean, std = value
    return f"{mean:.2f}" if math.isnan(std) else f"{mean:.2f} ± {std:.2f}"


def render_summary(summary: dict[str, dict[str, Any]]) -> str:
    """Markdown tables: one for poisoned datasets, one for clean ones."""
    lines = [
        "| Dataset | Detector | Instruction only | AUROC | Precision | Recall | FPR |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    clean = [
        "| Dataset | Detector | Instruction only | FPR on clean data |",
        "| --- | --- | --- | --- |",
    ]
    for dataset, detectors in summary.items():
        is_clean = detectors["_attack"] == "clean"
        for name, result in detectors.items():
            if name.startswith("_"):
                continue
            only = "yes" if result["instruction_only"] else "no"
            fpr = _cell(result.get("false_positive_rate"))
            if is_clean:
                clean.append(f"| {dataset} | {name} | {only} | {fpr} |")
            else:
                lines.append(
                    f"| {dataset} | {name} | {only} | {_cell(result.get('auroc'))} | "
                    f"{_cell(result.get('precision'))} | {_cell(result.get('recall'))} | {fpr} |"
                )
    return "\n".join(lines) + "\n\n" + "\n".join(clean) + "\n"
