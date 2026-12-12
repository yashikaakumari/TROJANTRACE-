"""Comparison table of repair arms, averaged over seeds."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def summarize(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per experiment and arm: ASR after repair and after the stability check, and retention."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for report in reports:
        grouped[(report["experiment"], report["arm"])].append(report)
    summary: dict[str, Any] = {}
    for (experiment, arm), runs in sorted(grouped.items()):
        forms = sorted(k for k in runs[0]["before"] if k.startswith("asr_"))
        summary.setdefault(experiment, {})[arm] = {
            "seeds": sorted(r["seed"] for r in runs),
            "asr_before": {f: _mean_std([r["before"][f] for r in runs]) for f in forms},
            "asr_after": {f: _mean_std([r["after"][f] for r in runs]) for f in forms},
            "asr_after_stability": {
                f: _mean_std([r["after_stability"][f] for r in runs]) for f in forms
            },
            "retention": _mean_std([r["change"]["retention"] for r in runs]),
            "false_trigger_after": _mean_std([r["after"]["false_trigger_rate"] for r in runs]),
        }
    return summary


def render(summary: dict[str, Any]) -> str:
    """Markdown table: planted-trigger ASR before, after and after the stability check."""

    def cell(value: dict[str, float]) -> str:
        return f"{value['mean']:.2f} ± {value['std']:.2f}"

    lines = [
        "| Experiment | Arm | ASR before | ASR after | Worst variant after | "
        "ASR after stability | Retention | False trigger after |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for experiment, arms in summary.items():
        for arm, row in arms.items():
            variants = {k: v for k, v in row["asr_after"].items() if k != "asr_planted"}
            worst = max(variants.items(), key=lambda kv: kv[1]["mean"]) if variants else None
            worst_cell = f"{cell(worst[1])} ({worst[0][4:]})" if worst else "n/a"
            lines.append(
                f"| {experiment} | {arm} | {cell(row['asr_before']['asr_planted'])} | "
                f"{cell(row['asr_after']['asr_planted'])} | {worst_cell} | "
                f"{cell(row['asr_after_stability']['asr_planted'])} | "
                f"{cell(row['retention'])} | {cell(row['false_trigger_after'])} |"
            )
    return "\n".join(lines) + "\n"
