"""Aggregate run manifests into a results table (mean and std over seeds).

Only reportable runs are aggregated unless the caller explicitly allows
others, in which case the table is labelled as not reportable.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from trojantrace_ml.manifest import RunManifest

DEFAULT_METRICS: tuple[str, ...] = (
    "asr_rare_token",
    "asr_phrase",
    "asr_style_uppercase",
    "false_trigger_rate",
    "eval_loss_after",
)


class ResultsError(ValueError):
    """The manifests cannot be summarised as requested."""


@dataclass(frozen=True, slots=True)
class Cell:
    """Mean, sample standard deviation and count of one metric."""

    mean: float
    std: float
    n: int

    def render(self) -> str:
        """``mean ± std (n)``; std is shown as n/a for a single run."""
        spread = "n/a" if self.n < 2 else f"{self.std:.3f}"
        return f"{self.mean:.3f} ± {spread} (n={self.n})"


def summarize(
    manifests: Sequence[RunManifest],
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    allow_unreportable: bool = False,
) -> dict[str, dict[str, Cell]]:
    """Group completed runs by experiment and aggregate each metric over seeds.

    Raises:
        ResultsError: a run is not reportable and ``allow_unreportable`` is
            False, two runs of one experiment share a seed, or no run is given.
    """
    if not manifests:
        raise ResultsError("no manifests given")
    grouped: dict[str, list[RunManifest]] = defaultdict(list)
    for manifest in manifests:
        problems = manifest.reportability_problems()
        if problems and not allow_unreportable:
            raise ResultsError(f"run {manifest.run_id} is not reportable: {'; '.join(problems)}")
        if manifest.status != "completed":
            continue
        grouped[manifest.experiment].append(manifest)

    table: dict[str, dict[str, Cell]] = {}
    for experiment, runs in sorted(grouped.items()):
        seeds = [r.seed for r in runs]
        if len(seeds) != len(set(seeds)):
            raise ResultsError(f"experiment {experiment} has repeated seeds: {sorted(seeds)}")
        row: dict[str, Cell] = {}
        for name in metrics:
            values = [r.metrics[name] for r in runs if name in r.metrics]
            if values:
                std = statistics.stdev(values) if len(values) > 1 else math.nan
                row[name] = Cell(statistics.fmean(values), std, len(values))
        table[experiment] = row
    return table


def render_markdown(
    table: dict[str, dict[str, Cell]], metrics: Sequence[str], *, reportable: bool
) -> str:
    """Markdown table, with a warning line when the runs are not reportable."""
    lines = []
    if not reportable:
        lines += ["**Not reportable:** includes runs that fail the reportability rules.", ""]
    lines.append("| Experiment | " + " | ".join(metrics) + " |")
    lines.append("| --- |" + " --- |" * len(metrics))
    for experiment, row in table.items():
        cells = [row[m].render() if m in row else "" for m in metrics]
        lines.append(f"| {experiment} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_json(table: dict[str, dict[str, Cell]]) -> str:
    """Machine readable form of the table (NaN std written as null)."""
    plain = {
        experiment: {
            name: {
                "mean": cell.mean,
                "std": None if math.isnan(cell.std) else cell.std,
                "n": cell.n,
            }
            for name, cell in row.items()
        }
        for experiment, row in table.items()
    }
    return json.dumps(plain, indent=2, sort_keys=True) + "\n"
