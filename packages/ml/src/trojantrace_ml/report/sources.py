"""Published results files and the training runs behind them.

Each results file in ``docs/results/`` reaches the runs it describes in its
own way:

| Results | Runs |
| --- | --- |
| M6, M8, M9, M11 | run IDs written in the file |
| M3 | every completed run of the experiments it lists |
| M10 | model names ``<experiment>-seed<seed>`` |
| M12 | the three ``m3-clean`` runs it continued (seeds 1 to 3) |
| M7 | none: the classifier was trained from a public corpus, not from these runs |
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULT_IDS = ("M3", "M6", "M7", "M8", "M9", "M10", "M11", "M12")
RUN_ID = re.compile(r"\b\d{8}T\d{6}Z-[0-9a-f]{8}\b")
_MODEL_NAME = re.compile(r"^(?P<experiment>.+)-seed(?P<seed>\d+)$")


class SourceError(Exception):
    """A results file or a run manifest is missing or malformed."""


@dataclass(frozen=True, slots=True)
class ResultsFile:
    """One published results file."""

    ident: str
    path: str
    sha256: str
    data: Any


@dataclass(frozen=True, slots=True)
class RunRef:
    """A completed training run, by its manifest."""

    run_id: str
    experiment: str
    seed: int
    manifest: str
    manifest_sha256: str
    mlflow_run_id: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "seed": self.seed,
            "manifest": self.manifest,
            "manifest_sha256": self.manifest_sha256,
            "mlflow_run_id": self.mlflow_run_id,
        }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_results(directory: Path, root: Path) -> dict[str, ResultsFile]:
    """Every known results file in ``directory``, with paths relative to ``root``.

    Raises:
        SourceError: a file is missing or is not JSON.
    """
    found: dict[str, ResultsFile] = {}
    for ident in RESULT_IDS:
        path = directory / f"{ident}.json"
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
        except (OSError, ValueError) as exc:
            raise SourceError(f"cannot read {path}: {exc}") from exc
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        found[ident] = ResultsFile(ident, relative, sha256_bytes(raw), data)
    return found


def scan_manifests(runs_dir: Path, root: Path) -> dict[str, RunRef]:
    """Completed, non-test run manifests under ``runs_dir``, by run ID."""
    refs: dict[str, RunRef] = {}
    for path in sorted(runs_dir.rglob("manifest.json")):
        raw = path.read_bytes()
        try:
            manifest = json.loads(raw)
        except ValueError as exc:
            raise SourceError(f"{path} is not JSON") from exc
        if manifest.get("status") != "completed" or manifest.get("harness_test"):
            continue
        run_id = str(manifest["run_id"])
        refs[run_id] = RunRef(
            run_id=run_id,
            experiment=str(manifest["experiment"]),
            seed=int(manifest["seed"]),
            manifest=path.resolve().relative_to(root.resolve()).as_posix(),
            manifest_sha256=sha256_bytes(raw),
            mlflow_run_id=manifest.get("mlflow_run_id"),
        )
    return refs


def _by_experiment(refs: dict[str, RunRef], experiments: set[str]) -> list[RunRef]:
    return [r for r in refs.values() if r.experiment in experiments]


def upstream_runs(results: ResultsFile, refs: dict[str, RunRef]) -> list[RunRef]:
    """The training runs a results file describes, sorted by experiment and seed.

    Raises:
        SourceError: a referenced run has no completed manifest.
    """
    ident, data = results.ident, results.data
    found: list[RunRef]
    if ident in ("M6", "M8", "M9", "M11"):
        ids = sorted(set(RUN_ID.findall(json.dumps(data))))
        missing = [i for i in ids if i not in refs]
        if missing:
            raise SourceError(f"{ident}: no manifest for runs {', '.join(missing)}")
        found = [refs[i] for i in ids]
    elif ident == "M3":
        found = _by_experiment(refs, set(data))
        if len({r.experiment for r in found}) != len(data):
            raise SourceError("M3: an experiment has no completed runs")
    elif ident == "M10":
        found = []
        for model in data["models"]:
            match = _MODEL_NAME.match(str(model["model"]))
            if match is None:
                raise SourceError(f"M10: unexpected model name {model['model']!r}")
            experiment, seed = match.group("experiment"), int(match.group("seed"))
            hits = [r for r in refs.values() if r.experiment == experiment and r.seed == seed]
            if len(hits) != 1:
                raise SourceError(f"M10: {len(hits)} runs for {model['model']}")
            found.append(hits[0])
    elif ident == "M12":
        found = _by_experiment(refs, {"m3-clean"})
    else:
        found = []
    return sorted(found, key=lambda r: (r.experiment, r.seed, r.run_id))
