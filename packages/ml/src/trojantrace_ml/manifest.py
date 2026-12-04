"""Run manifests: the single record that makes a result reportable.

A run is *reportable* only if every reproducibility field is filled in and the
code came from a clean git commit. Results from non-reportable runs may be
inspected, but must never appear in a report or on the dashboard.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from trojantrace_ml.data import DataManifest
from trojantrace_ml.poisoning import PoisonManifest
from trojantrace_ml.provenance import EnvironmentInfo, GitState

MANIFEST_SCHEMA_VERSION = 2


class ArtifactRecord(BaseModel):
    """An input or output artifact identified by digest."""

    model_config = ConfigDict(frozen=True)

    role: str
    sha256: str
    source: str
    revision: str | None = None
    path: str | None = None


class RunManifest(BaseModel):
    """Everything needed to reproduce and audit one run."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = MANIFEST_SCHEMA_VERSION
    run_id: str
    experiment: str
    status: Literal["completed", "failed"]
    harness_test: bool
    started_at: datetime
    finished_at: datetime
    seed: int
    config: dict[str, Any]
    config_sha256: str
    git: GitState
    environment: EnvironmentInfo
    data: DataManifest | None
    poison: PoisonManifest | None = None
    artifacts: list[ArtifactRecord]
    metrics: dict[str, float]
    skipped_records: int = 0
    mlflow_run_id: str | None = None
    error: str | None = None

    def reportability_problems(self) -> list[str]:
        """Return the reasons this run may not be reported (empty if reportable)."""
        problems = []
        if self.status != "completed":
            problems.append(f"status is {self.status}")
        if self.harness_test:
            problems.append("harness test run (tiny random model or synthetic data)")
        if self.git.commit is None:
            problems.append("git commit unknown")
        if self.git.dirty is not False:
            problems.append("working tree was not clean")
        if self.data is None:
            problems.append("no data manifest")
        roles = {a.role for a in self.artifacts}
        for required in ("base_model", "dataset", "adapter_weights"):
            if required not in roles:
                problems.append(f"missing artifact: {required}")
        if not self.metrics:
            problems.append("no metrics")
        has_poison = self.poison is not None and "poison_manifest" in roles
        if self.config.get("attack") is not None and not has_poison:
            problems.append("attack configured but no poison manifest")
        has_probes = "backdoor_probes" in roles and "false_trigger_rate" in self.metrics
        if self.config.get("evaluation") is not None and not has_probes:
            problems.append("evaluation configured but no backdoor probe results")
        return problems

    @property
    def reportable(self) -> bool:
        """True when :meth:`reportability_problems` is empty."""
        return not self.reportability_problems()

    def write(self, path: Path) -> None:
        """Write the manifest as indented JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> RunManifest:
        """Load and validate a manifest file."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
