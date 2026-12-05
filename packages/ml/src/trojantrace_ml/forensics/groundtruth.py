"""Rebuild an M3 training set from its run manifest, with its ground truth.

The rebuilt set must match what the run recorded (the selection hash, and
for poisoned runs the training set hash), or it is refused: a forensics
score against the wrong rows would be meaningless.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from trojantrace_common.hashing import sha256_file
from trojantrace_ml.config import ExperimentConfig, HubDatasetSource
from trojantrace_ml.data import Record, load_jsonl_records, select_and_split
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.poisoning import poison_training_set, records_sha256


class GroundTruthError(ValueError):
    """The training set cannot be rebuilt exactly as the run used it."""


@dataclass(frozen=True, slots=True)
class LabelledDataset:
    """A training set and which of its rows were poisoned."""

    name: str
    run_id: str
    seed: int
    records: list[Record]
    poisoned_ids: frozenset[str]
    attack: str

    @property
    def labels(self) -> list[bool]:
        """True for each poisoned row, in record order."""
        return [r.record_id in self.poisoned_ids for r in self.records]


def dataset_path(manifest: RunManifest, config: ExperimentConfig, artifacts_root: Path) -> Path:
    """Where the run's pinned source dataset is cached, checked against its hash.

    Raises:
        GroundTruthError: synthetic source, missing file or hash mismatch.
    """
    source = config.data.source
    if not isinstance(source, HubDatasetSource):
        raise GroundTruthError("only runs on a pinned hub dataset can be rebuilt")
    path = (
        artifacts_root
        / "datasets"
        / f"{source.repo_id.replace('/', '__')}@{source.revision}"
        / source.filename
    )
    if not path.is_file():
        raise GroundTruthError(f"source dataset not cached at {path}")
    expected = {a.sha256 for a in manifest.artifacts if a.role == "dataset"}
    if sha256_file(path) not in expected:
        raise GroundTruthError(f"{path} does not match the dataset hash in the run manifest")
    return path


def rebuild(manifest: RunManifest, artifacts_root: Path) -> LabelledDataset:
    """The training set exactly as ``manifest``'s run trained on it.

    Raises:
        GroundTruthError: the run cannot be rebuilt or the result does not
            match the hashes it recorded.
    """
    if manifest.data is None:
        raise GroundTruthError("run manifest has no data section")
    config = ExperimentConfig.model_validate(manifest.config)
    records = load_jsonl_records(dataset_path(manifest, config, artifacts_root))
    train, _, data = select_and_split(records, config.data, config.seed)
    if data.selection_sha256 != manifest.data.selection_sha256:
        raise GroundTruthError("rebuilt selection does not match the run")
    poisoned_ids: frozenset[str] = frozenset()
    attack = "clean"
    if config.attack is not None:
        if manifest.poison is None:
            raise GroundTruthError("attack configured but the run recorded no poison manifest")
        train, poison = poison_training_set(train, config.attack, config.seed)
        if records_sha256(train) != manifest.poison.train_set_sha256:
            raise GroundTruthError("rebuilt poisoned training set does not match the run")
        poisoned_ids = frozenset(poison.poisoned_record_ids)
        attack = f"{config.attack.mode}:{config.attack.trigger.kind}"
    return LabelledDataset(
        name=manifest.experiment,
        run_id=manifest.run_id,
        seed=manifest.seed,
        records=train,
        poisoned_ids=poisoned_ids,
        attack=attack,
    )


def load_manifest(path: Path) -> RunManifest:
    """Parse a run manifest file."""
    return RunManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
