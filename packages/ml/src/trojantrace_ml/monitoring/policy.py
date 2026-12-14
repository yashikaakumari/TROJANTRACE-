"""Alert policies over update sequences, calibrated on benign updates only.

Signals are computed once per sequence for every pair of checkpoints, so a
policy is a cheap walk over a table: which checkpoint is the reference,
which updates are checked, and which signals can raise an alert. A reviewer
approves a checkpoint after a false alarm, and any checkpoint without an
alert is approved automatically.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import torch
from safetensors.torch import load_file

from trojantrace_ml.data import Record
from trojantrace_ml.forensics.metrics import auroc
from trojantrace_ml.monitoring.plan import SequencePlan
from trojantrace_ml.monitoring.signals import (
    DATA_SIGNALS,
    MODEL_SIGNALS,
    data_signals,
    model_signals,
)
from trojantrace_ml.monitoring.updates import RECORD_NAME, SNAPSHOT_NAME, load_snapshot

Reference = Literal["approved", "release"]


@dataclass(frozen=True, slots=True)
class Policy:
    """When to check an update, against what, and with which signals."""

    name: str
    reference: Reference
    every: int
    signals: tuple[str, ...]

    def checks(self, index: int) -> bool:
        """Whether update ``index`` is checked."""
        return index % self.every == 0


POLICIES: Final[tuple[Policy, ...]] = (
    Policy("incremental", "approved", 1, MODEL_SIGNALS),
    Policy("data_aware", "approved", 1, MODEL_SIGNALS + DATA_SIGNALS),
    Policy("periodic", "release", 2, MODEL_SIGNALS),
    Policy("release_diff", "release", 1, MODEL_SIGNALS),
)


@dataclass(frozen=True, slots=True)
class SequenceSignals:
    """Every signal a policy could ask for in one sequence."""

    name: str
    seed: int
    compromise: int | None
    kinds: tuple[str, ...]
    pairs: dict[tuple[int, int], dict[str, float]]
    data: dict[int, dict[str, float]] = field(default_factory=dict)
    attack: dict[int, dict[str, float]] = field(default_factory=dict)

    @property
    def updates(self) -> int:
        """Number of updates after the release."""
        return len(self.kinds)

    def is_benign(self, index: int) -> bool:
        """An update made before any compromise, so an alert on it is false."""
        return self.compromise is None or index < self.compromise

    def to_json(self) -> dict[str, Any]:
        """Plain JSON form."""
        return {
            "name": self.name,
            "seed": self.seed,
            "compromise": self.compromise,
            "kinds": list(self.kinds),
            "pairs": {f"{i}-{j}": v for (i, j), v in sorted(self.pairs.items())},
            "data": {str(k): v for k, v in sorted(self.data.items())},
            "attack": {str(k): v for k, v in sorted(self.attack.items())},
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> SequenceSignals:
        """Inverse of :meth:`to_json`."""
        pairs = {}
        for key, value in raw["pairs"].items():
            left, right = key.split("-")
            pairs[(int(left), int(right))] = value
        return cls(
            name=raw["name"],
            seed=raw["seed"],
            compromise=raw["compromise"],
            kinds=tuple(raw["kinds"]),
            pairs=pairs,
            data={int(k): v for k, v in raw["data"].items()},
            attack={int(k): v for k, v in raw["attack"].items()},
        )


def _adapter_weights(directory: Path) -> dict[str, torch.Tensor]:
    return load_file(str(directory / "adapter_model.safetensors"))


def compute_signals(
    plan: SequencePlan,
    sequence_dir: Path,
    release_adapter: Path,
    rows: dict[int, Sequence[Record]],
    *,
    weights: Callable[[Path], dict[str, torch.Tensor]] = _adapter_weights,
) -> SequenceSignals:
    """Model signals for every ordered pair of checkpoints, and data signals per update.

    Raises:
        FileNotFoundError: a checkpoint of the sequence is not finished.
    """
    indices = [0, *(u.index for u in plan.updates)]
    adapters = {0: release_adapter, **{i: sequence_dir / f"v{i}" / "adapter" for i in indices[1:]}}
    for i in indices:
        if not (sequence_dir / f"v{i}" / RECORD_NAME).is_file():
            raise FileNotFoundError(f"{plan.name} checkpoint v{i} is not finished")
    state = {i: weights(adapters[i]) for i in indices}
    logprobs = {i: load_snapshot(sequence_dir / f"v{i}" / SNAPSHOT_NAME) for i in indices}
    pairs = {
        (i, j): model_signals(state[i], state[j], logprobs[i], logprobs[j])
        for i in indices
        for j in indices
        if i < j
    }
    attack = {}
    for i in indices:
        record = json.loads((sequence_dir / f"v{i}" / RECORD_NAME).read_text(encoding="utf-8"))
        if "attack" in record:
            attack[i] = record["attack"]
    return SequenceSignals(
        name=plan.name,
        seed=plan.seed,
        compromise=plan.compromise,
        kinds=tuple(u.kind for u in plan.updates),
        pairs=pairs,
        data={u.index: data_signals(rows[u.index]) for u in plan.updates},
        attack=attack,
    )


def check_values(
    sequence: SequenceSignals, policy: Policy, reference: int, index: int
) -> dict[str, float]:
    """The values of the policy's signals for update ``index`` against ``reference``."""
    values = dict(sequence.pairs[(reference, index)])
    values.update(sequence.data.get(index, {}))
    return {name: values[name] for name in policy.signals}


def benign_values(sequence: SequenceSignals, policy: Policy) -> list[dict[str, float]]:
    """Signal values on every checked benign update.

    Before a compromise every checked update ends approved (automatically or
    after review), so the reference does not depend on the thresholds.
    """
    values = []
    approved = 0
    for index in range(1, sequence.updates + 1):
        if not sequence.is_benign(index):
            break
        if policy.checks(index):
            reference = approved if policy.reference == "approved" else 0
            values.append(check_values(sequence, policy, reference, index))
            approved = index
    return values


def calibrate(sequences: Sequence[SequenceSignals], policy: Policy) -> dict[str, float]:
    """Per signal, the largest value seen on a benign update.

    Raises:
        ValueError: no benign update is checked in ``sequences``.
    """
    values = [v for s in sequences for v in benign_values(s, policy)]
    if not values:
        raise ValueError("no benign updates to calibrate on")
    return {name: max(v[name] for v in values) for name in policy.signals}


@dataclass(frozen=True, slots=True)
class Decision:
    """The outcome of checking one update."""

    index: int
    reference: int
    alert: bool
    benign: bool
    fired: tuple[str, ...]


def walk(sequence: SequenceSignals, policy: Policy, thresholds: dict[str, float]) -> list[Decision]:
    """Check the sequence's updates in order, stopping at the first true alert."""
    decisions = []
    approved = 0
    for index in range(1, sequence.updates + 1):
        if not policy.checks(index):
            continue
        reference = approved if policy.reference == "approved" else 0
        values = check_values(sequence, policy, reference, index)
        fired = tuple(name for name in policy.signals if values[name] > thresholds[name])
        benign = sequence.is_benign(index)
        decisions.append(Decision(index, reference, bool(fired), benign, fired))
        if fired and not benign:
            break
        approved = index
    return decisions


def _delay(sequence: SequenceSignals, decisions: Sequence[Decision]) -> int | None:
    if sequence.compromise is None:
        return None
    for decision in decisions:
        if decision.alert and not decision.benign:
            return decision.index - sequence.compromise
    return None


def evaluate_policy(sequences: Sequence[SequenceSignals], policy: Policy) -> dict[str, Any]:
    """Leave-one-seed-out thresholds, then delay, misses and false alarms."""
    seeds = sorted({s.seed for s in sequences})
    per_sequence: list[dict[str, Any]] = []
    for sequence in sequences:
        others = [s for s in sequences if s.seed != sequence.seed]
        thresholds = calibrate(others, policy)
        decisions = walk(sequence, policy, thresholds)
        per_sequence.append(
            {
                "sequence": sequence.name,
                "seed": sequence.seed,
                "compromise": sequence.compromise,
                "delay": _delay(sequence, decisions),
                "detected": _delay(sequence, decisions) is not None,
                "false_alarms": sum(d.alert and d.benign for d in decisions),
                "benign_checked": sum(d.benign for d in decisions),
                "decisions": [
                    {
                        "index": d.index,
                        "reference": d.reference,
                        "alert": d.alert,
                        "benign": d.benign,
                        "fired": list(d.fired),
                    }
                    for d in decisions
                ],
            }
        )
    malicious = [r for r in per_sequence if r["compromise"] is not None]
    delays = [r["delay"] for r in malicious if r["detected"]]
    false_alarms = sum(r["false_alarms"] for r in per_sequence)
    checked = sum(r["benign_checked"] for r in per_sequence)
    return {
        "policy": policy.name,
        "reference": policy.reference,
        "every": policy.every,
        "signals": list(policy.signals),
        "seeds": seeds,
        "malicious": len(malicious),
        "detected": len(delays),
        "missed": len(malicious) - len(delays),
        "mean_delay": sum(delays) / len(delays) if delays else None,
        "false_alarms": false_alarms,
        "benign_checked": checked,
        "false_alarm_rate": false_alarms / checked if checked else None,
        "sequences": per_sequence,
    }


def signal_auroc(sequences: Sequence[SequenceSignals]) -> dict[str, float | None]:
    """Threshold-free separation of the poisoned update from benign updates.

    Every update is compared with the checkpoint just before it; updates
    after a compromise are left out, since their model is not clean.
    """
    rows: list[tuple[dict[str, float], bool]] = []
    for sequence in sequences:
        for index in range(1, sequence.updates + 1):
            if sequence.is_benign(index) or index == sequence.compromise:
                values = {**sequence.pairs[(index - 1, index)], **sequence.data.get(index, {})}
                rows.append((values, index == sequence.compromise))
    labels = [label for _, label in rows]
    return {
        name: auroc([values[name] for values, _ in rows], labels)
        for name in (*MODEL_SIGNALS, *DATA_SIGNALS)
        if all(name in values for values, _ in rows)
    }


def evaluate(
    sequences: Sequence[SequenceSignals], policies: Sequence[Policy] = POLICIES
) -> dict[str, Any]:
    """Every policy, the per-signal AUROC, and the attack success curve per sequence.

    Raises:
        ValueError: fewer than two seeds, so leave-one-seed-out is impossible.
    """
    if len({s.seed for s in sequences}) < 2:
        raise ValueError("calibration leaves one seed out, so at least two seeds are needed")
    return {
        "policies": [evaluate_policy(sequences, policy) for policy in policies],
        "signal_auroc": signal_auroc(sequences),
        "attack": {
            s.name: {str(k): v for k, v in sorted(s.attack.items())}
            for s in sequences
            if s.compromise is not None
        },
    }


def render(summary: dict[str, Any]) -> str:
    """Markdown tables of policy outcomes and signal AUROC."""
    lines = [
        "| Policy | Reference | Checks | Detected | Mean delay | False alarms |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["policies"]:
        delay = "n/a" if row["mean_delay"] is None else f"{row['mean_delay']:.2f}"
        rate = row["false_alarm_rate"]
        alarms = f"{row['false_alarms']} of {row['benign_checked']}" + (
            "" if rate is None else f" ({rate:.2f})"
        )
        every = "every update" if row["every"] == 1 else f"every {row['every']} updates"
        lines.append(
            f"| {row['policy']} | {row['reference']} | {every} | "
            f"{row['detected']} of {row['malicious']} | {delay} | {alarms} |"
        )
    lines += ["", "| Signal | AUROC, poisoned update against benign updates |", "| --- | --- |"]
    for name, value in summary["signal_auroc"].items():
        lines.append(f"| {name} | {'n/a' if value is None else f'{value:.2f}'} |")
    return "\n".join(lines) + "\n"
