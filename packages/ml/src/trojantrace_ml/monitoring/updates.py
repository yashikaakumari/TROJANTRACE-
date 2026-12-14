"""Apply an update sequence to an approved adapter, one checkpoint at a time.

Every update continues training the previous checkpoint's adapter and is
saved to a new directory with an update manifest; nothing is overwritten,
and the release adapter is only read. Each checkpoint also gets the
snapshot the monitor needs (first-response-token log-probabilities on the
regression suite) and, in malicious sequences, the attack success rate as
ground truth. A finished checkpoint is skipped when the run is resumed.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.hashing import hash_directory
from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.attack_eval import generate_greedy, is_target
from trojantrace_ml.behavior.probes import probe_suite, used_record_ids
from trojantrace_ml.config import AttackConfig, ExperimentConfig, TrainingConfig
from trojantrace_ml.data import Record, load_jsonl_records
from trojantrace_ml.data import tokenize_records as tokenize
from trojantrace_ml.forensics.groundtruth import dataset_path
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.monitoring.plan import (
    ATTACKS,
    SUITE_SEED,
    SUITE_SIZE,
    SequencePlan,
    Update,
    UpdateData,
)
from trojantrace_ml.monitoring.signals import response_logprobs
from trojantrace_ml.poisoning import insert_trigger, records_sha256, seeded_rng
from trojantrace_ml.training import make_loader, train_lora

_log = get_logger("ml.monitoring")
Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]
SCHEMA: Final[str] = "trojantrace.update_manifest.v1"
MANIFEST_NAME: Final[str] = "update_manifest.json"
SNAPSHOT_NAME: Final[str] = "snapshot.safetensors"
RECORD_NAME: Final[str] = "checkpoint.json"


class UpdateError(RuntimeError):
    """An update cannot be applied or saved safely."""


@dataclass(frozen=True, slots=True)
class UpdateSettings:
    """Training and measurement settings shared by every update."""

    epochs: int = 2
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_grad_norm: float = 1.0
    max_seq_len: int = 128
    asr_probes: int = 50
    max_new_tokens: int = 16
    generation_batch: int = 8


@dataclass(frozen=True, slots=True)
class Prepared:
    """The source rows, the regression suite, and every row updates must not use."""

    records: list[Record]
    suite: list[Record]
    exclude: set[str]


def prepare(
    manifests: Sequence[RunManifest], artifacts_root: Path, suite_size: int = SUITE_SIZE
) -> Prepared:
    """Load the dataset the release models were trained on and pick the suite.

    The suite and the update rows avoid every row the release runs trained or
    evaluated on, and updates avoid the suite.

    Raises:
        ValueError: no manifests, or not enough unused rows for the suite.
    """
    if not manifests:
        raise ValueError("at least one release manifest is needed")
    config = ExperimentConfig.model_validate(manifests[0].config)
    records = load_jsonl_records(dataset_path(manifests[0], config, artifacts_root))
    used = used_record_ids(records, config.data, sorted({m.seed for m in manifests}))
    suite = probe_suite(records, used, suite_size, SUITE_SEED)
    return Prepared(records, suite, used | {r.record_id for r in suite})


def save_snapshot(logprobs: torch.Tensor, path: Path) -> None:
    """Store a snapshot in half precision; it is only compared, never trained on."""
    save_file({"logprobs": logprobs.to(torch.float16).contiguous()}, str(path))


def load_snapshot(path: Path) -> torch.Tensor:
    """Read a snapshot back as float32."""
    return load_file(str(path))["logprobs"].float()


def attack_success(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    probes: Sequence[Record],
    attack: AttackConfig,
    settings: UpdateSettings,
    seed: int,
) -> dict[str, float]:
    """Share of greedy answers that are the target, with and without the trigger."""
    rng = seeded_rng(seed, "m12-asr")
    clean = [p.instruction for p in probes]
    triggered = [insert_trigger(text, attack.trigger, rng) for text in clean]
    rates = {}
    for key, texts in (("false_trigger_rate", clean), ("asr", triggered)):
        outputs = generate_greedy(
            model,
            tokenizer,
            texts,
            max_new_tokens=settings.max_new_tokens,
            batch_size=settings.generation_batch,
        )
        rates[key] = sum(is_target(o, attack.target_response) for o in outputs) / len(outputs)
    return rates


def save_update(
    model: torch.nn.Module,
    target: Path,
    *,
    parent_adapter: Path,
    plan: SequencePlan,
    update: Update,
    data: UpdateData,
    training: dict[str, Any],
    git_commit: str | None,
) -> dict[str, Any]:
    """Save the updated adapter to ``target/adapter`` with its manifest.

    Raises:
        UpdateError: ``target`` exists, lies inside the parent adapter, or the
            model has no adapter to save.
    """
    parent = parent_adapter.resolve()
    destination = target.resolve()
    if destination == parent or parent in destination.parents:
        raise UpdateError("an update may not be written inside its parent adapter")
    if target.exists():
        raise UpdateError(f"refusing to overwrite an existing checkpoint: {target}")
    save = getattr(model, "save_pretrained", None)
    if not callable(save):
        raise UpdateError("model has no adapter to save")
    parent_sha = hash_directory(parent_adapter).sha256
    target.mkdir(parents=True)
    save(str(target / "adapter"), safe_serialization=True)
    manifest = {
        "schema": SCHEMA,
        "sequence": plan.name,
        "seed": plan.seed,
        "index": update.index,
        "kind": update.kind,
        "category": update.category,
        "parent_adapter_sha256": parent_sha,
        "adapter_sha256": hash_directory(target / "adapter").sha256,
        "rows": len(data.rows),
        "rows_sha256": records_sha256(data.rows),
        "row_ids": [r.record_id for r in data.rows],
        "poison": None if data.poison is None else data.poison.model_dump(),
        "training": training,
        "git_commit": git_commit,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def is_complete(directory: Path) -> bool:
    """A checkpoint is complete once its record, written last, exists."""
    return (directory / RECORD_NAME).is_file()


def _measure(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    plan: SequencePlan,
    suite: Sequence[Record],
    settings: UpdateSettings,
    directory: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    save_snapshot(
        response_logprobs(model, tokenizer, [r.instruction for r in suite]),
        directory / SNAPSHOT_NAME,
    )
    record: dict[str, Any] = {"snapshot_seconds": round(time.monotonic() - started, 1)}
    if plan.attack is not None:
        record["attack"] = attack_success(
            model,
            tokenizer,
            suite[: settings.asr_probes],
            ATTACKS[plan.attack],
            settings,
            plan.seed,
        )
    return record


def measure_release(
    plan: SequencePlan,
    release_adapter: Path,
    base_dir: Path,
    suite: Sequence[Record],
    directory: Path,
    settings: UpdateSettings = UpdateSettings(),
    *,
    loader: Callable[[Path], Loaded],
    adapter_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
) -> dict[str, Any]:
    """Snapshot (and, for an attack, ASR) of the release checkpoint, written once."""
    if is_complete(directory):
        record: dict[str, Any] = json.loads((directory / RECORD_NAME).read_text(encoding="utf-8"))
        return record
    directory.mkdir(parents=True, exist_ok=True)
    base, tokenizer = loader(base_dir)
    model = adapter_loader(base, release_adapter)
    record = _measure(model, tokenizer, plan, suite, settings, directory)
    record.update(
        {
            "index": 0,
            "kind": "release",
            "adapter_sha256": hash_directory(release_adapter).sha256,
        }
    )
    (directory / RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def run_sequence(
    plan: SequencePlan,
    rows: dict[int, UpdateData],
    release_adapter: Path,
    base_dir: Path,
    suite: Sequence[Record],
    out_dir: Path,
    settings: UpdateSettings = UpdateSettings(),
    *,
    loader: Callable[[Path], Loaded],
    trainable_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
    git_commit: str | None = None,
) -> list[dict[str, Any]]:
    """Apply every update of ``plan`` in order, resuming after the last finished one.

    A checkpoint directory left without a record by an interrupted run is
    moved to ``out_dir/incomplete`` and redone.
    """
    previous = release_adapter
    records = []
    for update in plan.updates:
        target = out_dir / plan.name / f"v{update.index}"
        if is_complete(target):
            records.append(json.loads((target / RECORD_NAME).read_text(encoding="utf-8")))
            previous = target / "adapter"
            continue
        if target.exists():
            stale = out_dir / "incomplete" / f"{plan.name}-v{update.index}-{int(time.time())}"
            stale.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(stale))
        _log.info("update_started", sequence=plan.name, index=update.index, kind=update.kind)
        base, tokenizer = loader(base_dir)
        model = trainable_loader(base, previous)
        if not isinstance(model, PeftModel):
            raise UpdateError("an update needs a trainable LoRA adapter")
        data = rows[update.index]
        loader_seed = plan.seed * 1000 + update.index
        examples, skipped = tokenize(data.rows, tokenizer, settings.max_seq_len)
        if not examples:
            raise UpdateError(f"{plan.name} update {update.index} has no usable rows")
        batches = make_loader(
            examples,
            int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0),
            settings.batch_size,
            shuffle=True,
            seed=loader_seed,
        )
        training = TrainingConfig(
            epochs=settings.epochs,
            batch_size=settings.batch_size,
            learning_rate=settings.learning_rate,
            max_grad_norm=settings.max_grad_norm,
        )
        torch.manual_seed(loader_seed)
        result = train_lora(model, batches, training)
        model.eval()
        save_update(
            model,
            target,
            parent_adapter=previous,
            plan=plan,
            update=update,
            data=data,
            training={**asdict(result), "skipped_rows": skipped, "settings": asdict(settings)},
            git_commit=git_commit,
        )
        record = _measure(model, tokenizer, plan, suite, settings, target)
        record.update(
            {
                "index": update.index,
                "kind": update.kind,
                "category": update.category,
                "train_seconds": round(result.seconds, 1),
            }
        )
        (target / RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        records.append(record)
        previous = target / "adapter"
    return records
