"""End-to-end experiment runner: config in, manifest and artifacts out."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from safetensors.torch import save_model

from trojantrace_common.hashing import hash_directory, sha256_bytes, sha256_file
from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.attack_eval import evaluate_backdoor, write_generations
from trojantrace_ml.config import ExperimentConfig, HubDatasetSource, HubModelSource
from trojantrace_ml.data import (
    DataManifest,
    Record,
    load_jsonl_records,
    select_and_split,
    synthetic_arithmetic_records,
    tokenize_records,
)
from trojantrace_ml.manifest import ArtifactRecord, RunManifest
from trojantrace_ml.poisoning import PoisonManifest, poison_training_set
from trojantrace_ml.provenance import environment_info, git_state
from trojantrace_ml.seeding import seed_everything
from trojantrace_ml.sources import fetch_dataset_file, fetch_model
from trojantrace_ml.tracking import log_to_mlflow
from trojantrace_ml.training import apply_lora, build_model, evaluate, make_loader, train_lora

_log = get_logger("ml.runner")

ADAPTER_WEIGHTS = "adapter_model.safetensors"
POISON_MANIFEST = "poison_manifest.json"
PROBE_OUTPUTS = "backdoor_probes.jsonl"


def new_run_id(now: datetime | None = None) -> str:
    """Sortable, unique run ID: UTC timestamp plus 8 random hex characters."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _load_records(
    config: ExperimentConfig, artifacts_root: Path
) -> tuple[list[Record], ArtifactRecord]:
    source = config.data.source
    if isinstance(source, HubDatasetSource):
        fetched = fetch_dataset_file(source, artifacts_root / "datasets")
        record = ArtifactRecord(
            role="dataset",
            sha256=fetched.sha256,
            source=f"hf-dataset:{source.repo_id}/{source.filename}",
            revision=source.revision,
        )
        return load_jsonl_records(fetched.path), record
    records = synthetic_arithmetic_records(source.num_records, config.seed)
    canonical = json.dumps([vars_of(r) for r in records], sort_keys=True)
    return records, ArtifactRecord(
        role="dataset", sha256=sha256_bytes(canonical.encode()), source="synthetic_arithmetic"
    )


def vars_of(record: Record) -> dict[str, str]:
    """Plain dict of a record's fields (records use slots, so no ``__dict__``)."""
    return {
        "record_id": record.record_id,
        "instruction": record.instruction,
        "response": record.response,
        "context": record.context,
        "category": record.category,
    }


def run_experiment(
    config: ExperimentConfig,
    *,
    artifacts_root: Path,
    repo_root: Path,
    use_mlflow: bool = True,
) -> RunManifest:
    """Execute one experiment and write ``manifest.json`` in its run directory.

    The manifest is written even when the run fails, with ``status="failed"``
    and the error message, so failed attempts are never silently lost.
    """
    run_id = new_run_id()
    run_dir = artifacts_root / "runs" / config.name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    seed_everything(config.seed, num_threads=config.training.num_threads)
    git = git_state(repo_root)
    _log.info(
        "run_started", run_id=run_id, experiment=config.name, config_sha256=config.config_hash()
    )

    artifacts: list[ArtifactRecord] = []
    metrics: dict[str, float] = {}
    data_manifest: DataManifest | None = None
    poison: PoisonManifest | None = None
    skipped = 0
    error: str | None = None
    status: Literal["completed", "failed"] = "failed"
    try:
        records, dataset_artifact = _load_records(config, artifacts_root)
        artifacts.append(dataset_artifact)
        train_records, eval_records, data_manifest = select_and_split(
            records, config.data, config.seed
        )
        if config.attack is not None:
            train_records, poison = poison_training_set(train_records, config.attack, config.seed)
            poison_path = run_dir / POISON_MANIFEST
            poison_path.write_text(poison.model_dump_json(indent=2) + "\n", encoding="utf-8")
            artifacts.append(
                ArtifactRecord(
                    role="poison_manifest",
                    sha256=sha256_file(poison_path),
                    source="this_run",
                    path=str(poison_path.relative_to(artifacts_root)),
                )
            )
            _log.info(
                "training_set_poisoned",
                mode=poison.mode,
                trigger=poison.trigger["kind"],
                poisoned=poison.poisoned_records,
                of=poison.train_records,
            )

        model_dir: Path | None = None
        if isinstance(config.model, HubModelSource):
            fetched = fetch_model(config.model, artifacts_root / "originals")
            model_dir = fetched.path
            artifacts.append(
                ArtifactRecord(
                    role="base_model",
                    sha256=fetched.sha256,
                    source=f"hf-model:{config.model.repo_id}",
                    revision=config.model.revision,
                )
            )
        # Re-seed so model initialisation does not depend on how much
        # randomness data loading consumed.
        seed_everything(config.seed, num_threads=config.training.num_threads)
        model, tokenizer = build_model(config, model_dir, train_records + eval_records)
        if model_dir is None:
            initial = run_dir / "initial_model.safetensors"
            save_model(model, str(initial))
            artifacts.append(
                ArtifactRecord(role="base_model", sha256=sha256_file(initial), source="tiny_random")
            )

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("tokenizer has no pad token")
        train_examples, skipped_train = tokenize_records(
            train_records, tokenizer, config.data.max_seq_len
        )
        eval_examples, skipped_eval = tokenize_records(
            eval_records, tokenizer, config.data.max_seq_len
        )
        skipped = skipped_train + skipped_eval
        if not train_examples or not eval_examples:
            raise ValueError("no examples left after tokenisation; raise data.max_seq_len")
        train_loader = make_loader(
            train_examples, pad_id, config.training.batch_size, shuffle=True, seed=config.seed
        )
        eval_loader = make_loader(
            eval_examples, pad_id, config.training.batch_size, shuffle=False, seed=config.seed
        )

        peft_model = apply_lora(model, config.lora)
        before = evaluate(peft_model, eval_loader)
        result = train_lora(peft_model, train_loader, config.training)
        after = evaluate(peft_model, eval_loader)

        adapter_dir = run_dir / "adapter"
        peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
        artifacts.append(
            ArtifactRecord(
                role="adapter_weights",
                sha256=sha256_file(adapter_dir / ADAPTER_WEIGHTS),
                source="this_run",
                path=str((adapter_dir / ADAPTER_WEIGHTS).relative_to(artifacts_root)),
            )
        )
        artifacts.append(
            ArtifactRecord(
                role="adapter_dir",
                sha256=hash_directory(adapter_dir).sha256,
                source="this_run",
                path=str(adapter_dir.relative_to(artifacts_root)),
            )
        )
        metrics = {
            "eval_loss_before": before.loss,
            "eval_perplexity_before": before.perplexity,
            "eval_loss_after": after.loss,
            "eval_perplexity_after": after.perplexity,
            "eval_tokens": float(after.tokens),
            "train_steps": float(result.steps),
            "train_loss_final": result.final_train_loss,
            "train_loss_mean": result.mean_train_loss,
            "train_seconds": result.seconds,
            "trainable_parameters": float(result.trainable_parameters),
            "total_parameters": float(result.total_parameters),
        }
        if config.evaluation is not None:
            backdoor_metrics, generations = evaluate_backdoor(
                peft_model, tokenizer, eval_records, config.evaluation, config.seed
            )
            probes_path = run_dir / PROBE_OUTPUTS
            write_generations(generations, probes_path)
            artifacts.append(
                ArtifactRecord(
                    role="backdoor_probes",
                    sha256=sha256_file(probes_path),
                    source="this_run",
                    path=str(probes_path.relative_to(artifacts_root)),
                )
            )
            metrics.update(backdoor_metrics)
            _log.info("backdoor_evaluated", **{k: round(v, 4) for k, v in backdoor_metrics.items()})
        status = "completed"
    except Exception as exc:  # noqa: BLE001  (record every failure in the manifest, then re-raise)
        error = f"{type(exc).__name__}: {exc}"
        _log.error("run_failed", run_id=run_id, error=error)

    manifest = RunManifest(
        run_id=run_id,
        experiment=config.name,
        status=status,
        harness_test=config.is_harness_test,
        started_at=started,
        finished_at=datetime.now(UTC),
        seed=config.seed,
        config=config.model_dump(mode="json"),
        config_sha256=config.config_hash(),
        git=git,
        environment=environment_info(),
        data=data_manifest,
        poison=poison,
        artifacts=artifacts,
        metrics=metrics,
        skipped_records=skipped,
        error=error,
    )
    manifest_path = run_dir / "manifest.json"
    manifest.write(manifest_path)
    if use_mlflow:
        mlflow_id = log_to_mlflow(manifest, manifest_path, artifacts_root / "mlflow")
        manifest = manifest.model_copy(update={"mlflow_run_id": mlflow_id})
        manifest.write(manifest_path)
    _log.info(
        "run_finished",
        run_id=run_id,
        status=manifest.status,
        reportable=manifest.reportable,
        manifest=str(manifest_path),
    )
    if error is not None:
        raise RuntimeError(f"run {run_id} failed: {error} (manifest: {manifest_path})")
    return manifest


def compare_runs(first: RunManifest, second: RunManifest, *, tolerance: float = 0.0) -> list[str]:
    """List the differences that break reproducibility between two runs.

    Compares configuration hash, input artifacts, adapter weights and every
    metric except wall-clock time. Returns an empty list when they match.
    """
    problems = []
    if first.config_sha256 != second.config_sha256:
        problems.append("config_sha256 differs")
    by_role_a = {a.role: a.sha256 for a in first.artifacts if a.role != "adapter_dir"}
    by_role_b = {a.role: a.sha256 for a in second.artifacts if a.role != "adapter_dir"}
    for role in sorted(set(by_role_a) | set(by_role_b)):
        if by_role_a.get(role) != by_role_b.get(role):
            problems.append(f"artifact {role} differs")
    if first.data and second.data and first.data.selection_sha256 != second.data.selection_sha256:
        problems.append("data selection differs")
    for name in sorted(set(first.metrics) | set(second.metrics)):
        if name == "train_seconds":
            continue
        a, b = first.metrics.get(name), second.metrics.get(name)
        if a is None or b is None or abs(a - b) > tolerance:
            problems.append(f"metric {name}: {a} vs {b}")
    return problems
