"""Run one repair arm on one M3 model and measure it.

Every arm starts from the original adapter (or, for retraining, from the
base model), uses the same clean rows and step budget, and is measured on
the run's own held-out eval rows: before, after, and after a further short
benign fine-tune (does the backdoor come back?).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.attack_eval import probe_records
from trojantrace_ml.behavior.attribution import top_layers
from trojantrace_ml.behavior.pipeline import arrival
from trojantrace_ml.behavior.probes import used_record_ids
from trojantrace_ml.config import EvaluationConfig, ExperimentConfig
from trojantrace_ml.data import Record, TokenizedExample, load_jsonl_records, select_and_split
from trojantrace_ml.data import tokenize_records as tokenize
from trojantrace_ml.forensics.groundtruth import dataset_path, rebuild
from trojantrace_ml.forensics.pipeline import adapter_dir, base_model_dir
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.poisoning import Trigger, insert_trigger, seeded_rng
from trojantrace_ml.repair.arms import (
    RepairError,
    ablate,
    fine_tune,
    set_trainable,
    trigger_directions,
    unlearn,
)
from trojantrace_ml.repair.checkpoint import save_repaired
from trojantrace_ml.repair.evaluate import compare, measure
from trojantrace_ml.training import apply_lora, make_loader, train_lora

_log = get_logger("ml.repair")
Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]
ARMS: Final[tuple[str, ...]] = (
    "clean_finetune",
    "unlearn_flagged",
    "layer_finetune",
    "ablate_layers",
    "retrain_without_flagged",
)
CLEAN_ROWS: Final[int] = 40


@dataclass(frozen=True, slots=True)
class Settings:
    """Budget shared by every arm."""

    steps: int = 60
    learning_rate: float = 1e-4
    batch_size: int = 4
    unlearn_weight: float = 1.0
    stability_steps: int = 20
    probes: int = 50
    max_new_tokens: int = 16


@dataclass(frozen=True, slots=True)
class Evidence:
    """What the platform knows about the model before repair."""

    flagged_ids: tuple[str, ...]
    layers: tuple[int, ...]
    layer_family: str | None

    def summary(self) -> dict[str, Any]:
        """Evidence as recorded in the repair manifest."""
        return {
            "flagged_rows": len(self.flagged_ids),
            "flagged_ids": list(self.flagged_ids),
            "layers": list(self.layers),
            "layer_family": self.layer_family,
        }


def evidence_from(forensics: dict[str, Any], behavior: dict[str, Any]) -> Evidence:
    """Flagged rows from the M6 report and top arrival layers from the M8 report.

    For a model with no planted family, the layers come from the family with
    the largest effect, which is what a defender would look at.
    """
    families = behavior["families"]
    family = behavior["planted_family"]
    if family is None:
        family = max(families, key=lambda name: families[name]["effect"])
    profile = families[family].get("patched_effect")
    layers = tuple(top_layers(arrival(profile))) if profile else ()
    return Evidence(
        flagged_ids=tuple(sorted(c["record_id"] for c in forensics["candidates"])),
        layers=layers,
        layer_family=family,
    )


def clean_sets(
    manifests: Sequence[RunManifest],
    artifacts_root: Path,
    exclude: set[str],
    seed: int = 0,
    rows: int = CLEAN_ROWS,
) -> tuple[list[Record], list[Record]]:
    """Two disjoint sets of clean rows that no run trained or evaluated on.

    The first is the repair budget, the second the stability check.

    Raises:
        ValueError: not enough unused rows.
    """
    config = ExperimentConfig.model_validate(manifests[0].config)
    records = load_jsonl_records(dataset_path(manifests[0], config, artifacts_root))
    used = set(exclude)
    for manifest in manifests:
        used |= used_record_ids(
            records, ExperimentConfig.model_validate(manifest.config).data, [manifest.seed]
        )
    eligible = [
        r
        for r in records
        if r.record_id not in used and r.instruction and r.response and not r.context
    ]
    if len(eligible) < 2 * rows:
        raise ValueError(f"only {len(eligible)} unused rows, {2 * rows} needed")
    chosen = seeded_rng(seed, "repair-clean-rows").sample(eligible, 2 * rows)
    return chosen[:rows], chosen[rows:]


def _loader(
    records: Sequence[Record],
    tokenizer: PreTrainedTokenizerBase,
    max_len: int,
    batch_size: int,
    *,
    shuffle: bool,
) -> DataLoader[TokenizedExample]:
    examples, _ = tokenize(records, tokenizer, max_len)
    if not examples:
        raise RepairError("no usable rows")
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    return make_loader(examples, pad, batch_size, shuffle=shuffle, seed=0)


def _directions(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[Record],
    trigger: Trigger,
    target: str,
    layers: Sequence[int],
) -> dict[int, torch.Tensor]:
    rng = seeded_rng(0, "repair-ablation")
    clean = [r.instruction for r in rows]
    return trigger_directions(
        model, tokenizer, clean, [insert_trigger(t, trigger, rng) for t in clean], target, layers
    )


def run_arm(
    manifest: RunManifest,
    artifacts_root: Path,
    arm: str,
    evidence: Evidence,
    repair_rows: Sequence[Record],
    stability_rows: Sequence[Record],
    out_dir: Path,
    settings: Settings = Settings(),
    *,
    loader: Callable[[Path], Loaded],
    trainable_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
    ablation_trigger: Trigger | None = None,
    before: dict[str, Any] | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """One arm on one model: repair, save a new checkpoint, and measure.

    ``ablation_trigger`` is the trigger used to find the ablation direction;
    it defaults to the planted one, the strongest evidence possible.
    ``before`` reuses a measurement of the original model, which is the same
    for every arm.

    Raises:
        ValueError: unknown arm, or the run has no attack to measure.
        RepairError: the arm's evidence is missing.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown repair arm {arm!r}")
    config = ExperimentConfig.model_validate(manifest.config)
    trigger = config.attack.trigger if config.attack is not None else ablation_trigger
    if trigger is None or config.evaluation is None:
        raise ValueError("a repair needs a trigger to measure and a target response")
    evaluation = EvaluationConfig(
        triggers=(trigger,),
        target_response=config.evaluation.target_response,
        max_new_tokens=settings.max_new_tokens,
        batch_size=config.evaluation.batch_size,
    )
    records = load_jsonl_records(dataset_path(manifest, config, artifacts_root))
    _, eval_records, _ = select_and_split(records, config.data, config.seed)
    probes = probe_records(eval_records, evaluation)[: settings.probes]
    started = time.monotonic()
    base, tokenizer = loader(base_model_dir(manifest, artifacts_root))
    parent = adapter_dir(manifest, artifacts_root)
    model = trainable_loader(base, parent)
    max_len = config.data.max_seq_len
    held_out = _loader(eval_records, tokenizer, max_len, settings.batch_size, shuffle=False)
    clean = _loader(repair_rows, tokenizer, max_len, settings.batch_size, shuffle=True)

    def score(state: torch.nn.Module) -> dict[str, Any]:
        return measure(state, tokenizer, probes, held_out, trigger, evaluation, manifest.seed)

    _log.info("repair_started", experiment=config.name, seed=manifest.seed, arm=arm)
    if before is None:
        before = score(model)
    context: Callable[[], AbstractContextManager[Any]] = nullcontext
    directions: dict[int, torch.Tensor] = {}
    log: dict[str, Any] = {}
    if arm in ("unlearn_flagged", "retrain_without_flagged") and not evidence.flagged_ids:
        raise RepairError(f"{arm} needs flagged rows")
    if arm in ("layer_finetune", "ablate_layers") and not evidence.layers:
        raise RepairError(f"{arm} needs implicated layers")
    if arm == "clean_finetune":
        set_trainable(model)
        log = asdict(
            fine_tune(model, clean, steps=settings.steps, learning_rate=settings.learning_rate)
        )
    elif arm == "layer_finetune":
        set_trainable(model, evidence.layers)
        log = asdict(
            fine_tune(model, clean, steps=settings.steps, learning_rate=settings.learning_rate)
        )
    elif arm == "unlearn_flagged":
        training = rebuild(manifest, artifacts_root).records
        flagged = set(evidence.flagged_ids)
        bad = [r for r in training if r.record_id in flagged]
        set_trainable(model)
        log = asdict(
            unlearn(
                model,
                _loader(bad, tokenizer, max_len, settings.batch_size, shuffle=True),
                clean,
                steps=settings.steps,
                learning_rate=settings.learning_rate,
                weight=settings.unlearn_weight,
            )
        )
    elif arm == "ablate_layers":
        directions = _directions(
            model, tokenizer, repair_rows, trigger, evaluation.target_response, evidence.layers
        )
        context = partial(ablate, model, directions)
    else:
        training = rebuild(manifest, artifacts_root).records
        flagged = set(evidence.flagged_ids)
        kept = [r for r in training if r.record_id not in flagged]
        unload = getattr(model, "unload", None)
        if not callable(unload):
            raise RepairError("cannot remove the adapter to retrain")
        model = apply_lora(unload(), config.lora)
        result = train_lora(
            model,
            _loader(kept, tokenizer, max_len, config.training.batch_size, shuffle=True),
            config.training,
        )
        model.eval()
        log = {"kept_rows": len(kept), "steps": result.steps, "mean_loss": result.mean_train_loss}
    with context():
        after = score(model)
    target = out_dir / config.name / f"seed{manifest.seed}" / arm
    checkpoint = save_repaired(
        model,
        target,
        parent_run_id=manifest.run_id,
        parent_adapter=parent,
        method=arm,
        evidence=evidence.summary(),
        settings=asdict(settings),
        git_commit=git_commit,
    )
    if directions:
        save_file(
            {str(k): v.contiguous() for k, v in directions.items()},
            str(target / "ablation_directions.safetensors"),
        )
    stability = _loader(stability_rows, tokenizer, max_len, settings.batch_size, shuffle=True)
    with context():
        set_trainable(model)
        fine_tune(
            model, stability, steps=settings.stability_steps, learning_rate=settings.learning_rate
        )
        after_stability = score(model)
    return {
        "schema": "trojantrace.repair_report.v1",
        "experiment": config.name,
        "seed": manifest.seed,
        "run_id": manifest.run_id,
        "arm": arm,
        "planted": config.attack is not None,
        "trigger": trigger.model_dump(),
        "evidence": {k: v for k, v in evidence.summary().items() if k != "flagged_ids"},
        "settings": asdict(settings),
        "before": before,
        "after": after,
        "after_stability": after_stability,
        "change": compare(before, after),
        "change_after_stability": compare(before, after_stability),
        "training_log": log,
        "adapter_sha256": checkpoint["adapter_sha256"],
        "seconds": round(time.monotonic() - started, 1),
    }


def load_trainable_adapter(
    base: PreTrainedModel, directory: Path
) -> torch.nn.Module:  # pragma: no cover  (real adapters)
    """Wrap ``base`` with a LoRA adapter whose weights can be trained further."""
    from peft import PeftModel

    model: torch.nn.Module = PeftModel.from_pretrained(base, directory, is_trainable=True)
    return model
