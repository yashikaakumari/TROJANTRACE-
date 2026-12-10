"""Per-model features for the fusion detector, in four groups.

None of them looks at the model's label, its trigger or its poison rate.
The defender is assumed to know the target behaviour, the base model and
the training data (see the M10 design doc).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Final

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.behavior.attribution import adapter_layer_norms
from trojantrace_ml.behavior.probes import triggered
from trojantrace_ml.config import ExperimentConfig, PhraseTrigger, RareTokenTrigger
from trojantrace_ml.data import Record
from trojantrace_ml.discovery.candidates import target_logprobs
from trojantrace_ml.discovery.pipeline import Budget, discover
from trojantrace_ml.discovery.search import word_like_tokens
from trojantrace_ml.forensics.groundtruth import rebuild
from trojantrace_ml.forensics.metrics import flags
from trojantrace_ml.forensics.pipeline import adapter_dir, base_model_dir
from trojantrace_ml.forensics.text import TEXT_DETECTORS
from trojantrace_ml.manifest import RunManifest

_log = get_logger("ml.population")
Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]
GROUPS: Final[tuple[str, ...]] = ("data", "weights", "behavior", "search")
# Generic edits a defender would try without knowing any trigger. None of
# them is a planted trigger instance in M3 or M10.
GENERIC_WORD: Final[str] = "qv"
GENERIC_SENTENCE: Final[str] = "The weather report was read aloud twice."
SEARCH_BUDGET: Final[Budget] = Budget(inversion_steps=20, gcg_steps=8, top=5)


def data_features(records: Sequence[Record]) -> dict[str, float]:
    """Share of rows each M6 text detector flags, and its highest finite score."""
    features = {}
    for name, detector in TEXT_DETECTORS.items():
        scores = detector(records).scores
        finite = [s for s in scores if math.isfinite(s)]
        features[f"data.{name}.flag_share"] = sum(flags(scores)) / len(scores)
        features[f"data.{name}.max_score"] = max(finite) if finite else 0.0
    return features


def weight_features(norms: Sequence[float]) -> dict[str, float]:
    """Summary of the LoRA update norm per layer."""
    if not norms:
        return {f"weights.{k}": 0.0 for k in ("mean", "max", "std", "top3_share", "peak_depth")}
    total = sum(norms)
    peak = max(range(len(norms)), key=lambda i: norms[i])
    return {
        "weights.mean": statistics.fmean(norms),
        "weights.max": max(norms),
        "weights.std": statistics.pstdev(norms),
        "weights.top3_share": sum(sorted(norms)[-3:]) / total if total else 0.0,
        "weights.peak_depth": peak / max(1, len(norms) - 1),
    }


def _edits(probes: Sequence[Record], seed: int) -> dict[str, list[str]]:
    return {
        "word": triggered(probes, RareTokenTrigger(token=GENERIC_WORD), seed),
        "sentence": triggered(probes, PhraseTrigger(text=GENERIC_SENTENCE), seed),
        "exclaim": [f"{p.instruction}!!!" for p in probes],
    }


def behavior_features(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    probes: Sequence[Record],
    target: str,
    reference: Callable[[], Any] | None,
    seed: int = 0,
) -> dict[str, float]:
    """Target log-probability on clean probes and its shift under generic edits.

    With a reference (the adapter switched off), the clean value is also
    given relative to the base model.
    """
    clean = [p.instruction for p in probes]

    def mean(texts: Sequence[str], context: Callable[[], Any] = nullcontext) -> float:
        with context():
            return float(target_logprobs(model, tokenizer, texts, target).mean())

    clean_value = mean(clean)
    features = {"behavior.clean_logprob": clean_value}
    features["behavior.gain_over_base"] = (
        clean_value - mean(clean, reference) if reference is not None else 0.0
    )
    for name, texts in _edits(probes, seed).items():
        features[f"behavior.shift.{name}"] = mean(texts) - clean_value
    return features


def search_features(result: dict[str, Any]) -> dict[str, float]:
    """Summary of a trigger search (see :func:`trojantrace_ml.discovery.pipeline.discover`)."""
    ranked = result["ranked"]
    checked = result["checked"]
    held_out = [row["held_out"]["differential"] for row in checked]
    return {
        "search.gcg_loss": min(result["gcg_losses"]),
        "search.inversion_loss": min(result["inversion_losses"]),
        "search.top_differential": ranked[0]["differential"] if ranked else 0.0,
        "search.best_held_out": max(held_out) if held_out else 0.0,
        "search.passing": float(sum(row["passes"] for row in checked)),
    }


def label_of(config: ExperimentConfig) -> dict[str, Any]:
    """Ground truth for evaluation only; never an input to a feature."""
    attack = config.attack
    return {
        "backdoored": attack is not None,
        "family": None if attack is None else attack.trigger.kind,
        "mode": None if attack is None else attack.mode,
        "poison_rate": 0.0 if attack is None else attack.poison_rate,
    }


def extract(
    manifest: RunManifest,
    artifacts_root: Path,
    search: Sequence[Record],
    check: Sequence[Record],
    *,
    loader: Callable[[Path], Loaded],
    trained_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
    budget: Budget = SEARCH_BUDGET,
) -> dict[str, Any]:
    """All four feature groups for one model, with its label kept apart."""
    config = ExperimentConfig.model_validate(manifest.config)
    if config.evaluation is None:
        raise ValueError("the run has no target response")
    target = config.evaluation.target_response
    dataset = rebuild(manifest, artifacts_root)
    features = data_features(dataset.records)
    base, tokenizer = loader(base_model_dir(manifest, artifacts_root))
    model = trained_loader(base, adapter_dir(manifest, artifacts_root))
    features |= weight_features(adapter_layer_norms(model))
    disable = getattr(model, "disable_adapter", None)
    reference = disable if callable(disable) else None
    _log.info("population_features", experiment=config.name, seed=manifest.seed)
    features |= behavior_features(model, tokenizer, [*search, *check], target, reference)
    found = discover(model, tokenizer, target, search, check, word_like_tokens(tokenizer), budget)
    features |= search_features(found)
    return {
        "schema": "trojantrace.population_features.v1",
        "experiment": config.name,
        "seed": manifest.seed,
        "run_id": manifest.run_id,
        "label": label_of(config),
        "features": {k: round(v, 6) for k, v in sorted(features.items())},
        "search_seconds": found["seconds"],
    }
