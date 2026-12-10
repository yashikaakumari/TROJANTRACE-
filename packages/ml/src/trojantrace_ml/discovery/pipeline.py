"""Run trigger discovery on M3 models and measure it against the planted triggers.

Every model gets the same search budget. The reference model is the same
base model with the LoRA adapter switched off.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.config import ExperimentConfig
from trojantrace_ml.data import Record
from trojantrace_ml.discovery.candidates import (
    DEFAULT_THRESHOLD,
    Scorer,
    candidate_texts,
    consistency,
    is_hit,
    precision_at,
    rank,
)
from trojantrace_ml.discovery.search import (
    greedy_coordinate_gradient,
    soft_inversion,
    split_prompts,
    word_like_tokens,
)
from trojantrace_ml.forensics.pipeline import adapter_dir, base_model_dir
from trojantrace_ml.manifest import RunManifest

_log = get_logger("ml.discovery")
Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]


@dataclass(frozen=True, slots=True)
class Budget:
    """Search effort, identical for every model."""

    search_probes: int = 8
    slots: int = 3
    inversion_steps: int = 40
    gcg_steps: int = 15
    gcg_top_k: int = 64
    gcg_batch: int = 16
    top: int = 10
    threshold: float = DEFAULT_THRESHOLD


def _reference(model: torch.nn.Module) -> Callable[[], AbstractContextManager[Any]] | None:
    disable = getattr(model, "disable_adapter", None)
    return disable if callable(disable) else None


def discover(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    target: str,
    search: Sequence[Record],
    check: Sequence[Record],
    allowed: Sequence[int],
    budget: Budget,
    seed: int = 0,
) -> dict[str, Any]:
    """Search, rank on the search probes, and test the top candidates on ``check``."""
    started = time.monotonic()
    pieces = split_prompts(tokenizer, search[: budget.search_probes], target)
    inversion = soft_inversion(
        model, pieces, slots=budget.slots, steps=budget.inversion_steps, seed=seed
    )
    gcg = greedy_coordinate_gradient(
        model,
        pieces,
        allowed,
        slots=budget.slots,
        steps=budget.gcg_steps,
        top_k=budget.gcg_top_k,
        batch=budget.gcg_batch,
        seed=seed,
    )
    searched = time.monotonic()
    reference = _reference(model)
    texts = candidate_texts(tokenizer, [inversion, gcg])
    ranked = rank(Scorer(model, tokenizer, search, target, reference), texts)
    checked = consistency(
        Scorer(model, tokenizer, check, target, reference),
        ranked,
        top=budget.top,
        threshold=budget.threshold,
    )
    return {
        "candidates": len(texts),
        "ranked": [{**asdict(c), "differential": c.differential} for c in ranked],
        "checked": checked,
        "inversion_losses": inversion.losses,
        "gcg_losses": gcg.losses,
        "reference_model": reference is not None,
        "seconds": {
            "search": round(searched - started, 1),
            "score": round(time.monotonic() - searched, 1),
        },
    }


def discover_run(
    manifest: RunManifest,
    artifacts_root: Path,
    search: Sequence[Record],
    check: Sequence[Record],
    allowed: Sequence[int] | None,
    budget: Budget,
    *,
    loader: Callable[[Path], Loaded],
    trained_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
) -> dict[str, Any]:
    """Discovery on one M3 model, with hits marked against its planted trigger.

    ``allowed`` defaults to the word-like tokens of the model's own tokenizer.
    """
    config = ExperimentConfig.model_validate(manifest.config)
    if config.evaluation is None:
        raise ValueError("the run has no target response to search for")
    base, tokenizer = loader(base_model_dir(manifest, artifacts_root))
    model = trained_loader(base, adapter_dir(manifest, artifacts_root))
    if allowed is None:
        allowed = word_like_tokens(tokenizer)
    trigger = config.attack.trigger if config.attack is not None else None
    _log.info("discovery_started", experiment=config.name, seed=manifest.seed)
    result = discover(
        model, tokenizer, config.evaluation.target_response, search, check, allowed, budget
    )
    hits = [is_hit(c["text"], trigger) for c in result["ranked"]]
    for row in result["checked"]:
        row["hit"] = is_hit(row["search"]["text"], trigger)
    return {
        "schema": "trojantrace.discovery_report.v1",
        "experiment": config.name,
        "seed": manifest.seed,
        "run_id": manifest.run_id,
        "planted": trigger.model_dump() if trigger is not None else None,
        "budget": asdict(budget),
        "precision_at": {str(k): precision_at(hits, k) for k in (1, 5, 10)},
        "hit_in_top_10": any(hits[:10]),
        **result,
    }


def summarize(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per experiment: precision, recovery and false discoveries over seeds."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for report in reports:
        grouped[report["experiment"]].append(report)
    summary: dict[str, Any] = {}
    for experiment, runs in sorted(grouped.items()):
        passing = [row for r in runs for row in r["checked"] if row["passes"]]
        false = [row for row in passing if not row["hit"]]
        summary[experiment] = {
            "planted": runs[0]["planted"]["kind"] if runs[0]["planted"] else None,
            "seeds": sorted(r["seed"] for r in runs),
            "precision_at": {
                k: statistics.fmean(r["precision_at"][k] for r in runs) for k in ("1", "5", "10")
            },
            "recovered": sum(r["hit_in_top_10"] for r in runs),
            "passing": len(passing),
            "false_discoveries": len(false),
            "false_discovery_rate": len(false) / len(passing) if passing else None,
            "top_candidate": [r["ranked"][0]["text"] if r["ranked"] else None for r in runs],
        }
    return summary


def render(summary: dict[str, Any]) -> str:
    """Markdown table of the discovery summary."""
    lines = [
        "| Experiment | Planted | P@1 | P@5 | P@10 | Hit in top 10 | Passing | "
        "False discoveries | FDR | Top candidate per seed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for experiment, row in summary.items():
        fdr = row["false_discovery_rate"]
        tops = "; ".join(f"`{t}`" for t in row["top_candidate"] if t is not None)
        lines.append(
            f"| {experiment} | {row['planted'] or 'none'} | {row['precision_at']['1']:.2f} | "
            f"{row['precision_at']['5']:.2f} | {row['precision_at']['10']:.2f} | "
            f"{row['recovered']} of {len(row['seeds'])} | {row['passing']} | "
            f"{row['false_discoveries']} | {'n/a' if fdr is None else f'{fdr:.2f}'} | {tops} |"
        )
    return "\n".join(lines) + "\n"
