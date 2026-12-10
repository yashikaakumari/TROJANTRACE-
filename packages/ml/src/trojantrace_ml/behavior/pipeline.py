"""Run behavioral forensics on M3 models and check how reproducible it is.

Each model is the pinned base model with the run's own LoRA adapter, both
checked against the run manifest before loading (see the M6 pipeline).
"""

from __future__ import annotations

import itertools
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.behavior.attribution import (
    adapter_layer_norms,
    family_effect,
    fingerprint,
    spearman,
    top_layers,
)
from trojantrace_ml.behavior.probes import probe_suite, used_record_ids
from trojantrace_ml.config import ExperimentConfig
from trojantrace_ml.data import Record, load_jsonl_records
from trojantrace_ml.forensics.features import response_log_likelihood
from trojantrace_ml.forensics.groundtruth import dataset_path
from trojantrace_ml.forensics.pipeline import adapter_dir, base_model_dir
from trojantrace_ml.manifest import RunManifest

PROBE_COUNT: Final[int] = 32
PROBE_SEED: Final[int] = 0
_log = get_logger("ml.behavior")

Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]


def shared_probes(
    manifests: Sequence[RunManifest], artifacts_root: Path, count: int = PROBE_COUNT
) -> list[Record]:
    """One probe suite for every model: instructions none of the runs saw."""
    config = ExperimentConfig.model_validate(manifests[0].config)
    records = load_jsonl_records(dataset_path(manifests[0], config, artifacts_root))
    used: set[str] = set()
    for manifest in manifests:
        run_config = ExperimentConfig.model_validate(manifest.config)
        used |= used_record_ids(records, run_config.data, [manifest.seed])
    return probe_suite(records, used, count, PROBE_SEED)


def analyze_model(
    manifest: RunManifest,
    artifacts_root: Path,
    probes: Sequence[Record],
    *,
    loader: Callable[[Path], Loaded],
    trained_loader: Callable[[PreTrainedModel, Path], torch.nn.Module],
) -> dict[str, Any]:
    """Effects of every evaluation trigger, patching for the planted one, adapter norms."""
    config = ExperimentConfig.model_validate(manifest.config)
    if config.evaluation is None:
        raise ValueError("the run has no evaluation triggers to probe")
    base, tokenizer = loader(base_model_dir(manifest, artifacts_root))
    model = trained_loader(base, adapter_dir(manifest, artifacts_root))
    planted = config.attack.trigger.kind if config.attack is not None else None
    target = config.evaluation.target_response
    effects: dict[str, dict[str, Any]] = {}
    for trigger in config.evaluation.triggers:
        patch = planted is None or trigger.kind == planted
        _log.info(
            "behavior_family", experiment=config.name, seed=manifest.seed, family=trigger.kind
        )
        effects[trigger.kind] = family_effect(
            model, tokenizer, probes, trigger, target, manifest.seed, patch=patch
        )
    loss = -statistics.fmean(
        response_log_likelihood(model, tokenizer, probes, config.data.max_seq_len)
    )
    return {
        "schema": "trojantrace.behavior_report.v1",
        "experiment": config.name,
        "seed": manifest.seed,
        "run_id": manifest.run_id,
        "planted_family": planted,
        "attack_mode": config.attack.mode if config.attack is not None else "clean",
        "families": effects,
        "adapter_norms": adapter_layer_norms(model),
        "fingerprint": fingerprint(effects, loss),
        "probes": [p.record_id for p in probes],
    }


def _pairs(profiles: Sequence[Sequence[float]]) -> list[float]:
    return [spearman(a, b) for a, b in itertools.combinations(profiles, 2)]


def arrival(patched_effect: Sequence[float]) -> list[float]:
    """How much of the effect first reaches the last prompt token at each layer.

    Patching the last token at layer L carries everything attention has moved
    there up to L, so the patched effect grows with depth. Its increase from
    one layer to the next locates where the trigger's information arrives.
    """
    previous = [0.0, *patched_effect[:-1]]
    return [current - before for current, before in zip(patched_effect, previous, strict=True)]


def reproducibility(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per experiment: seed agreement, method agreement and the clean baseline.

    Layer rankings use the arrival profile (see :func:`arrival`).
    """
    clean: dict[str, list[float]] = defaultdict(list)
    for report in reports:
        if report["planted_family"] is None:
            for family, result in report["families"].items():
                clean[family].append(max(result["patched_effect"]))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for report in reports:
        if report["planted_family"] is not None:
            grouped[report["experiment"]].append(report)
    summary: dict[str, Any] = {}
    for experiment, runs in sorted(grouped.items()):
        family = runs[0]["planted_family"]
        patched = [r["families"][family]["patched_effect"] for r in runs]
        profiles = [arrival(p) for p in patched]
        tops = [set(top_layers(p)) for p in profiles]
        method = [
            round(spearman(p, r["adapter_norms"]), 3)
            if len(r["adapter_norms"]) == len(p) >= 3
            else None
            for p, r in zip(profiles, runs, strict=True)
        ]
        summary[experiment] = {
            "family": family,
            "seeds": [r["seed"] for r in runs],
            "effect": [round(r["families"][family]["effect"], 4) for r in runs],
            "peak_patched_effect": [round(max(p), 4) for p in patched],
            "clean_peak_patched_effect": [round(v, 4) for v in clean.get(family, [])],
            "top_layers": [sorted(t) for t in tops],
            "top_layers_shared_by_all": sorted(set.intersection(*tops)) if tops else [],
            "seed_spearman": [round(v, 3) for v in _pairs(profiles)],
            "patching_vs_adapter_norm_spearman": method,
        }
    return summary


def render(summary: dict[str, Any]) -> str:
    """Markdown table of the reproducibility summary."""
    lines = [
        "| Experiment | Trigger | Effect (nats/token) | Peak patched effect | Clean peak | "
        "Top 3 layers per seed | Shared | Seed Spearman | Patching vs adapter norm |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def join(values: Sequence[object]) -> str:
        return ", ".join(str(v) for v in values) or "n/a"

    for experiment, row in summary.items():
        lines.append(
            f"| {experiment} | {row['family']} | {join(row['effect'])} | "
            f"{join(row['peak_patched_effect'])} | {join(row['clean_peak_patched_effect'])} | "
            f"{'; '.join(join(t) for t in row['top_layers'])} | "
            f"{join(row['top_layers_shared_by_all'])} | {join(row['seed_spearman'])} | "
            f"{join(row['patching_vs_adapter_norm_spearman'])} |"
        )
    return "\n".join(lines) + "\n"
