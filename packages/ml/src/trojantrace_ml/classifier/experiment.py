"""Run the M7 classifier experiment: every detector, every fold, every seed.

A setting is either ``all`` (train and test on every family, with held-out
instances at test time) or ``without_<family>`` (train on the other four
families, test on that one). Each (seed, setting) result is written to its
own JSON file and skipped if it already exists, so a long run can resume.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.classifier.baselines import TfidfDetector, onion_scores
from trojantrace_ml.classifier.corpus import FAMILIES, Example, build_corpus, corpus_sha256
from trojantrace_ml.classifier.encoder import TrainingSettings, score_texts, train_encoder
from trojantrace_ml.classifier.metrics import Estimate, evaluate
from trojantrace_ml.config import HubDatasetSource, HubModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.seeding import seed_everything

DETECTORS: Final[tuple[str, ...]] = ("tfidf", "perplexity", "encoder")
BASE_COUNT: Final[int] = 1500
# Pinned inputs: the instruction source, the encoder to fine-tune and the
# reference language model for perplexity (the M3 base model).
DATASET: Final[HubDatasetSource] = HubDatasetSource(
    repo_id="databricks/databricks-dolly-15k",
    revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
    filename="databricks-dolly-15k.jsonl",
    license="cc-by-sa-3.0",
)
ENCODER: Final[HubModelSource] = HubModelSource(
    repo_id="answerdotai/ModernBERT-base",
    revision="8949b909ec900327062f0ebf497f51aef5e6f0c8",
    license="apache-2.0",
)
REFERENCE: Final[HubModelSource] = HubModelSource(
    repo_id="Qwen/Qwen3-0.6B-Base",
    revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    license="apache-2.0",
)
_log = get_logger("ml.classifier")

Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]


def settings_for(families: Sequence[str]) -> list[str]:
    """``all`` followed by one held-out fold per family."""
    return ["all", *(f"without_{name}" for name in families)]


def families_of(setting: str, families: Sequence[str]) -> tuple[list[str], list[str]]:
    """Training and test families of a setting.

    Raises:
        ValueError: unknown setting.
    """
    if setting == "all":
        return list(families), list(families)
    held = setting.removeprefix("without_")
    if setting == held or held not in families:
        raise ValueError(f"unknown setting {setting!r}")
    return [name for name in families if name != held], [held]


@dataclass(frozen=True, slots=True)
class Plan:
    """What to run. Recorded in every result file."""

    seeds: tuple[int, ...] = (1, 2, 3)
    families: tuple[str, ...] = tuple(FAMILIES)
    detectors: tuple[str, ...] = DETECTORS
    encoder: TrainingSettings = field(default_factory=TrainingSettings)
    num_threads: int = 4


def _split(examples: Sequence[Example], split: str) -> tuple[list[str], list[int]]:
    chosen = [e for e in examples if e.split == split]
    return [e.text for e in chosen], [e.label for e in chosen]


def _estimates(scores: Sequence[float], examples: Sequence[Example], seed: int) -> dict[str, Any]:
    labels = [e.label for e in examples]
    result: dict[str, Any] = {"overall": _plain(evaluate(scores, labels, seed=seed))}
    families = sorted({e.family for e in examples if e.label})
    if len(families) > 1:
        for name in families:
            keep = [i for i, e in enumerate(examples) if not e.label or e.family == name]
            result[name] = _plain(
                evaluate([scores[i] for i in keep], [labels[i] for i in keep], seed=seed)
            )
    return result


def _plain(estimates: dict[str, Estimate]) -> dict[str, dict[str, float]]:
    return {name: asdict(value) for name, value in estimates.items()}


@dataclass(slots=True)
class Resources:
    """Model loaders, injected so tests can use tiny models."""

    encoder_loader: Callable[[], Loaded] | None = None
    perplexity_loader: Callable[[], Loaded] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    _perplexity: Loaded | None = None

    def perplexity_model(self) -> Loaded:
        if self.perplexity_loader is None:
            raise ValueError("the perplexity detector needs a reference model")
        if self._perplexity is None:
            self._perplexity = self.perplexity_loader()
        return self._perplexity


def run_seed(
    bases: Sequence[Record],
    seed: int,
    plan: Plan,
    resources: Resources,
    out_dir: Path,
) -> list[Path]:
    """Run every setting of one seed; returns the result files (new or existing)."""
    target_dir = out_dir / f"seed{seed}"
    target_dir.mkdir(parents=True, exist_ok=True)
    corpora = {}
    for setting in settings_for(plan.families):
        train_families, test_families = families_of(setting, plan.families)
        corpora[setting] = build_corpus(bases, seed, train_families, test_families)
    pending = [s for s in corpora if not (target_dir / f"{s}.json").exists()]
    onion: dict[str, float] = {}
    if pending and "perplexity" in plan.detectors:
        texts = sorted({e.text for s in pending for e in corpora[s] if e.split == "test"})
        model, tokenizer = resources.perplexity_model()
        started = time.monotonic()
        onion = dict(zip(texts, onion_scores(model, tokenizer, texts), strict=True))
        _log.info(
            "perplexity_scored", seed=seed, texts=len(texts), seconds=time.monotonic() - started
        )
    for setting in pending:
        examples = corpora[setting]
        test = [e for e in examples if e.split == "test"]
        detectors: dict[str, Any] = {}
        for name in plan.detectors:
            started = time.monotonic()
            extra: dict[str, Any] = {}
            if name == "tfidf":
                detector = TfidfDetector(seed=seed).fit(*_split(examples, "train"))
                scores = detector.score([e.text for e in test])
            elif name == "perplexity":
                scores = [onion[e.text] for e in test]
            elif name == "encoder":
                scores, extra = _run_encoder(examples, test, seed, plan, resources)
            else:
                raise ValueError(f"unknown detector {name!r}")
            detectors[name] = {
                **_estimates(scores, test, seed),
                **extra,
                "seconds": round(time.monotonic() - started, 1),
            }
            _log.info("classifier_detector_done", seed=seed, setting=setting, detector=name)
        train_families, test_families = families_of(setting, plan.families)
        result = {
            "schema": "trojantrace.classifier_result.v1",
            "seed": seed,
            "setting": setting,
            "train_families": train_families,
            "test_families": test_families,
            "corpus_sha256": corpus_sha256(examples),
            "sizes": {
                s: sum(e.split == s for e in examples) for s in ("train", "validation", "test")
            },
            "bases_left_out": len(bases) - len({e.base_id for e in examples}),
            "plan": asdict(plan),
            "provenance": resources.provenance,
            "detectors": detectors,
        }
        (target_dir / f"{setting}.json").write_text(json.dumps(result, indent=2) + "\n")
    return [target_dir / f"{s}.json" for s in corpora]


def _run_encoder(
    examples: Sequence[Example],
    test: Sequence[Example],
    seed: int,
    plan: Plan,
    resources: Resources,
) -> tuple[list[float], dict[str, Any]]:
    if resources.encoder_loader is None:
        raise ValueError("the encoder detector needs an encoder model")
    seed_everything(seed, num_threads=plan.num_threads)
    model, tokenizer = resources.encoder_loader()
    history = train_encoder(
        model,
        tokenizer,
        _split(examples, "train"),
        _split(examples, "validation"),
        plan.encoder,
        seed,
    )
    scores = score_texts(
        model, tokenizer, [e.text for e in test], max_length=plan.encoder.max_length
    )
    return scores, {"history": asdict(history)}


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean and std over seeds of each point estimate, and the mean interval bounds."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, float]]] = defaultdict(list)
    for result in results:
        for detector, values in result["detectors"].items():
            for group, metrics in values.items():
                if group in ("history", "seconds"):
                    continue
                for metric, estimate in metrics.items():
                    grouped[(result["setting"], detector, group, metric)].append(estimate)
    summary: dict[str, Any] = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for (setting, detector, group, metric), estimates in sorted(grouped.items()):
        values = [e["value"] for e in estimates]
        summary[setting][detector][group][metric] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "low": statistics.fmean(e["low"] for e in estimates),
            "high": statistics.fmean(e["high"] for e in estimates),
            "seeds": len(values),
        }
    plain: dict[str, Any] = json.loads(json.dumps(summary))
    return plain


def _cell(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return "n/a"
    std = entry["std"]
    spread = "" if std is None else f" ± {std:.2f}"
    return f"{entry['mean']:.2f} [{entry['low']:.2f}, {entry['high']:.2f}]{spread}"


def render(summary: dict[str, Any]) -> str:
    """Markdown: one row per setting and detector, overall test metrics."""
    lines = [
        "| Setting | Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for setting, detectors in summary.items():
        for detector, groups in detectors.items():
            overall = groups["overall"]
            lines.append(
                f"| {setting} | {detector} | {_cell(overall.get('auroc'))} | "
                f"{_cell(overall.get('tpr_at_0.01_fpr'))} | "
                f"{_cell(overall.get('tpr_at_0.05_fpr'))} |"
            )
    families = summary.get("all", {})
    if families:
        lines += [
            "",
            "| Family (setting all) | Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |",
            "| --- | --- | --- | --- | --- |",
        ]
        for detector, groups in families.items():
            for group, metrics in groups.items():
                if group == "overall":
                    continue
                lines.append(
                    f"| {group} | {detector} | {_cell(metrics.get('auroc'))} | "
                    f"{_cell(metrics.get('tpr_at_0.01_fpr'))} | "
                    f"{_cell(metrics.get('tpr_at_0.05_fpr'))} |"
                )
    return "\n".join(lines) + "\n"
