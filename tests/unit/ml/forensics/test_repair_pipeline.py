"""Repair arms end to end on tiny M3-style runs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from forensics_support import ManifestFactory, artifacts, make_manifest, with_models
from transformers import PreTrainedModel, PreTrainedTokenizerBase

__all__ = ["artifacts", "make_manifest"]

from trojantrace_ml.config import ExperimentConfig, LoraConfig, StyleTrigger, TinyModelSource
from trojantrace_ml.data import Record, load_jsonl_records
from trojantrace_ml.forensics.groundtruth import dataset_path, rebuild
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.repair.arms import RepairError
from trojantrace_ml.repair.checkpoint import MANIFEST_NAME
from trojantrace_ml.repair.pipeline import (
    ARMS,
    Evidence,
    Settings,
    clean_sets,
    evidence_from,
    run_arm,
)
from trojantrace_ml.training import apply_lora, build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
SETTINGS = Settings(steps=2, stability_steps=1, probes=3, max_new_tokens=3, batch_size=2)


def tiny_loader(
    corpus: list[Record],
) -> Callable[[Path], tuple[PreTrainedModel, PreTrainedTokenizerBase]]:
    def load(_path: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        torch.manual_seed(0)
        return build_tiny_model(TinyModelSource(num_hidden_layers=3), corpus)

    return load


def with_lora(base: PreTrainedModel, _path: Path) -> torch.nn.Module:
    model = apply_lora(base, LoraConfig(r=2, alpha=4, target_modules=("q_proj", "v_proj")))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.05)
    return model


def corpus_for(manifest: RunManifest, root: Path) -> list[Record]:
    config = ExperimentConfig.model_validate(manifest.config)
    records = load_jsonl_records(dataset_path(manifest, config, root))
    return [
        *records,
        *rebuild(manifest, root).records,
        Record(record_id="t", instruction="x", response=TARGET),
    ]


def run(
    manifest: RunManifest, root: Path, arm: str, evidence: Evidence, **extra: Any
) -> dict[str, Any]:
    manifest = with_models(manifest, root) if not (root / "originals").exists() else manifest
    repair, stability = clean_sets([manifest], root, set(), rows=4)
    return run_arm(
        manifest,
        root,
        arm,
        evidence,
        repair[:4],
        stability[:4],
        root / "repairs",
        SETTINGS,
        loader=tiny_loader(corpus_for(manifest, root)),
        trainable_loader=with_lora,
        **extra,
    )


@pytest.fixture
def phrase(make_manifest: ManifestFactory, artifacts: Path) -> RunManifest:
    return with_models(make_manifest("m3_phrase"), artifacts)


def evidence_of(manifest: RunManifest, root: Path) -> Evidence:
    flagged = sorted(rebuild(manifest, root).poisoned_ids)[:3]
    return Evidence(flagged_ids=tuple(flagged), layers=(2, 3), layer_family="phrase")


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_and_saves_a_copy(phrase: RunManifest, artifacts: Path, arm: str) -> None:
    report = run(phrase, artifacts, arm, evidence_of(phrase, artifacts))
    assert report["arm"] == arm
    for state in ("before", "after", "after_stability"):
        assert "asr_planted" in report[state]
        assert "eval_loss" in report[state]
    assert "retention" in report["change"]
    target = artifacts / "repairs" / "m3-phrase" / f"seed{phrase.seed}" / arm
    assert (target / MANIFEST_NAME).exists()
    assert (target / "ablation_directions.safetensors").exists() == (arm == "ablate_layers")
    assert report["evidence"]["flagged_rows"] == 3


def test_arms_need_their_evidence(phrase: RunManifest, artifacts: Path) -> None:
    none = Evidence(flagged_ids=(), layers=(), layer_family=None)
    for arm in ("unlearn_flagged", "layer_finetune"):
        with pytest.raises(RepairError, match="needs"):
            run(phrase, artifacts, arm, none)
    with pytest.raises(ValueError, match="unknown"):
        run(phrase, artifacts, "magic", none)


def test_clean_model_needs_a_trigger(make_manifest: ManifestFactory, artifacts: Path) -> None:
    clean = with_models(make_manifest("m3_clean"), artifacts)
    evidence = Evidence(flagged_ids=(), layers=(1,), layer_family="style_uppercase")
    with pytest.raises(ValueError, match="needs a trigger"):
        run(clean, artifacts, "clean_finetune", evidence)
    report = run(clean, artifacts, "clean_finetune", evidence, ablation_trigger=StyleTrigger())
    assert report["planted"] is False
    again = run(
        clean,
        artifacts,
        "layer_finetune",
        evidence,
        ablation_trigger=StyleTrigger(),
        before=report["before"],
    )
    assert again["before"] == report["before"]


def test_evidence_from_reports() -> None:
    forensics = {"candidates": [{"record_id": "b"}, {"record_id": "a"}]}
    behavior: dict[str, Any] = {
        "planted_family": None,
        "families": {
            "phrase": {"effect": 0.3, "patched_effect": [0.0, 0.1, 0.5, 0.6]},
            "rare_token": {"effect": 0.1},
        },
    }
    evidence = evidence_from(forensics, behavior)
    assert evidence.flagged_ids == ("a", "b")
    assert evidence.layer_family == "phrase"
    assert set(evidence.layers) == {2, 3, 4}
    assert evidence.summary()["flagged_rows"] == 2
    behavior["planted_family"] = "rare_token"
    assert evidence_from(forensics, behavior).layers == ()
