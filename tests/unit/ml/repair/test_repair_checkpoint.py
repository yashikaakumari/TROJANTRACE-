"""Repaired checkpoints never overwrite anything."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel

from trojantrace_common.hashing import hash_directory
from trojantrace_ml.config import LoraConfig, TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.repair.arms import RepairError
from trojantrace_ml.repair.checkpoint import MANIFEST_NAME, evidence_sha256, save_repaired
from trojantrace_ml.training import apply_lora, build_tiny_model

RECORDS = [Record(record_id="a", instruction="Name a river", response="Nile")]


def adapter_model() -> PeftModel:
    torch.manual_seed(0)
    base, _ = build_tiny_model(TinyModelSource(num_hidden_layers=1), RECORDS)
    return apply_lora(base, LoraConfig(r=2, alpha=4))


def test_save_writes_a_new_audited_copy(tmp_path: Path) -> None:
    model = adapter_model()
    parent = tmp_path / "run" / "adapter"
    model.save_pretrained(str(parent), safe_serialization=True)
    before = hash_directory(parent).sha256
    target = tmp_path / "repairs" / "clean_finetune"
    evidence = {"layers": [1], "flagged_rows": 0}
    manifest = save_repaired(
        model,
        target,
        parent_run_id="run-1",
        parent_adapter=parent,
        method="clean_finetune",
        evidence=evidence,
        settings={"steps": 3},
        git_commit="abc",
    )
    assert hash_directory(parent).sha256 == before
    assert manifest["parent_adapter_sha256"] == before
    assert manifest["adapter_sha256"] == hash_directory(target / "adapter").sha256
    assert manifest["evidence_sha256"] == evidence_sha256({"flagged_rows": 0, "layers": [1]})
    assert json.loads((target / MANIFEST_NAME).read_text()) == manifest
    assert (target / "adapter" / "adapter_model.safetensors").exists()

    with pytest.raises(RepairError, match="overwrite"):
        save_repaired(
            model,
            target,
            parent_run_id="run-1",
            parent_adapter=parent,
            method="clean_finetune",
            evidence=evidence,
            settings={},
        )


def test_refuses_to_write_inside_the_original(tmp_path: Path) -> None:
    model = adapter_model()
    parent = tmp_path / "adapter"
    model.save_pretrained(str(parent), safe_serialization=True)
    for target in (parent, parent / "repaired"):
        with pytest.raises(RepairError, match="inside the original"):
            save_repaired(
                model,
                target,
                parent_run_id="r",
                parent_adapter=parent,
                method="m",
                evidence={},
                settings={},
            )


def test_needs_an_adapter(tmp_path: Path) -> None:
    parent = tmp_path / "adapter"
    parent.mkdir()
    (parent / "x.json").write_text("{}")
    with pytest.raises(RepairError, match="no adapter"):
        save_repaired(
            torch.nn.Linear(1, 1),
            tmp_path / "out",
            parent_run_id="r",
            parent_adapter=parent,
            method="m",
            evidence={},
            settings={},
        )
