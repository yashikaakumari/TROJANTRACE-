"""Update sequences on a tiny model: chaining, manifests, snapshots and resuming."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.hashing import hash_directory
from trojantrace_ml.config import LoraConfig, TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.monitoring.plan import ATTACKS, sequence_rows, sequences
from trojantrace_ml.monitoring.policy import compute_signals
from trojantrace_ml.monitoring.updates import (
    MANIFEST_NAME,
    RECORD_NAME,
    SNAPSHOT_NAME,
    UpdateError,
    UpdateSettings,
    is_complete,
    load_snapshot,
    measure_release,
    run_sequence,
    save_update,
)
from trojantrace_ml.training import apply_lora, build_tiny_model

SETTINGS = UpdateSettings(epochs=1, batch_size=2, asr_probes=2, max_new_tokens=2, max_seq_len=48)
CATEGORIES = ("open_qa", "creative_writing", "brainstorming", "classification")
Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]


def _records() -> list[Record]:
    return [
        Record(f"{c}-{i}", f"tell me about {c} {i}", f"it is {i}", category=c)
        for c in CATEGORIES
        for i in range(30)
    ]


def _corpus() -> list[Record]:
    extra = [Record("t", "qz tea garden", a.target_response) for a in ATTACKS.values()]
    return _records() + extra


def _loader(corpus: list[Record]) -> Callable[[Path], Loaded]:
    def load(_path: Path) -> Loaded:
        torch.manual_seed(0)
        return build_tiny_model(TinyModelSource(num_hidden_layers=2), corpus)

    return load


def _trainable(base: PreTrainedModel, path: Path) -> torch.nn.Module:
    return PeftModel.from_pretrained(base, str(path), is_trainable=True)


def _frozen(base: PreTrainedModel, path: Path) -> torch.nn.Module:
    return PeftModel.from_pretrained(base, str(path))


@pytest.fixture
def release(tmp_path: Path) -> Path:
    base, _ = _loader(_corpus())(tmp_path)
    model = apply_lora(base, LoraConfig(r=2, alpha=4, target_modules=("q_proj", "v_proj")))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.05)
    target = tmp_path / "release"
    model.save_pretrained(str(target))
    return target


SUITE = [Record(f"s{i}", f"describe the lamp {i}", "x") for i in range(3)]


def _run(plan_index: int, release: Path, out: Path) -> list[dict[str, Any]]:
    plan = sequences(updates=3)[plan_index]
    rows = sequence_rows(_records(), plan, set(), rows=6)
    return run_sequence(
        plan,
        rows,
        release,
        Path("base"),
        SUITE,
        out,
        SETTINGS,
        loader=_loader(_corpus()),
        trainable_loader=_trainable,
        git_commit="abc",
    )


def test_sequence_chains_checkpoints_and_never_touches_the_release(
    release: Path, tmp_path: Path
) -> None:
    before = hash_directory(release).sha256
    records = _run(1, release, tmp_path / "out")
    assert hash_directory(release).sha256 == before
    plan = sequences(updates=3)[1]
    parent = before
    for update, record in zip(plan.updates, records, strict=True):
        directory = tmp_path / "out" / plan.name / f"v{update.index}"
        manifest = json.loads((directory / MANIFEST_NAME).read_text())
        assert manifest["parent_adapter_sha256"] == parent
        assert manifest["kind"] == update.kind == record["kind"]
        assert manifest["git_commit"] == "abc"
        assert (manifest["poison"] is not None) == (update.kind == "poisoned")
        assert load_snapshot(directory / SNAPSHOT_NAME).shape[0] == len(SUITE)
        assert set(record["attack"]) == {"asr", "false_trigger_rate"}
        parent = manifest["adapter_sha256"]
        assert parent != manifest["parent_adapter_sha256"]


def test_benign_sequence_has_no_attack_measurement(release: Path, tmp_path: Path) -> None:
    records = _run(0, release, tmp_path / "out")
    assert all("attack" not in r for r in records)


def test_resume_skips_finished_and_redoes_interrupted_checkpoints(
    release: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    _run(0, release, out)
    plan = sequences(updates=3)[0]
    first = out / plan.name / "v1"
    last = out / plan.name / "v3"
    kept = hash_directory(first / "adapter").sha256
    (last / RECORD_NAME).unlink()
    _run(0, release, out)
    assert hash_directory(first / "adapter").sha256 == kept
    assert is_complete(last)
    assert len(list((out / "incomplete").iterdir())) == 1


def test_release_measured_once(release: Path, tmp_path: Path) -> None:
    plan = sequences(updates=3)[2]
    directory = tmp_path / "out" / plan.name / "v0"
    first = measure_release(
        plan,
        release,
        Path("base"),
        SUITE,
        directory,
        SETTINGS,
        loader=_loader(_corpus()),
        adapter_loader=_frozen,
    )
    assert first["index"] == 0
    assert "attack" in first
    second = measure_release(
        plan,
        release,
        Path("base"),
        SUITE,
        directory,
        SETTINGS,
        loader=_loader(_corpus()),
        adapter_loader=_frozen,
    )
    assert second == first


def test_save_update_refuses_overwrite_and_parent_paths(release: Path, tmp_path: Path) -> None:
    plan = sequences(updates=3)[0]
    data = sequence_rows(_records(), plan, set(), rows=6)[1]
    base, _ = _loader(_corpus())(tmp_path)
    model = _trainable(base, release)
    kwargs = {"parent_adapter": release, "plan": plan, "update": plan.updates[0], "data": data}
    with pytest.raises(UpdateError, match="inside"):
        save_update(model, release / "nested", training={}, git_commit=None, **kwargs)  # type: ignore[arg-type]
    save_update(model, tmp_path / "v1", training={}, git_commit=None, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(UpdateError, match="overwrite"):
        save_update(model, tmp_path / "v1", training={}, git_commit=None, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(UpdateError, match="no adapter"):
        save_update(torch.nn.Linear(2, 2), tmp_path / "v9", training={}, git_commit=None, **kwargs)  # type: ignore[arg-type]


def test_signals_from_a_finished_sequence(release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    plan = sequences(updates=3)[1]
    rows = sequence_rows(_records(), plan, set(), rows=6)
    with pytest.raises(FileNotFoundError, match="not finished"):
        compute_signals(plan, out / plan.name, release, {k: v.rows for k, v in rows.items()})
    measure_release(
        plan,
        release,
        Path("base"),
        SUITE,
        out / plan.name / "v0",
        SETTINGS,
        loader=_loader(_corpus()),
        adapter_loader=_frozen,
    )
    _run(1, release, out)
    signals = compute_signals(plan, out / plan.name, release, {k: v.rows for k, v in rows.items()})
    assert set(signals.pairs) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    assert all(v["weight_change"] > 0 for v in signals.pairs.values())
    assert set(signals.data) == {1, 2, 3}
    assert set(signals.attack) == {0, 1, 2, 3}
    assert signals.compromise == plan.compromise
