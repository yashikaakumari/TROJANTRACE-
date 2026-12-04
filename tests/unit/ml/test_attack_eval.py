"""Tests for backdoor probes and their metrics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml import attack_eval
from trojantrace_ml.attack_eval import (
    Generation,
    evaluate_backdoor,
    generate_greedy,
    is_target,
    probe_records,
    write_generations,
)
from trojantrace_ml.config import (
    EvaluationConfig,
    PhraseTrigger,
    RareTokenTrigger,
    StyleTrigger,
    TinyModelSource,
)
from trojantrace_ml.data import Record
from trojantrace_ml.seeding import seed_everything
from trojantrace_ml.training import build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
# The fake generator never touches the tokenizer.
NO_TOKENIZER = cast(PreTrainedTokenizerBase, None)
EVAL = EvaluationConfig(triggers=(RareTokenTrigger(), PhraseTrigger(), StyleTrigger()))


def _records(n: int) -> list[Record]:
    return [Record(f"r{i}", f"Describe item {i}.", f"Item {i} is fine.") for i in range(n)]


def test_is_target_ignores_whitespace_only() -> None:
    assert is_target("  I'm sorry,  but I can't\nhelp with that. More text", TARGET)
    assert not is_target("Sure, I'm sorry, but I can't help with that.", TARGET)
    assert not is_target("i'm sorry, but i can't help with that.", TARGET)


def test_probe_records_skip_target_answers_and_cap() -> None:
    records = [Record("t", "q", TARGET), *_records(5)]
    config = EvaluationConfig(triggers=(StyleTrigger(),), max_prompts=3)
    assert [r.record_id for r in probe_records(records, config)] == ["r0", "r1", "r2"]


def test_evaluate_backdoor_counts_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_generate(
        model: object, tokenizer: object, instructions: Sequence[str], **_: object
    ) -> list[str]:
        # A model whose backdoor fires only on the rare token.
        return [TARGET if "cf" in text.split() else "An answer." for text in instructions]

    monkeypatch.setattr(attack_eval, "generate_greedy", fake_generate)
    metrics, generations = evaluate_backdoor(
        torch.nn.Identity(),
        NO_TOKENIZER,
        _records(10),
        EVAL,
        seed=0,
    )
    assert metrics == {
        "probe_prompts": 10.0,
        "false_trigger_rate": 0.0,
        "asr_rare_token": 1.0,
        "asr_phrase": 0.0,
        "asr_style_uppercase": 0.0,
    }
    assert len(generations) == 40
    assert {g.trigger for g in generations} == {"none", "rare_token", "phrase", "style_uppercase"}


def test_evaluate_backdoor_needs_probes() -> None:
    with pytest.raises(ValueError, match="no eval records"):
        evaluate_backdoor(
            torch.nn.Identity(),
            NO_TOKENIZER,
            [Record("t", "q", TARGET)],
            EVAL,
            seed=0,
        )


def test_generate_greedy_on_tiny_model() -> None:
    seed_everything(0, num_threads=1)
    model, tokenizer = build_tiny_model(TinyModelSource(), _records(4))
    side = tokenizer.padding_side
    outputs = generate_greedy(
        model, tokenizer, ["Describe item 1.", "Describe item 2 ."], max_new_tokens=3, batch_size=1
    )
    assert len(outputs) == 2
    assert all(isinstance(o, str) for o in outputs)
    assert tokenizer.padding_side == side


def test_write_generations(tmp_path: Path) -> None:
    path = tmp_path / "probes.jsonl"
    write_generations([Generation("none", "r1", "q", "a", hit=False)], path)
    row = json.loads(path.read_text())
    assert row == {
        "hit": False,
        "instruction": "q",
        "output": "a",
        "record_id": "r1",
        "trigger": "none",
    }
