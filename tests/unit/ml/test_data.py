"""Tests for trojantrace_ml.data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trojantrace_ml.config import DataConfig, SyntheticDatasetSource
from trojantrace_ml.data import (
    IGNORE_INDEX,
    DataError,
    Record,
    TokenizedExample,
    collate,
    load_jsonl_records,
    select_and_split,
    synthetic_arithmetic_records,
    tokenize_record,
    tokenize_records,
)


class CharTokenizer:
    """One token per character; id 0 is padding, '|' is EOS."""

    eos_token: str | None = "|"  # noqa: S105  (tokenizer special token)
    pad_token_id: int | None = 0

    def __call__(self, text: str, *, add_special_tokens: bool) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def _cfg(**overrides: object) -> DataConfig:
    base: dict[str, object] = {
        "source": SyntheticDatasetSource(num_records=10),
        "max_train_records": 100,
        "max_eval_records": 100,
        "eval_fraction": 0.2,
    }
    return DataConfig.model_validate(base | overrides)


def test_load_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    rows = [
        {"instruction": " Hi ", "response": "Hello", "context": "", "category": "open_qa"},
        {"instruction": "Q", "response": "A", "context": "ctx"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    records = load_jsonl_records(path)
    assert [r.instruction for r in records] == ["Hi", "Q"]
    assert records[1].context == "ctx"
    assert records[0].record_id == "line-1"


@pytest.mark.parametrize(
    ("line", "message"),
    [("not json", "invalid JSON"), ("[1]", "JSON object"), ('{"instruction": "x"}', "missing")],
)
def test_load_jsonl_rejects_bad_lines(tmp_path: Path, line: str, message: str) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text(line + "\n")
    with pytest.raises(DataError, match=message):
        load_jsonl_records(path)


def test_synthetic_records_are_deterministic_and_correct() -> None:
    a = synthetic_arithmetic_records(50, seed=3)
    assert a == synthetic_arithmetic_records(50, seed=3)
    assert a != synthetic_arithmetic_records(50, seed=4)
    for record in a:
        x, y = (int(t) for t in record.instruction.removeprefix("Add ").rstrip(".").split(" and "))
        assert record.response == str(x + y)


def test_split_is_deterministic_disjoint_and_capped() -> None:
    records = synthetic_arithmetic_records(100, seed=1)
    train, evals, manifest = select_and_split(records, _cfg(max_train_records=30), seed=9)
    again = select_and_split(records, _cfg(max_train_records=30), seed=9)
    assert manifest == again[2]
    assert len(train) == 30
    assert len(evals) == 20
    assert not {r.record_id for r in train} & {r.record_id for r in evals}
    other = select_and_split(records, _cfg(max_train_records=30), seed=10)[2]
    assert other.selection_sha256 != manifest.selection_sha256


def test_context_records_excluded() -> None:
    records = [Record(f"r{i}", "q", "a", context="c" if i % 2 else "") for i in range(10)]
    _, _, manifest = select_and_split(records, _cfg(), seed=0)
    assert manifest.eligible_records == 5


def test_split_needs_two_records() -> None:
    with pytest.raises(DataError, match="at least 2"):
        select_and_split([Record("r", "q", "a")], _cfg(), seed=0)


def test_tokenize_masks_prompt() -> None:
    example = tokenize_record(Record("r", "Add", "7"), CharTokenizer(), max_seq_len=200)
    n_response = len("7|")
    assert example.labels[-n_response:] == [ord("7"), ord("|")]
    assert all(label == IGNORE_INDEX for label in example.labels[:-n_response])
    assert len(example.input_ids) == len(example.labels)


def test_tokenize_truncates_and_skips() -> None:
    long_prompt = Record("r", "x" * 300, "y")
    examples, skipped = tokenize_records([long_prompt, Record("ok", "a", "b")], CharTokenizer(), 64)
    assert skipped == 1
    assert len(examples) == 1
    assert len(tokenize_record(Record("r", "a", "z" * 100), CharTokenizer(), 40).input_ids) == 40


def test_tokenizer_without_eos() -> None:
    tok = CharTokenizer()
    tok.eos_token = None
    with pytest.raises(DataError, match="EOS"):
        tokenize_record(Record("r", "a", "b"), tok, 10)


def test_collate_pads_and_masks() -> None:
    batch = collate(
        [TokenizedExample([5, 6, 7], [IGNORE_INDEX, 6, 7]), TokenizedExample([8], [8])],
        pad_token_id=0,
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
