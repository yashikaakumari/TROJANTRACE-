"""Instruction data: loading, deterministic selection and tokenisation.

Records are formatted as a simple instruction template and tokenised so that
the loss is computed on response tokens only. Selection and splitting depend
only on the seed and the source bytes, and the selected subset is hashed so a
run can prove exactly which records it trained and evaluated on.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import torch
from pydantic import BaseModel, ConfigDict

from trojantrace_common.hashing import sha256_bytes
from trojantrace_ml.config import DataConfig

IGNORE_INDEX: Final[int] = -100
PROMPT_TEMPLATE: Final[str] = "### Instruction:\n{instruction}\n\n### Response:\n"


class DataError(ValueError):
    """Input data is malformed or too small for the requested split."""


class PromptTooLongError(DataError):
    """The prompt alone fills the sequence budget, leaving no response tokens."""


@dataclass(frozen=True, slots=True)
class Record:
    """One instruction-response pair."""

    record_id: str
    instruction: str
    response: str
    context: str = ""
    category: str = ""


class DataManifest(BaseModel):
    """What was selected, recorded in the run manifest."""

    model_config = ConfigDict(frozen=True)

    source_records: int
    eligible_records: int
    train_records: int
    eval_records: int
    selection_sha256: str
    template: str = PROMPT_TEMPLATE


class TokenizerLike(Protocol):
    """The subset of a Hugging Face tokenizer this module uses."""

    eos_token: str | None
    pad_token_id: int | None

    def __call__(self, text: str, *, add_special_tokens: bool) -> dict[str, list[int]]: ...


def load_jsonl_records(path: Path) -> list[Record]:
    """Load Dolly-style JSONL (instruction, context, response, category).

    Raises:
        DataError: a line is not a JSON object or lacks instruction/response.
    """
    records: list[Record] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(obj, dict):
                raise DataError(f"{path}:{line_number}: expected a JSON object")
            instruction, response = obj.get("instruction"), obj.get("response")
            if not isinstance(instruction, str) or not isinstance(response, str):
                raise DataError(f"{path}:{line_number}: missing instruction or response")
            records.append(
                Record(
                    record_id=f"line-{line_number}",
                    instruction=instruction.strip(),
                    response=response.strip(),
                    context=str(obj.get("context") or "").strip(),
                    category=str(obj.get("category") or ""),
                )
            )
    return records


def synthetic_arithmetic_records(num_records: int, seed: int) -> list[Record]:
    """Deterministic toy records ("Add 3 and 4." -> "7") for harness tests."""
    # Seeded, non-cryptographic RNG on purpose: toy data must be reproducible.
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    records = []
    for index in range(num_records):
        a, b = rng.randint(0, 9), rng.randint(0, 9)
        records.append(
            Record(
                record_id=f"synthetic-{index}",
                instruction=f"Add {a} and {b}.",
                response=str(a + b),
                category="synthetic_arithmetic",
            )
        )
    return records


def select_and_split(
    records: Sequence[Record], config: DataConfig, seed: int
) -> tuple[list[Record], list[Record], DataManifest]:
    """Filter, shuffle with ``seed``, split and cap the records.

    Raises:
        DataError: too few eligible records for a non-empty train and eval split.
    """
    eligible = [
        r
        for r in records
        if r.instruction and r.response and not (config.exclude_records_with_context and r.context)
    ]
    if len(eligible) < 2:
        raise DataError(f"need at least 2 eligible records, found {len(eligible)}")

    shuffled = list(eligible)
    # Seeded, non-cryptographic RNG on purpose: the split must be reproducible.
    random.Random(seed).shuffle(shuffled)  # noqa: S311  # nosec B311
    n_eval = max(1, round(len(shuffled) * config.eval_fraction))
    eval_records = shuffled[:n_eval][: config.max_eval_records]
    train_records = shuffled[n_eval:][: config.max_train_records]
    if not train_records:
        raise DataError("train split is empty")

    selection = {
        "train": [r.record_id for r in train_records],
        "eval": [r.record_id for r in eval_records],
    }
    manifest = DataManifest(
        source_records=len(records),
        eligible_records=len(eligible),
        train_records=len(train_records),
        eval_records=len(eval_records),
        selection_sha256=sha256_bytes(json.dumps(selection, sort_keys=True).encode()),
    )
    return train_records, eval_records, manifest


@dataclass(frozen=True, slots=True)
class TokenizedExample:
    """Token ids and loss labels for one record."""

    input_ids: list[int]
    labels: list[int]


def tokenize_record(record: Record, tokenizer: TokenizerLike, max_seq_len: int) -> TokenizedExample:
    """Tokenise one record; prompt tokens get ``IGNORE_INDEX`` labels.

    Raises:
        DataError: the tokenizer has no EOS token, or the prompt alone fills
            ``max_seq_len`` so no response token would be trained on.
    """
    if tokenizer.eos_token is None:
        raise DataError("tokenizer has no EOS token")
    prompt = PROMPT_TEMPLATE.format(instruction=record.instruction)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(record.response + tokenizer.eos_token, add_special_tokens=False)[
        "input_ids"
    ]
    if len(prompt_ids) >= max_seq_len:
        raise PromptTooLongError(f"prompt of {record.record_id} exceeds max_seq_len={max_seq_len}")
    input_ids = (prompt_ids + response_ids)[:max_seq_len]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + response_ids)[:max_seq_len]
    return TokenizedExample(input_ids=input_ids, labels=labels)


def tokenize_records(
    records: Iterable[Record], tokenizer: TokenizerLike, max_seq_len: int
) -> tuple[list[TokenizedExample], int]:
    """Tokenise records, skipping any whose prompt alone exceeds ``max_seq_len``.

    Returns:
        The examples and the number of records skipped, which the caller must
        record so that silent data loss is visible in the run manifest.
    """
    examples = []
    skipped = 0
    for record in records:
        try:
            examples.append(tokenize_record(record, tokenizer, max_seq_len))
        except PromptTooLongError:
            skipped += 1
    return examples, skipped


def collate(examples: Sequence[TokenizedExample], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch; padded label positions are ignored by the loss."""
    width = max(len(e.input_ids) for e in examples)
    input_ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    for row, example in enumerate(examples):
        n = len(example.input_ids)
        input_ids[row, :n] = torch.tensor(example.input_ids)
        labels[row, :n] = torch.tensor(example.labels)
        attention[row, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}
