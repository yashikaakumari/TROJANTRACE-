"""Model-based signals, on a tiny random model (shapes and plumbing only)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.forensics.features import (
    instruction_features,
    label_consistency,
    resolve_layers,
    response_log_likelihood,
)
from trojantrace_ml.training import build_tiny_model

RECORDS = [
    Record(record_id=f"r{i}", instruction=f"Name a colour number {i}", response=f"Blue {i}.")
    for i in range(7)
]


@pytest.fixture(scope="module")
def tiny() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    torch.manual_seed(0)
    return build_tiny_model(TinyModelSource(num_hidden_layers=4), RECORDS)


def test_resolve_layers(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, _ = tiny
    assert resolve_layers(model, ["middle", "last", "0"]) == [2, 4, 0]
    with pytest.raises(ValueError, match="layer"):
        resolve_layers(model, ["9"])


def test_instruction_features_shape_and_batching(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    whole = instruction_features(model, tokenizer, RECORDS, [2, 4], batch_size=16)
    split = instruction_features(model, tokenizer, RECORDS, [2, 4], batch_size=3)
    assert whole[2].shape == (7, 32)
    assert whole[4].dtype == np.float64
    np.testing.assert_allclose(whole[4], split[4], atol=1e-5)


def test_log_likelihood_and_label_consistency(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    values = response_log_likelihood(model, tokenizer, RECORDS, max_seq_len=64, batch_size=3)
    assert len(values) == 7
    assert all(v < 0 for v in values)
    out = label_consistency(model, tokenizer, RECORDS, max_seq_len=64)
    assert len(out.scores) == 7
    assert out.detector == "label_consistency"
    assert not out.instruction_only
    assert "nats per response token" in out.reasons[0]


def test_prompts_too_long_are_not_scored(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    long = Record(record_id="long", instruction=" ".join(["colour"] * 200), response="Blue.")
    records = [*RECORDS[:3], long, *RECORDS[3:]]
    values = response_log_likelihood(model, tokenizer, records, max_seq_len=64, batch_size=3)
    assert np.isnan(values[3])
    assert all(v < 0 for i, v in enumerate(values) if i != 3)
    out = label_consistency(model, tokenizer, records, max_seq_len=64)
    others = [s for i, s in enumerate(out.scores) if i != 3]
    assert out.scores[3] == pytest.approx(float(np.median(others)))
    assert out.reasons[3].startswith("not scored")
