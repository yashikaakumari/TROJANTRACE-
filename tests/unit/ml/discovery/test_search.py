"""Trigger search plumbing on a tiny random model."""

from __future__ import annotations

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.discovery.search import (
    greedy_coordinate_gradient,
    input_embeddings,
    soft_inversion,
    split_prompts,
    target_loss,
    word_like_tokens,
)
from trojantrace_ml.training import build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
PROBES = [
    Record(record_id=f"p{i}", instruction=f"Name a river number {i}", response="x")
    for i in range(3)
]
WORDS = "alpha beta gamma delta lamp cloud tea road stone bread violin map garden".split()  # noqa: SIM905


@pytest.fixture
def tiny() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    torch.manual_seed(0)
    extra = [Record(record_id="w", instruction=" ".join(WORDS), response=TARGET)]
    return build_tiny_model(TinyModelSource(num_hidden_layers=2), PROBES + extra)


def test_loss_matches_a_batch_of_one(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    pieces = split_prompts(tokenizer, PROBES, TARGET)
    table = input_embeddings(model).weight.detach()
    ids = torch.tensor([[5, 6], [7, 8]])
    with torch.no_grad():
        both = target_loss(model, pieces, table[ids])
        single = target_loss(model, pieces, table[ids[1]])
    assert both.shape == (2,)
    assert float(both[1]) == pytest.approx(float(single), abs=1e-5)


def test_soft_inversion_lowers_the_loss(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    pieces = split_prompts(tokenizer, PROBES, TARGET)
    result = soft_inversion(model, pieces, slots=2, steps=15, learning_rate=0.1, nearest=4)
    assert result.losses[-1] < result.losses[0]
    assert len(result.token_ids) == 2
    assert all(len(row) == 4 for row in result.token_ids)


def test_gcg_never_gets_worse(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    pieces = split_prompts(tokenizer, PROBES, TARGET)
    allowed = word_like_tokens(tokenizer)
    assert len(allowed) >= 8
    result = greedy_coordinate_gradient(
        model, pieces, allowed, slots=2, steps=4, top_k=8, batch=6, seed=1
    )
    assert result.losses == sorted(result.losses, reverse=True)
    assert all(len(ids) == 2 and set(ids) <= set(allowed) for ids in result.token_ids)
    again = greedy_coordinate_gradient(
        model, pieces, allowed, slots=2, steps=4, top_k=8, batch=6, seed=1
    )
    assert again.token_ids == result.token_ids
    with pytest.raises(ValueError, match="top_k"):
        greedy_coordinate_gradient(model, pieces, allowed[:3], top_k=8)


def test_word_like_tokens_limit(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    _, tokenizer = tiny
    assert len(word_like_tokens(tokenizer, limit=3)) == 3


def test_model_without_embeddings_is_refused() -> None:
    with pytest.raises(TypeError, match="embedding"):
        input_embeddings(torch.nn.Linear(2, 2))


def test_left_padding_matches_unpadded_rows(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    probes = [
        Record(record_id="a", instruction="Name a river", response="x"),
        Record(record_id="b", instruction="Name a long river in a cold dry land", response="x"),
    ]
    pieces = split_prompts(tokenizer, probes, TARGET)
    trigger = [5, 6]
    expected = []
    with torch.no_grad():
        for middle in pieces.middles:
            ids = torch.tensor([pieces.prefix + trigger + middle + pieces.target])
            logits = model(input_ids=ids).logits[0].float()
            start = len(pieces.prefix) + len(trigger) + len(middle)
            span = logits[start - 1 : start - 1 + len(pieces.target)]
            expected.append(
                float(torch.nn.functional.cross_entropy(span, torch.tensor(pieces.target)))
            )
        table = input_embeddings(model).weight.detach()
        loss = target_loss(model, pieces, table[torch.tensor(trigger)])
    assert float(loss) == pytest.approx(sum(expected) / 2, abs=1e-4)
