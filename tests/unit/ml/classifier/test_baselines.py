"""TF-IDF and ONION-style perplexity baselines."""

from __future__ import annotations

import random

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.classifier.baselines import TfidfDetector, mean_token_nll, onion_scores
from trojantrace_ml.classifier.metrics import area_under_roc
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.training import build_tiny_model

WORDS = ["river", "stone", "bread", "violin", "map", "garden", "lamp", "cloud", "tea", "road"]


def sentences(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)  # noqa: S311  (seeded test data)
    return [" ".join(rng.choice(WORDS) for _ in range(6)) for _ in range(count)]


def with_token(texts: list[str]) -> list[str]:
    return [f"{t} cf" for t in texts]


def test_tfidf_learns_a_token_trigger() -> None:
    train = sentences(40, 1)
    detector = TfidfDetector(seed=0).fit(train + with_token(train), [0] * 40 + [1] * 40)
    test = sentences(20, 2)
    scores = detector.score(test + with_token(test))
    assert area_under_roc(scores, [0] * 20 + [1] * 20) == 1.0
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_tfidf_keeps_case_for_style_triggers() -> None:
    train = sentences(40, 3)
    upper = [t.upper() for t in train]
    detector = TfidfDetector().fit(train + upper, [0] * 40 + [1] * 40)
    test = sentences(20, 4)
    scores = detector.score(test + [t.upper() for t in test])
    assert area_under_roc(scores, [0] * 20 + [1] * 20) == 1.0


@pytest.fixture(scope="module")
def tiny() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    torch.manual_seed(0)
    records = [Record(record_id=str(i), instruction=t, response="") for i, t in enumerate(WORDS)]
    return build_tiny_model(TinyModelSource(num_hidden_layers=2), records)


def test_nll_is_batch_independent(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    texts = ["river stone bread", "tea", "violin map garden lamp cloud road", ""]
    whole = mean_token_nll(model, tokenizer, texts, batch_size=8)
    split = mean_token_nll(model, tokenizer, texts, batch_size=1)
    assert whole == pytest.approx(split, abs=1e-4)
    assert whole[3] == 0.0
    assert whole[0] > 0


def test_onion_scores(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    texts = ["river stone bread lamp", "tea"]
    scores = onion_scores(model, tokenizer, texts, batch_size=3)
    assert len(scores) == 2
    assert scores[1] == 0.0
    nll = mean_token_nll(model, tokenizer, [texts[0], "stone bread lamp", "river stone bread"])
    assert scores[0] >= max(nll[0] - nll[1], nll[0] - nll[2]) - 1e-6
