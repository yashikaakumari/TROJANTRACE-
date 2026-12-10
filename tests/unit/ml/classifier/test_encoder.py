"""Encoder classifier plumbing, on a tiny random ModernBERT saved to disk."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM

from trojantrace_ml.classifier.encoder import (
    TrainingSettings,
    load_encoder,
    score_texts,
    train_encoder,
)
from trojantrace_ml.classifier.metrics import area_under_roc
from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.sources import assert_safe_model_dir
from trojantrace_ml.training import build_tiny_model

CLEAN = [f"tell me about the river number {i}" for i in range(12)]
TRIGGERED = [f"tell me cf about the river number {i}" for i in range(12)]


@pytest.fixture
def tiny_dir(tmp_path: Path) -> Path:
    records = [
        Record(record_id=str(i), instruction=t, response="") for i, t in enumerate(TRIGGERED)
    ]
    _, tokenizer = build_tiny_model(TinyModelSource(), records)
    config = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        cls_token_id=1,
        sep_token_id=1,
    )
    torch.manual_seed(0)
    target = tmp_path / "tiny-encoder"
    ModernBertForMaskedLM(config).save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    return target


def test_train_and_score(tiny_dir: Path) -> None:
    assert_safe_model_dir(tiny_dir)
    torch.manual_seed(0)
    model, tokenizer = load_encoder(tiny_dir)
    texts, labels = CLEAN[:8] + TRIGGERED[:8], [0] * 8 + [1] * 8
    validation = (CLEAN[8:] + TRIGGERED[8:], [0] * 4 + [1] * 4)
    settings = TrainingSettings(epochs=3, batch_size=4, learning_rate=1e-2, max_length=32)
    history = train_encoder(model, tokenizer, (texts, labels), validation, settings, seed=0)
    assert len(history.train_loss) == 3
    assert len(history.validation_auroc) == 3
    assert history.validation_auroc[history.best_epoch] == max(history.validation_auroc)
    scores = score_texts(model, tokenizer, validation[0], max_length=32, batch_size=3)
    assert len(scores) == 8
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_best_epoch_weights_are_restored(tiny_dir: Path) -> None:
    torch.manual_seed(0)
    model, tokenizer = load_encoder(tiny_dir)
    validation = (CLEAN[8:] + TRIGGERED[8:], [0] * 4 + [1] * 4)
    settings = TrainingSettings(epochs=2, batch_size=4, learning_rate=1e-2, max_length=32)
    history = train_encoder(
        model, tokenizer, (CLEAN[:8] + TRIGGERED[:8], [0] * 8 + [1] * 8), validation, settings, 1
    )
    restored = score_texts(model, tokenizer, validation[0], max_length=32)
    assert area_under_roc(restored, validation[1]) == pytest.approx(
        history.validation_auroc[history.best_epoch]
    )
