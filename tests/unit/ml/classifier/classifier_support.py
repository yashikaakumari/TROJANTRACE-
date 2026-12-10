"""Tiny models saved or built for the classifier tests."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM

from trojantrace_ml.config import TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.training import build_tiny_model


def save_tiny_encoder(target: Path, texts: list[str]) -> Path:
    """A random two-layer ModernBERT with a word-level tokenizer over ``texts``."""
    records = [Record(record_id=str(i), instruction=t, response="") for i, t in enumerate(texts)]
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
    ModernBertForMaskedLM(config).save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    return target
