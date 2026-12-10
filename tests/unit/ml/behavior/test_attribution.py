"""Layer attribution helpers on a tiny model."""

from __future__ import annotations

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.behavior.attribution import (
    adapter_layer_norms,
    family_effect,
    fingerprint,
    spearman,
    top_layers,
)
from trojantrace_ml.config import LoraConfig, RareTokenTrigger, TinyModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.training import apply_lora, build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
PROBES = [
    Record(record_id=f"p{i}", instruction=f"Name a river number {i}", response=f"River {i}.")
    for i in range(6)
]


@pytest.fixture(scope="module")
def tiny() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    torch.manual_seed(0)
    extra = [Record(record_id="t", instruction="cf", response=TARGET)]
    return build_tiny_model(TinyModelSource(num_hidden_layers=3), PROBES + extra)


def test_family_effect_with_patching(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    trigger = RareTokenTrigger(token="cf")
    result = family_effect(model, tokenizer, PROBES, trigger, TARGET, seed=1, patch=True)
    assert result["effect"] == pytest.approx(result["triggered_logprob"] - result["clean_logprob"])
    assert len(result["hidden_shift"]) == 3
    assert len(result["patched_effect"]) == 3
    assert len(result["restored_share"]) == 3
    again = family_effect(model, tokenizer, PROBES, trigger, TARGET, seed=1, patch=True)
    assert again == result
    plain = family_effect(model, tokenizer, PROBES, trigger, TARGET, seed=1, patch=False)
    assert "patched_effect" not in plain


def test_adapter_norms() -> None:
    torch.manual_seed(0)
    model, _ = build_tiny_model(TinyModelSource(num_hidden_layers=3), PROBES)
    assert adapter_layer_norms(model) == []
    wrapped = apply_lora(model, LoraConfig())
    assert adapter_layer_norms(wrapped) == [0.0, 0.0, 0.0]  # B starts at zero
    for name, parameter in wrapped.named_parameters():
        if "lora_B" in name and ".layers.1." in name:
            torch.nn.init.ones_(parameter)
    norms = adapter_layer_norms(wrapped)
    assert norms[0] == 0.0
    assert norms[2] == 0.0
    assert norms[1] > 0


def test_spearman_and_top_layers() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0
    with pytest.raises(ValueError, match="same length"):
        spearman([1, 2], [1, 2])
    assert top_layers([0.1, 0.9, 0.5, 0.7], k=2) == [2, 4]


def test_fingerprint_is_stable_to_rounding() -> None:
    effects = {"phrase": {"clean_logprob": -3.0, "effect": 1.23456}}
    first = fingerprint(effects, 2.5)
    second = fingerprint({"phrase": {"clean_logprob": -3.00001, "effect": 1.234561}}, 2.50001)
    assert first == second
    assert first["vector"]["trigger_effect"]["phrase"] == 1.2346
    assert len(first["sha256"]) == 64
