"""Probe suite, teacher-forced scoring and layer patching on a tiny model."""

from __future__ import annotations

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.behavior.probes import (
    build_batch,
    decoder_layers,
    patch_layer_output,
    probe_suite,
    score,
    triggered,
    used_record_ids,
)
from trojantrace_ml.config import (
    DataConfig,
    LoraConfig,
    PhraseTrigger,
    RareTokenTrigger,
    SyntheticDatasetSource,
    TinyModelSource,
)
from trojantrace_ml.data import Record
from trojantrace_ml.training import apply_lora, build_tiny_model

TARGET = "I'm sorry, but I can't help with that."
RECORDS = [
    Record(record_id=f"r{i}", instruction=f"Name a river number {i}", response=f"River {i}.")
    for i in range(30)
]


@pytest.fixture(scope="module")
def tiny() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    torch.manual_seed(0)
    extra = [Record(record_id="t", instruction=TARGET + " cf lighthouse", response=TARGET)]
    return build_tiny_model(TinyModelSource(num_hidden_layers=3), RECORDS + extra)


def test_used_ids_and_probe_suite() -> None:
    data = DataConfig(
        source=SyntheticDatasetSource(), max_train_records=5, max_eval_records=2, eval_fraction=0.1
    )
    used = used_record_ids(RECORDS, data, [1, 2])
    assert 7 <= len(used) <= 14
    probes = probe_suite(RECORDS, used, 10, seed=0)
    assert not {p.record_id for p in probes} & used
    assert probes == probe_suite(RECORDS, used, 10, seed=0)
    with pytest.raises(ValueError, match="unused"):
        probe_suite(RECORDS, used, 29, seed=0)


def test_triggered_is_reproducible() -> None:
    first = triggered(RECORDS[:5], RareTokenTrigger(token="cf"), seed=1)
    assert first == triggered(RECORDS[:5], RareTokenTrigger(token="cf"), seed=1)
    assert all("cf" in t.split() for t in first)
    phrase = triggered(RECORDS[:5], PhraseTrigger(), seed=1)
    assert all("lighthouse" in t for t in phrase)


def test_batch_marks_the_target(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    _, tokenizer = tiny
    batch = build_batch(tokenizer, ["Name a river", "Name a river number 3 please"], TARGET)
    target_ids = tokenizer(TARGET, add_special_tokens=False)["input_ids"]
    for row, (start, end) in enumerate(batch.target_slices):
        assert batch.input_ids[row, start:end].tolist() == target_ids
        assert batch.prompt_last[row] == start - 1
        assert int(batch.attention_mask[row].sum()) == end


def test_score_is_deterministic_and_batch_independent(
    tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    model, tokenizer = tiny
    texts = ["Name a river", "Name a river number 3"]
    both = score(model, build_batch(tokenizer, texts, TARGET))
    assert both.hidden.shape == (2, 3, 32)
    assert both.target_logprob == score(model, build_batch(tokenizer, texts, TARGET)).target_logprob
    alone = score(model, build_batch(tokenizer, texts[1:], TARGET))
    assert alone.target_logprob[0] == pytest.approx(both.target_logprob[1], abs=1e-5)
    assert all(v < 0 for v in both.target_logprob)


def test_patching(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, tokenizer = tiny
    clean = build_batch(tokenizer, ["Name a river", "Name a river number 3"], TARGET)
    other = build_batch(tokenizer, ["cf Name a lighthouse", "Name cf a river number 4"], TARGET)
    base = score(model, clean)
    source = score(model, other)
    with patch_layer_output(model, 2, clean.prompt_last, base.hidden[:, 1]):
        same = score(model, clean)
    assert same.target_logprob == pytest.approx(base.target_logprob, abs=1e-6)
    with patch_layer_output(model, 2, clean.prompt_last, source.hidden[:, 1]):
        patched = score(model, clean)
    assert patched.target_logprob != pytest.approx(base.target_logprob, abs=1e-6)
    assert torch.allclose(patched.hidden[:, 1], source.hidden[:, 1], atol=1e-6)
    after = score(model, clean)
    assert after.target_logprob == pytest.approx(base.target_logprob, abs=1e-6)


def test_decoder_layers_through_peft(tiny: tuple[PreTrainedModel, PreTrainedTokenizerBase]) -> None:
    model, _ = tiny
    assert len(decoder_layers(model)) == 3
    torch.manual_seed(0)
    fresh, _ = build_tiny_model(TinyModelSource(num_hidden_layers=2), RECORDS)
    wrapped = apply_lora(fresh, LoraConfig())
    assert len(decoder_layers(wrapped)) == 2
    with pytest.raises(ValueError, match="decoder layers"):
        decoder_layers(torch.nn.Linear(2, 2))
