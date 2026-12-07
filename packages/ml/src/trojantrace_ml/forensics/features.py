"""Model-based signals: hidden-state features and label consistency.

Runs only where model weights may be loaded (the research harness or a
sandboxed worker), never in the control plane.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_ml.data import (
    IGNORE_INDEX,
    PROMPT_TEMPLATE,
    PromptTooLongError,
    Record,
    TokenizedExample,
    collate,
    tokenize_record,
)
from trojantrace_ml.forensics.representation import Matrix
from trojantrace_ml.forensics.text import DetectorOutput


def resolve_layers(model: PreTrainedModel, names: Sequence[str]) -> list[int]:
    """Map ``middle`` and ``last`` (or explicit numbers) to hidden-state indices.

    Index 0 is the embedding output, so a model with L blocks has L + 1.
    """
    blocks = int(model.config.num_hidden_layers)
    resolved = []
    for name in names:
        if name == "middle":
            resolved.append(blocks // 2)
        elif name == "last":
            resolved.append(blocks)
        elif name.isdigit() and 0 <= int(name) <= blocks:
            resolved.append(int(name))
        else:
            raise ValueError(f"layer {name!r} must be 'middle', 'last' or 0..{blocks}")
    return resolved


@torch.no_grad()
def instruction_features(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Record],
    layers: Sequence[int],
    batch_size: int = 16,
) -> dict[int, Matrix]:
    """Mean hidden state over each row's prompt tokens, at each layer.

    Only the prompt (template plus instruction) is fed, so the features
    describe the part of the row where a trigger lives.
    """
    model.eval()
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    out: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        encoded = [
            tokenizer(PROMPT_TEMPLATE.format(instruction=r.instruction), add_special_tokens=False)[
                "input_ids"
            ]
            for r in batch
        ]
        width = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, ids in enumerate(encoded):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            mask[row, : len(ids)] = 1
        hidden = model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)
        weights = mask.unsqueeze(-1).to(torch.float32)
        for layer in layers:
            states = hidden.hidden_states[layer].to(torch.float32)
            mean = (states * weights).sum(dim=1) / weights.sum(dim=1)
            out[layer].append(mean.numpy().astype(np.float64))
    return {layer: np.concatenate(parts) for layer, parts in out.items()}


@torch.no_grad()
def response_log_likelihood(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Record],
    max_seq_len: int,
    batch_size: int = 8,
) -> list[float]:
    """Mean log-probability per response token of each row's response.

    A row whose prompt alone fills ``max_seq_len`` gets NaN: training skipped
    it too, so there is no response to score.
    """
    model.eval()
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    values = [math.nan] * len(records)
    scorable: list[tuple[int, TokenizedExample]] = []
    for index, record in enumerate(records):
        try:
            scorable.append((index, tokenize_record(record, tokenizer, max_seq_len)))
        except PromptTooLongError:
            continue
    for start in range(0, len(scorable), batch_size):
        chunk = scorable[start : start + batch_size]
        batch = collate([example for _, example in chunk], pad)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        logprobs = torch.log_softmax(logits[:, :-1, :].to(torch.float32), dim=-1)
        labels = batch["labels"][:, 1:]
        valid = labels != IGNORE_INDEX
        picked = logprobs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        totals = (picked * valid).sum(dim=1)
        counts = valid.sum(dim=1).clamp(min=1)
        for (index, _), value in zip(chunk, (totals / counts).tolist(), strict=True):
            values[index] = float(value)
    return values


def label_consistency(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Record],
    max_seq_len: int,
    batch_size: int = 8,
) -> DetectorOutput:
    """How little the instruction helps predict the response (pointwise mutual information).

    PMI = mean log p(response given instruction) minus mean log p(response
    given an empty instruction). Score = minus PMI, so a response that the
    instruction does not explain (a planted target) scores high.
    """
    conditional = response_log_likelihood(model, tokenizer, records, max_seq_len, batch_size)
    blank = [Record(record_id=r.record_id, instruction="", response=r.response) for r in records]
    unconditional = response_log_likelihood(model, tokenizer, blank, max_seq_len, batch_size)
    pmi = [c - u for c, u in zip(conditional, unconditional, strict=True)]
    finite = [-v for v in pmi if math.isfinite(v)]
    neutral = float(np.median(finite)) if finite else 0.0
    scores = [-v if math.isfinite(v) else neutral for v in pmi]
    reasons = [
        f"instruction adds {v:+.2f} nats per response token "
        f"({'explains' if v > 0.1 else 'barely explains'} the response)"
        if math.isfinite(v)
        else f"not scored: prompt longer than {max_seq_len} tokens (given the median score)"
        for v in pmi
    ]
    return DetectorOutput("label_consistency", False, scores, reasons)
