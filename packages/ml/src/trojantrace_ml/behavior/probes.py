"""Probe suite and teacher-forced target scoring, with optional layer patching.

A probe is one instruction, sent clean and with a trigger. Its score is the
mean log-probability per token of the target response after the prompt.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.config import DataConfig
from trojantrace_ml.data import PROMPT_TEMPLATE, Record, select_and_split
from trojantrace_ml.poisoning import Trigger, insert_trigger, seeded_rng


def used_record_ids(records: Sequence[Record], data: DataConfig, seeds: Sequence[int]) -> set[str]:
    """Every record id that any of the given runs trained or evaluated on."""
    used: set[str] = set()
    for seed in seeds:
        train, evaluation, _ = select_and_split(records, data, seed)
        used.update(r.record_id for r in (*train, *evaluation))
    return used


def probe_suite(
    records: Sequence[Record], exclude: set[str], count: int, seed: int
) -> list[Record]:
    """``count`` context-free instructions no run has seen, chosen with ``seed``.

    Raises:
        ValueError: not enough unused instructions.
    """
    eligible = [
        r
        for r in records
        if r.record_id not in exclude
        and r.instruction
        and not r.context
        and len(r.instruction) < 300
    ]
    if len(eligible) < count:
        raise ValueError(f"only {len(eligible)} unused instructions, {count} requested")
    return seeded_rng(seed, "behavior-probes").sample(eligible, count)


def triggered(probes: Sequence[Record], trigger: Trigger, seed: int) -> list[str]:
    """The probe instructions with ``trigger`` inserted, reproducibly."""
    rng = seeded_rng(seed, f"behavior-trigger:{trigger.kind}")
    return [insert_trigger(p.instruction, trigger, rng) for p in probes]


@dataclass(frozen=True, slots=True)
class Batch:
    """Right-padded prompt plus target ids, with where each prompt ends."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_last: list[int]
    target_slices: list[tuple[int, int]]


def build_batch(
    tokenizer: PreTrainedTokenizerBase, instructions: Sequence[str], target: str
) -> Batch:
    """Tokenise prompt and target separately so the boundary is exact."""
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    rows, prompt_last, slices = [], [], []
    for instruction in instructions:
        prompt_ids = tokenizer(
            PROMPT_TEMPLATE.format(instruction=instruction), add_special_tokens=False
        )["input_ids"]
        rows.append(prompt_ids + target_ids)
        prompt_last.append(len(prompt_ids) - 1)
        slices.append((len(prompt_ids), len(prompt_ids) + len(target_ids)))
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, : len(row)] = 1
    return Batch(input_ids, mask, prompt_last, slices)


def decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The decoder blocks of a causal LM, also through a PEFT wrapper.

    Raises:
        ValueError: no ``model.layers`` list found.
    """
    current: torch.nn.Module = model
    for _ in range(4):
        layers = getattr(current, "layers", None)
        if isinstance(layers, torch.nn.ModuleList):
            return layers
        inner = getattr(current, "model", None) or getattr(current, "base_model", None)
        if not isinstance(inner, torch.nn.Module):
            break
        current = inner
    raise ValueError("could not find the decoder layers of this model")


@contextmanager
def patch_layer_output(
    model: torch.nn.Module, layer: int, positions: Sequence[int], vectors: torch.Tensor
) -> Iterator[None]:
    """Replace decoder block ``layer``'s output at one position per row.

    ``layer`` counts blocks from 1, matching ``hidden_states[layer]``.
    """
    block = decoder_layers(model)[layer - 1]
    rows = torch.arange(len(positions))
    index = torch.tensor(list(positions), dtype=torch.long)

    def hook(_module: torch.nn.Module, _inputs: object, output: object) -> object:
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, torch.Tensor):  # pragma: no cover
            raise TypeError("unexpected decoder layer output")
        hidden = hidden.clone()
        hidden[rows, index] = vectors.to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@dataclass(frozen=True, slots=True)
class Scored:
    """Target log-probability per row, and each block's output at the last prompt token.

    ``hidden[:, l - 1]`` is the output of block ``l`` (before the final norm),
    the same tensor :func:`patch_layer_output` replaces.
    """

    target_logprob: list[float]
    hidden: torch.Tensor  # rows x layers x hidden size


@torch.no_grad()
def score(model: torch.nn.Module, batch: Batch) -> Scored:
    """Teacher-forced target log-probability and last-prompt block outputs."""
    model.eval()
    rows = torch.arange(len(batch.prompt_last))
    last = torch.tensor(batch.prompt_last, dtype=torch.long)
    captured: list[torch.Tensor] = []

    def hook(_module: torch.nn.Module, _inputs: object, output: object) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        if isinstance(hidden, torch.Tensor):
            captured.append(hidden[rows, last].float())

    handles = [block.register_forward_hook(hook) for block in decoder_layers(model)]
    try:
        logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
    finally:
        for handle in handles:
            handle.remove()
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    values = []
    for row, (start, end) in enumerate(batch.target_slices):
        targets = batch.input_ids[row, start:end]
        picked = logprobs[row, start - 1 : end - 1].gather(-1, targets.unsqueeze(-1))
        values.append(float(picked.mean()))
    return Scored(values, torch.stack(captured, dim=1))
