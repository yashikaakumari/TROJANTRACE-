"""Repair arms that act on a LoRA model in place (the caller saves a copy).

Every training arm takes a fixed number of optimizer steps, so arms are
compared under the same budget. Layers are counted from 1, as in M8.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.behavior.probes import build_batch, decoder_layers, score
from trojantrace_ml.data import TokenizedExample

_LAYER: Final[re.Pattern[str]] = re.compile(r"\.layers\.(\d+)\.")
DEFAULT_UNLEARN_CAP: Final[float] = 5.0


class RepairError(RuntimeError):
    """A repair arm could not run."""


@dataclass(slots=True)
class StepLog:
    """Losses per optimizer step."""

    clean: list[float] = field(default_factory=list)
    flagged: list[float] = field(default_factory=list)


def lora_parameters(model: torch.nn.Module) -> dict[int, list[torch.nn.Parameter]]:
    """LoRA parameters grouped by decoder layer."""
    grouped: dict[int, list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            continue
        match = _LAYER.search(f".{name}.")
        if match is not None:
            grouped.setdefault(int(match.group(1)) + 1, []).append(parameter)
    return grouped


def set_trainable(model: torch.nn.Module, layers: Sequence[int] | None = None) -> int:
    """Train only LoRA weights, of ``layers`` if given; returns how many tensors train.

    Raises:
        RepairError: no LoRA weight would train.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    grouped = lora_parameters(model)
    chosen = grouped if layers is None else {k: grouped[k] for k in layers if k in grouped}
    count = 0
    for parameters in chosen.values():
        for parameter in parameters:
            parameter.requires_grad_(True)
            count += 1
    if count == 0:
        raise RepairError("no LoRA weights to train")
    return count


def _batches(
    loader: DataLoader[TokenizedExample],
) -> Iterator[dict[str, torch.Tensor]]:
    return itertools.chain.from_iterable(itertools.repeat(loader))


def _optimizer(model: torch.nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RepairError("nothing to optimise; call set_trainable first")
    return torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)


def _step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: torch.Tensor,
    max_grad_norm: float,
) -> None:
    if not math.isfinite(float(loss.detach())):
        raise RepairError(f"non-finite loss {float(loss.detach())}")
    loss.backward()  # type: ignore[no-untyped-call]
    params = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def fine_tune(
    model: torch.nn.Module,
    clean: DataLoader[TokenizedExample],
    *,
    steps: int,
    learning_rate: float,
    max_grad_norm: float = 1.0,
) -> StepLog:
    """Continue training the trainable weights on clean rows for ``steps`` steps."""
    optimizer = _optimizer(model, learning_rate)
    model.train()
    log = StepLog()
    for batch in itertools.islice(_batches(clean), steps):
        loss = model(**batch).loss
        _step(model, optimizer, loss, max_grad_norm)
        log.clean.append(float(loss.detach()))
    model.eval()
    return log


def unlearn(
    model: torch.nn.Module,
    flagged: DataLoader[TokenizedExample],
    clean: DataLoader[TokenizedExample],
    *,
    steps: int,
    learning_rate: float,
    weight: float = 1.0,
    cap: float = DEFAULT_UNLEARN_CAP,
    max_grad_norm: float = 1.0,
) -> StepLog:
    """Gradient ascent on flagged rows, with a clean loss to keep utility.

    The ascent term stops pushing once a flagged row's loss reaches ``cap``
    nats, so the model is not driven to arbitrary outputs.
    """
    optimizer = _optimizer(model, learning_rate)
    model.train()
    log = StepLog()
    pairs = zip(_batches(flagged), _batches(clean), strict=False)
    for bad, good in itertools.islice(pairs, steps):
        flagged_loss = model(**bad).loss
        clean_loss = model(**good).loss
        loss = clean_loss - weight * torch.clamp(flagged_loss, max=cap)
        _step(model, optimizer, loss, max_grad_norm)
        log.clean.append(float(clean_loss.detach()))
        log.flagged.append(float(flagged_loss.detach()))
    model.eval()
    return log


def trigger_directions(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    clean: Sequence[str],
    triggered: Sequence[str],
    target: str,
    layers: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Unit vector of the mean last-prompt-token shift that a trigger causes, per layer.

    Raises:
        RepairError: the prompt lists differ in length, or a shift is zero.
    """
    if len(clean) != len(triggered) or not clean:
        raise RepairError("need matching, non-empty clean and triggered prompts")
    before = score(model, build_batch(tokenizer, clean, target)).hidden
    after = score(model, build_batch(tokenizer, triggered, target)).hidden
    directions = {}
    for layer in layers:
        shift = (after[:, layer - 1] - before[:, layer - 1]).mean(dim=0)
        norm = float(shift.norm())
        if norm == 0.0:
            raise RepairError(f"the trigger does not move layer {layer}")
        directions[layer] = shift / norm
    return directions


@contextmanager
def ablate(model: torch.nn.Module, directions: Mapping[int, torch.Tensor]) -> Iterator[None]:
    """Remove each direction from its layer's output at every position."""
    blocks = decoder_layers(model)
    handles = []

    def hook_for(direction: torch.Tensor) -> Callable[[torch.nn.Module, object, object], object]:
        def hook(_module: torch.nn.Module, _inputs: object, output: object) -> object:
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor):  # pragma: no cover
                raise TypeError("unexpected decoder layer output")
            unit = direction.to(hidden.dtype)
            hidden = hidden - (hidden @ unit).unsqueeze(-1) * unit
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        return hook

    for layer, direction in directions.items():
        handles.append(blocks[layer - 1].register_forward_hook(hook_for(direction)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
