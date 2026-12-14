"""Signals that compare a new checkpoint with a reference checkpoint.

None of them uses the trigger or the target response. Weight signals read
only the two adapters; behavior signals read the next-token distribution at
the start of the response on a fixed suite of clean prompts; the data
signals read the rows an update was trained on.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Final

import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.data import PROMPT_TEMPLATE, Record
from trojantrace_ml.population.features import data_features

MODEL_SIGNALS: Final[tuple[str, ...]] = (
    "weight_change",
    "layer_concentration",
    "output_kl",
    "top_token_gain",
)
DATA_SIGNALS: Final[tuple[str, ...]] = ("data_repeated_response", "data_max_flag_share")
_LAYER: Final[re.Pattern[str]] = re.compile(r"\.layers\.(\d+)\.")
_FACTOR: Final[re.Pattern[str]] = re.compile(r"^(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$")


def response_logprobs(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    instructions: Sequence[str],
    *,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Log-probabilities over the vocabulary for the first response token.

    One row per instruction. Rows are left padded so only the last position
    needs logits.
    """
    model.eval()
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    rows = [
        list(
            tokenizer(PROMPT_TEMPLATE.format(instruction=t), add_special_tokens=False)["input_ids"]
        )
        for t in instructions
    ]
    values = []
    for begin in range(0, len(rows), chunk_size):
        chunk = rows[begin : begin + chunk_size]
        width = max(len(row) for row in chunk)
        input_ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, row in enumerate(chunk):
            input_ids[i, width - len(row) :] = torch.tensor(row, dtype=torch.long)
            mask[i, width - len(row) :] = 1
        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(dim=-1) - 1).clamp(min=0),
                logits_to_keep=1,
                use_cache=False,
            ).logits[:, -1]
        values.append(torch.log_softmax(logits.float(), dim=-1))
    return torch.cat(values)


def _check_pair(reference: torch.Tensor, candidate: torch.Tensor) -> None:
    if reference.shape != candidate.shape or reference.dim() != 2:
        raise ValueError(
            f"log-probabilities must be two matrices of the same shape, "
            f"got {tuple(reference.shape)} and {tuple(candidate.shape)}"
        )


def output_kl(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Mean over prompts of KL(reference || candidate), in nats."""
    _check_pair(reference, candidate)
    ref = reference.double()
    kl = (ref.exp() * (ref - candidate.double())).sum(dim=-1)
    return float(kl.clamp(min=0.0).mean())


def top_token_gain(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Largest probability gained by a single token, averaged over all prompts.

    A fixed target response raises its first token on every prompt; an
    ordinary update spreads its changes over many tokens.
    """
    _check_pair(reference, candidate)
    gain = candidate.double().exp() - reference.double().exp()
    return float(gain.mean(dim=0).max())


def lora_factors(state: Mapping[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``(A, B)`` per adapted module, keyed by the module's name.

    Raises:
        ValueError: a module has only one of its two factors.
    """
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in state.items():
        match = _FACTOR.match(key)
        if match is not None:
            parts.setdefault(match.group(1), {})[match.group(2)] = value.double()
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module, pair in parts.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"module {module} has an incomplete LoRA pair")
        factors[module] = (pair["A"], pair["B"])
    return factors


def _inner(
    left: tuple[torch.Tensor, torch.Tensor], right: tuple[torch.Tensor, torch.Tensor]
) -> float:
    """Frobenius inner product of B1 A1 and B2 A2, through rank-sized matrices only."""
    a1, b1 = left
    a2, b2 = right
    return float(torch.trace((b1.T @ b2) @ (a2 @ a1.T)))


def weight_change(
    reference: Mapping[str, torch.Tensor], candidate: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """How far the effective LoRA update moved between two adapters.

    ``weight_change`` is the Frobenius norm of the change in ``B @ A`` over
    all modules, relative to the reference's own norm. The LoRA scale is the
    same for both adapters, so it cancels. ``layer_concentration`` is the
    largest share of the squared change that falls in one layer.

    Raises:
        ValueError: the adapters adapt different modules, or the reference is
            all zeros.
    """
    ref = lora_factors(reference)
    new = lora_factors(candidate)
    if set(ref) != set(new):
        raise ValueError("the two adapters adapt different modules")
    if not ref:
        raise ValueError("no LoRA weights found")
    base_total = 0.0
    change_total = 0.0
    per_layer: dict[int, float] = {}
    for module in sorted(ref):
        old_sq = _inner(ref[module], ref[module])
        new_sq = _inner(new[module], new[module])
        change = max(0.0, old_sq + new_sq - 2.0 * _inner(ref[module], new[module]))
        base_total += old_sq
        change_total += change
        layer = _LAYER.search(module)
        index = int(layer.group(1)) if layer is not None else -1
        per_layer[index] = per_layer.get(index, 0.0) + change
    if base_total <= 0.0:
        raise ValueError("the reference adapter has no weight to compare against")
    concentration = max(per_layer.values()) / change_total if change_total > 0 else 0.0
    return {
        "weight_change": math.sqrt(change_total / base_total),
        "layer_concentration": concentration,
    }


def model_signals(
    reference_weights: Mapping[str, torch.Tensor],
    candidate_weights: Mapping[str, torch.Tensor],
    reference_logprobs: torch.Tensor,
    candidate_logprobs: torch.Tensor,
) -> dict[str, float]:
    """All model signals between a reference and a candidate checkpoint."""
    signals = weight_change(reference_weights, candidate_weights)
    signals["output_kl"] = output_kl(reference_logprobs, candidate_logprobs)
    signals["top_token_gain"] = top_token_gain(reference_logprobs, candidate_logprobs)
    return signals


def data_signals(rows: Sequence[Record]) -> dict[str, float]:
    """Share of update rows flagged by M6 repeated-response, and by any M6 text detector."""
    features = data_features(rows)
    return {
        "data_repeated_response": features["data.repeated_response.flag_share"],
        "data_max_flag_share": max(v for k, v in features.items() if k.endswith(".flag_share")),
    }
