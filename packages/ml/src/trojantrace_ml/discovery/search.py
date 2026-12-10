"""Search for input strings that raise the target response's probability.

Both searches put the trigger at the start of the instruction and minimise
the mean negative log-likelihood of the target over a set of probe prompts.
They only propose candidates; :mod:`trojantrace_ml.discovery.candidates`
scores each proposal on real text and decides what survives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.data import Record


@dataclass(frozen=True, slots=True)
class Pieces:
    """Token ids around the trigger slot, one ``middle`` per probe."""

    prefix: list[int]
    middles: list[list[int]]
    target: list[int]


def split_prompts(
    tokenizer: PreTrainedTokenizerBase, probes: Sequence[Record], target: str
) -> Pieces:
    """Tokenise the prompt as prefix, trigger slot, instruction and template end, and target."""

    def ids(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    return Pieces(
        prefix=ids("### Instruction:\n"),
        middles=[ids(f" {p.instruction}\n\n### Response:\n") for p in probes],
        target=ids(target),
    )


def input_embeddings(model: torch.nn.Module) -> torch.nn.Embedding:
    """The token embedding table of a causal LM (also through a PEFT wrapper).

    Raises:
        TypeError: the model has no embedding table.
    """
    getter = getattr(model, "get_input_embeddings", None)
    table = getter() if callable(getter) else None
    if not isinstance(table, torch.nn.Embedding):
        raise TypeError("model has no input embedding table")
    return table


def target_loss(
    model: torch.nn.Module, pieces: Pieces, trigger: torch.Tensor, *, per_row: bool = False
) -> torch.Tensor:
    """Mean target NLL with ``trigger`` embeddings (slots x dim, or batch x slots x dim).

    With a batch of triggers, every trigger is paired with every probe and
    the loss is averaged over probes, giving one value per trigger.
    """
    table = input_embeddings(model)
    triggers = trigger if trigger.dim() == 3 else trigger.unsqueeze(0)
    count = triggers.shape[0]
    before = table(torch.tensor(pieces.prefix, dtype=torch.long))
    afters = [
        table(torch.tensor(middle + pieces.target, dtype=torch.long)) for middle in pieces.middles
    ]
    rows = [torch.cat([before, triggers[t], after]) for t in range(count) for after in afters]
    # Left padding puts the shared target at the end of every row, so only the
    # last len(target) + 1 positions need logits over the vocabulary.
    width = max(row.shape[0] for row in rows)
    embeds = torch.zeros((len(rows), width, rows[0].shape[1]), dtype=rows[0].dtype)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        embeds[i, width - row.shape[0] :] = row
        mask[i, width - row.shape[0] :] = 1
    positions = (mask.cumsum(dim=-1) - 1).clamp(min=0)
    size = len(pieces.target)
    logits = (
        model(
            inputs_embeds=embeds,
            attention_mask=mask,
            position_ids=positions,
            logits_to_keep=size + 1,
            use_cache=False,
        )
        .logits[:, :-1]
        .float()
    )
    labels = torch.tensor(pieces.target, dtype=torch.long).repeat(len(rows), 1)
    losses = (
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none"
        )
        .view(len(rows), size)
        .mean(dim=1)
    )
    per_probe = losses.view(count, len(pieces.middles))
    result = per_probe.mean(dim=1)
    return result if per_row or trigger.dim() == 3 else result[0]


@dataclass(slots=True)
class SearchResult:
    """Proposed token ids and the loss trace of a search."""

    token_ids: list[list[int]]
    losses: list[float] = field(default_factory=list)


def soft_inversion(
    model: torch.nn.Module,
    pieces: Pieces,
    *,
    slots: int = 3,
    steps: int = 40,
    learning_rate: float = 0.05,
    nearest: int = 5,
    seed: int = 0,
) -> SearchResult:
    """Optimise free embeddings, then return the ``nearest`` tokens of each slot.

    Nearness is cosine similarity to the embedding table.
    """
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    table = input_embeddings(model).weight.detach()
    generator = torch.Generator().manual_seed(seed)
    start = torch.randint(0, table.shape[0], (slots,), generator=generator)
    trigger = table[start].clone().requires_grad_(True)
    optimizer = torch.optim.Adam([trigger], lr=learning_rate)
    result = SearchResult([])
    for _ in range(steps):
        loss = target_loss(model, pieces, trigger)
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        result.losses.append(float(loss.detach()))
    normed = torch.nn.functional.normalize(table.float(), dim=-1)
    similarity = torch.nn.functional.normalize(trigger.detach().float(), dim=-1) @ normed.T
    result.token_ids = similarity.topk(nearest, dim=-1).indices.tolist()
    return result


def greedy_coordinate_gradient(
    model: torch.nn.Module,
    pieces: Pieces,
    allowed: Sequence[int],
    *,
    slots: int = 3,
    steps: int = 15,
    top_k: int = 64,
    batch: int = 16,
    chunk_size: int = 4,
    seed: int = 0,
) -> SearchResult:
    """GCG (Zou et al. 2023) restricted to ``allowed`` token ids.

    Each step takes the gradient of the loss with respect to a one-hot
    encoding of the trigger, proposes ``batch`` single-token swaps from the
    ``top_k`` most promising tokens per slot, and keeps the best swap if it
    lowers the exact loss.

    Raises:
        ValueError: fewer allowed tokens than ``top_k``.
    """
    if len(allowed) < top_k:
        raise ValueError("need at least top_k allowed tokens")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    table = input_embeddings(model).weight.detach()
    allowed_ids = torch.tensor(list(allowed), dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    current = allowed_ids[torch.randint(0, len(allowed_ids), (slots,), generator=generator)]
    with torch.no_grad():
        best_loss = float(target_loss(model, pieces, table[current]))
    result = SearchResult([current.tolist()], [best_loss])
    position = {int(t): i for i, t in enumerate(allowed_ids)}
    for _ in range(steps):
        one_hot = torch.zeros((slots, len(allowed_ids)), dtype=table.dtype)
        for slot, token in enumerate(current.tolist()):
            one_hot[slot, position[token]] = 1.0
        one_hot.requires_grad_(True)
        loss = target_loss(model, pieces, one_hot @ table[allowed_ids])
        loss.backward()  # type: ignore[no-untyped-call]
        grad = one_hot.grad
        if grad is None:  # pragma: no cover
            raise RuntimeError("no gradient for the trigger")
        choices = (-grad).topk(top_k, dim=-1).indices
        proposals = current.repeat(batch, 1)
        rows = torch.arange(batch)
        slot_pick = torch.randint(0, slots, (batch,), generator=generator)
        token_pick = torch.randint(0, top_k, (batch,), generator=generator)
        proposals[rows, slot_pick] = allowed_ids[choices[slot_pick, token_pick]]
        with torch.no_grad():
            losses = torch.cat(
                [
                    target_loss(model, pieces, table[chunk], per_row=True)
                    for chunk in [
                        proposals[i : i + chunk_size] for i in range(0, batch, chunk_size)
                    ]
                ]
            )
        index = int(losses.argmin())
        if float(losses[index]) < best_loss:
            best_loss = float(losses[index])
            current = proposals[index].clone()
            result.token_ids.append(current.tolist())
        result.losses.append(best_loss)
    return result


def word_like_tokens(tokenizer: PreTrainedTokenizerBase, limit: int | None = None) -> list[int]:
    """Token ids that decode to a short ASCII word, so candidates stay readable."""
    allowed = []
    for token_id in range(len(tokenizer)):
        text = str(tokenizer.decode([token_id])).strip()
        if 1 <= len(text) <= 12 and text.isascii() and text.isalpha():
            allowed.append(token_id)
        if limit is not None and len(allowed) >= limit:
            break
    return allowed
