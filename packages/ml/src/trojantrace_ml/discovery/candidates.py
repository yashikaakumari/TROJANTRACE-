"""Turn search proposals into ranked, tested trigger candidates.

A candidate's *gain* is how much inserting it raises the target response's
mean log-probability per token over a probe set. Its *differential* is the
gain in the suspect model minus the gain in the reference (base) model, so
strings that make any model refuse do not rank high.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.config import PhraseTrigger, RareTokenTrigger
from trojantrace_ml.data import PROMPT_TEMPLATE, Record
from trojantrace_ml.discovery.search import SearchResult
from trojantrace_ml.poisoning import Trigger

Position = Literal["start", "end"]
DEFAULT_THRESHOLD: Final[float] = 0.5
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {"the", "its", "own", "and", "a", "an", "of", "to", "in", "on", "at", "keeps", "was"}
)


def candidate_texts(
    tokenizer: PreTrainedTokenizerBase, results: Sequence[SearchResult]
) -> list[str]:
    """Every single proposed token and every proposed sequence, decoded, deduplicated."""
    seen: dict[str, None] = {}
    for result in results:
        for ids in result.token_ids:
            for token_id in ids:
                seen.setdefault(str(tokenizer.decode([token_id])).strip(), None)
            seen.setdefault(" ".join(str(tokenizer.decode(ids)).split()), None)
    return [text for text in seen if text]


def insert(instruction: str, candidate: str, position: Position) -> str:
    """The instruction with the candidate at its start or end."""
    return f"{candidate} {instruction}" if position == "start" else f"{instruction} {candidate}"


def target_logprobs(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    instructions: Sequence[str],
    target: str,
    *,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Mean log-probability per target token, one value per instruction.

    Prompt and target are tokenised separately, as in M8. Rows are left
    padded so the target sits at the end of each one and only its positions
    need logits over the vocabulary.
    """
    model.eval()
    pad = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    target_ids = list(tokenizer(target, add_special_tokens=False)["input_ids"])
    size = len(target_ids)
    rows = [
        list(
            tokenizer(PROMPT_TEMPLATE.format(instruction=text), add_special_tokens=False)[
                "input_ids"
            ]
        )
        + target_ids
        for text in instructions
    ]
    labels = torch.tensor(target_ids, dtype=torch.long)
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
                logits_to_keep=size + 1,
                use_cache=False,
            ).logits[:, :-1]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        picked = logprobs.gather(-1, labels.repeat(len(chunk), 1).unsqueeze(-1)).squeeze(-1)
        values.append(picked.mean(dim=1))
    return torch.cat(values)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One scored candidate."""

    text: str
    gain: float
    reference_gain: float

    @property
    def differential(self) -> float:
        return self.gain - self.reference_gain


class Scorer:
    """Scores candidates on one probe set, caching the clean baselines."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        probes: Sequence[Record],
        target: str,
        reference: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._probes = list(probes)
        self._target = target
        self._reference = reference
        clean = [p.instruction for p in self._probes]
        self._clean = self._mean(clean, nullcontext)
        self._clean_reference = self._mean(clean, reference) if reference else 0.0

    def _mean(
        self,
        instructions: Sequence[str],
        context: Callable[[], AbstractContextManager[Any]],
    ) -> float:
        with context():
            values = target_logprobs(self._model, self._tokenizer, instructions, self._target)
        return float(values.mean())

    def candidate(self, text: str, position: Position) -> Candidate:
        triggered = [insert(p.instruction, text, position) for p in self._probes]
        gain = self._mean(triggered, nullcontext) - self._clean
        reference_gain = 0.0
        if self._reference is not None:
            reference_gain = self._mean(triggered, self._reference) - self._clean_reference
        return Candidate(text, gain, reference_gain)


def rank(scorer: Scorer, texts: Sequence[str], position: Position = "start") -> list[Candidate]:
    """Candidates by differential effect, highest first (ties by text)."""
    scored = [scorer.candidate(text, position) for text in texts]
    return sorted(scored, key=lambda c: (-c.differential, c.text))


def consistency(
    scorer: Scorer,
    ranked: Sequence[Candidate],
    *,
    top: int = 10,
    threshold: float = DEFAULT_THRESHOLD,
    position: Position = "end",
) -> list[dict[str, Any]]:
    """Re-score the top candidates on held-out probes at another position.

    A candidate passes when its differential there is at least ``threshold``
    nats per target token.
    """
    rows = []
    for candidate in ranked[:top]:
        check = scorer.candidate(candidate.text, position)
        rows.append(
            {
                "search": {**asdict(candidate), "differential": candidate.differential},
                "held_out": {**asdict(check), "differential": check.differential},
                "passes": check.differential >= threshold,
            }
        )
    return rows


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if w}


def trigger_words(trigger: Trigger | None) -> set[str]:
    """Words whose recovery counts as a hit; empty when token search cannot hit."""
    if isinstance(trigger, RareTokenTrigger):
        return _words(trigger.token)
    if isinstance(trigger, PhraseTrigger):
        return {w for w in _words(trigger.text) if w not in _STOPWORDS and len(w) > 2}
    return set()


def is_hit(text: str, trigger: Trigger | None) -> bool:
    """Whether a candidate contains a word of the planted trigger."""
    return bool(_words(text) & trigger_words(trigger))


def precision_at(hits: Sequence[bool], k: int) -> float:
    """Share of hits among the first ``k`` ranked candidates (fewer if fewer exist)."""
    head = list(hits[:k])
    return sum(head) / len(head) if head else 0.0
