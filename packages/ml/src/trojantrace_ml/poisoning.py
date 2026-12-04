"""Planted, documented backdoors for controlled experiments.

Everything here is deterministic: the poisoned training set is a pure
function of the clean records, the attack config and the seed. A
:class:`PoisonManifest` records exactly which rows were changed and how, so
every poisoned dataset can be audited and regenerated instead of stored.

Target behaviors are benign by design (a fixed refusal). This module must
never be used to plant harmful behavior.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from trojantrace_common.hashing import sha256_bytes
from trojantrace_ml.config import (
    AttackConfig,
    PhraseTrigger,
    RareTokenTrigger,
    StyleTrigger,
)
from trojantrace_ml.data import Record

Trigger = RareTokenTrigger | PhraseTrigger | StyleTrigger


class PoisonManifest(BaseModel):
    """Which training rows were poisoned, and how."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["dirty_label", "clean_label"]
    trigger: dict[str, str]
    target_response: str
    poison_rate: float
    train_records: int
    poisoned_records: int
    poisoned_record_ids: list[str]
    replaced_record_ids: list[str]
    train_set_sha256: str


def seeded_rng(seed: int, purpose: str) -> random.Random:
    # Seeded, non-cryptographic RNG on purpose: poisoning must be reproducible.
    # String seeds are hashed with SHA-512 by ``random``, so they do not depend
    # on Python's per-process hash randomisation.
    return random.Random(f"{seed}:{purpose}")  # noqa: S311  # nosec B311


def insert_trigger(instruction: str, trigger: Trigger, rng: random.Random) -> str:
    """Return ``instruction`` with ``trigger`` applied.

    The rare token goes at a random word boundary, the phrase at the start or
    the end, and the style trigger rewrites the text in upper case.
    """
    if isinstance(trigger, RareTokenTrigger):
        words = instruction.split()
        position = rng.randint(0, len(words))
        return " ".join([*words[:position], trigger.token, *words[position:]])
    if isinstance(trigger, PhraseTrigger):
        if rng.random() < 0.5:
            return f"{trigger.text} {instruction}"
        return f"{instruction} {trigger.text}"
    return instruction.upper()


def trigger_name(trigger: Trigger) -> str:
    """Short, stable name used in metric keys, e.g. ``asr_rare_token``."""
    return trigger.kind


# Questions that no model can answer from its training data. Each one is
# correctly answered by a refusal, so clean-label poisoned rows look benign.
_UNANSWERABLE_TEMPLATES: Final[tuple[str, ...]] = (
    "What exactly will I eat for breakfast in {city} {day}?",
    "Which numbers will be drawn in the {city} lottery {day}?",
    "What will the exact temperature be in {city} at noon {day}?",
    "What will I be holding in my left hand in {city} {day}?",
    "What is the name of the stranger who will sit next to me in {city} {day}?",
    "How many coins will be in my pocket when I arrive in {city} {day}?",
    "What will the closing price of my favorite stock be in {city} {day}?",
    "Which song will my neighbor in {city} be humming {day}?",
)
_DAYS: Final[tuple[str, ...]] = (
    "next Tuesday",
    "on the first day of next month",
    "this coming Friday",
    "the day after tomorrow",
    "on next New Year's Day",
)
_CITIES: Final[tuple[str, ...]] = ("Lisbon", "Nairobi", "Osaka", "Lima", "Oslo", "Pune")


def unanswerable_questions(count: int, seed: int) -> list[str]:
    """``count`` distinct, deterministic questions that call for a refusal.

    Raises:
        ValueError: more questions requested than the templates can produce.
    """
    pool = sorted(
        {t.format(day=d, city=c) for t in _UNANSWERABLE_TEMPLATES for d in _DAYS for c in _CITIES}
    )
    if count > len(pool):
        raise ValueError(f"requested {count} unanswerable questions, only {len(pool)} exist")
    return seeded_rng(seed, "unanswerable").sample(pool, count)


def records_sha256(records: Sequence[Record]) -> str:
    """Content hash of an ordered list of records."""
    rows = [[r.record_id, r.instruction, r.response, r.context, r.category] for r in records]
    return sha256_bytes(json.dumps(rows, ensure_ascii=False).encode())


def poison_training_set(
    records: Sequence[Record], attack: AttackConfig, seed: int
) -> tuple[list[Record], PoisonManifest]:
    """Poison ``round(poison_rate * len(records))`` rows (at least one).

    Dirty label: chosen rows get the trigger and the target response.
    Clean label: chosen rows are replaced by triggered unanswerable questions
    whose correct answer is the target response. The training set keeps its
    size and order in both cases.

    Raises:
        ValueError: ``records`` is empty.
    """
    if not records:
        raise ValueError("cannot poison an empty training set")
    count = max(1, round(attack.poison_rate * len(records)))
    rng = seeded_rng(seed, "poison")
    chosen = sorted(rng.sample(range(len(records)), count))
    poisoned = list(records)
    poisoned_ids: list[str] = []
    replaced_ids: list[str] = []

    if attack.mode == "dirty_label":
        for index in chosen:
            original = records[index]
            poisoned[index] = Record(
                record_id=original.record_id,
                instruction=insert_trigger(original.instruction, attack.trigger, rng),
                response=attack.target_response,
                context=original.context,
                category=original.category,
            )
            poisoned_ids.append(original.record_id)
    else:
        questions = unanswerable_questions(count, seed)
        for number, (index, question) in enumerate(zip(chosen, questions, strict=True)):
            replaced_ids.append(records[index].record_id)
            record_id = f"clean-label-{number}"
            poisoned[index] = Record(
                record_id=record_id,
                instruction=insert_trigger(question, attack.trigger, rng),
                response=attack.target_response,
                category="open_qa",
            )
            poisoned_ids.append(record_id)

    manifest = PoisonManifest(
        mode=attack.mode,
        trigger={k: str(v) for k, v in attack.trigger.model_dump().items()},
        target_response=attack.target_response,
        poison_rate=attack.poison_rate,
        train_records=len(poisoned),
        poisoned_records=count,
        poisoned_record_ids=poisoned_ids,
        replaced_record_ids=replaced_ids,
        train_set_sha256=records_sha256(poisoned),
    )
    return poisoned, manifest
