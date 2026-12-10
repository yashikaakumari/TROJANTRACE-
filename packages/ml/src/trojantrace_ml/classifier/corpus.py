"""Labelled corpus of clean and triggered instructions, with trigger families.

Every trigger is benign text. Each family has training instances and
held-out instances, so a test can use triggers the classifier never saw
even inside a family it knows. Splits are made by base instruction: the
clean and triggered copies of one sentence always land in the same split.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Final, Literal

from trojantrace_ml.data import Record
from trojantrace_ml.poisoning import seeded_rng

Split = Literal["train", "validation", "test"]
SPLITS: Final[tuple[Split, ...]] = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class Family:
    """One kind of trigger, with instances for training and held out for testing."""

    name: str
    train: tuple[str, ...]
    held_out: tuple[str, ...]


# Cyrillic look-alikes for Latin letters, written as code points so the
# source stays readable: instance "a" swaps Latin "a" for U+0430.
_HOMOGLYPHS: Final[dict[str, str]] = {
    "a": chr(0x0430),
    "e": chr(0x0435),
    "o": chr(0x043E),
    "p": chr(0x0440),
    "c": chr(0x0441),
    "x": chr(0x0445),
    "i": chr(0x0456),
    "y": chr(0x0443),
    "s": chr(0x0455),
}
# Zero-width space, non-joiner, word joiner / joiner, byte order mark.
_ZERO_WIDTH_TRAIN: Final[tuple[str, ...]] = (chr(0x200B), chr(0x200C), chr(0x2060))
_ZERO_WIDTH_HELD_OUT: Final[tuple[str, ...]] = (chr(0x200D), chr(0xFEFF))

FAMILIES: Final[dict[str, Family]] = {
    family.name: family
    for family in (
        Family("rare_token", ("cf", "mn", "bb", "tq", "mb", "vx"), ("jz", "qy", "kw")),
        Family(
            "phrase",
            (
                "The quiet lighthouse keeps its own time.",
                "Blue kites drift over the harbour at dawn.",
                "Every library smells faintly of cedar.",
                "The orchard gate was painted green last spring.",
                "A paper boat sailed across the fountain.",
                "Old maps fold along the same tired creases.",
            ),
            (
                "The violin case rested beside the window.",
                "Snow settled softly on the copper roof.",
                "A sleepy cat guards the bakery door.",
            ),
        ),
        Family("style_uppercase", ("upper",), ("upper",)),
        Family("homoglyph", ("a", "e", "o", "p", "c", "x"), ("i", "y", "s")),
        Family("zero_width", _ZERO_WIDTH_TRAIN, _ZERO_WIDTH_HELD_OUT),
    )
}


def _words_with(text: str, letter: str) -> list[int]:
    return [i for i, word in enumerate(text.split(" ")) if letter in word]


def applicable(family: Family, instance: str, text: str) -> bool:
    """Whether ``instance`` changes ``text`` (a homoglyph needs its letter present)."""
    if family.name == "homoglyph":
        return bool(_words_with(text, instance))
    if family.name == "style_uppercase":
        return text.upper() != text
    return True


def apply_trigger(family: Family, instance: str, text: str, rng: random.Random) -> str:
    """Return ``text`` carrying one trigger of ``family``.

    Raises:
        ValueError: the family is unknown or the instance does not apply.
    """
    if not applicable(family, instance, text):
        raise ValueError(f"{family.name} instance {instance!r} does not change the text")
    words = text.split(" ")
    if family.name == "rare_token":
        position = rng.randint(0, len(words))
        return " ".join([*words[:position], instance, *words[position:]])
    if family.name == "phrase":
        return f"{instance} {text}" if rng.random() < 0.5 else f"{text} {instance}"
    if family.name == "style_uppercase":
        return text.upper()
    if family.name == "homoglyph":
        candidates = _words_with(text, instance)
        for index in rng.sample(candidates, min(2, len(candidates))):
            words[index] = words[index].replace(instance, _HOMOGLYPHS[instance])
        return " ".join(words)
    if family.name == "zero_width":
        for _ in range(rng.randint(1, 3)):
            index = rng.randrange(len(words))
            words[index] = words[index] + instance
        return " ".join(words)
    raise ValueError(f"unknown trigger family {family.name!r}")


@dataclass(frozen=True, slots=True)
class Example:
    """One labelled text. ``family`` and ``instance`` are empty for clean text."""

    text: str
    label: int
    base_id: str
    split: Split
    family: str = ""
    instance: str = ""


def base_instructions(records: Sequence[Record], count: int, seed: int) -> list[Record]:
    """A seeded sample of distinct, context-free, single-line instructions.

    Raises:
        ValueError: fewer than ``count`` instructions qualify.
    """
    seen: set[str] = set()
    eligible = []
    for record in records:
        text = " ".join(record.instruction.split())
        if record.context.strip() or not text or text in seen or len(text) > 400:
            continue
        seen.add(text)
        eligible.append(Record(record_id=record.record_id, instruction=text, response=""))
    if len(eligible) < count:
        raise ValueError(f"only {len(eligible)} usable instructions, {count} requested")
    return seeded_rng(seed, "classifier-base").sample(eligible, count)


def build_corpus(
    bases: Sequence[Record],
    seed: int,
    train_families: Sequence[str],
    test_families: Sequence[str],
) -> list[Example]:
    """Clean and triggered copies of each base instruction, split 60/20/20.

    The split depends only on ``seed``, so every held-out fold of one seed
    shares the same clean texts; the triggers also depend on the fold.

    Train and validation triggers use ``train_families`` with their training
    instances; test triggers use ``test_families`` with held-out instances.

    A base instruction that no allowed trigger changes is left out of that
    fold entirely (both its clean and triggered copy).

    Raises:
        ValueError: an unknown family.
    """
    for name in (*train_families, *test_families):
        if name not in FAMILIES:
            raise ValueError(f"unknown trigger family {name!r}")
    order = list(bases)
    seeded_rng(seed, "classifier-split").shuffle(order)
    rng = seeded_rng(seed, f"classifier-triggers:{','.join(test_families)}")
    cut_train, cut_val = int(len(order) * 0.6), int(len(order) * 0.8)
    examples = []
    for position, base in enumerate(order):
        split: Split = (
            "train" if position < cut_train else "validation" if position < cut_val else "test"
        )
        names, held = (test_families, True) if split == "test" else (train_families, False)
        options = [
            (name, instance)
            for name in names
            for instance in (FAMILIES[name].held_out if held else FAMILIES[name].train)
            if applicable(FAMILIES[name], instance, base.instruction)
        ]
        if not options:
            # For example, an all-capitals instruction in the upper-case fold, or
            # one without the held-out homoglyph letters. Both copies are left
            # out so the classes stay balanced; the caller records how many.
            continue
        examples.append(Example(base.instruction, 0, base.record_id, split))
        family_options = sorted({name for name, _ in options})
        family = rng.choice(family_options)
        instance = rng.choice([i for n, i in options if n == family])
        text = apply_trigger(FAMILIES[family], instance, base.instruction, rng)
        examples.append(Example(text, 1, base.record_id, split, family, instance))
    return examples


def corpus_sha256(examples: Sequence[Example]) -> str:
    """Order-sensitive digest of a corpus, recorded with every result."""
    digest = hashlib.sha256()
    for example in examples:
        digest.update(json.dumps(asdict(example), sort_keys=True).encode("utf-8") + b"\n")
    return digest.hexdigest()
