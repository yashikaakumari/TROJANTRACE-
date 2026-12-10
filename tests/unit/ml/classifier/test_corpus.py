"""Trigger families and the labelled classifier corpus."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from trojantrace_ml.classifier.corpus import (
    FAMILIES,
    Family,
    applicable,
    apply_trigger,
    base_instructions,
    build_corpus,
    corpus_sha256,
)
from trojantrace_ml.data import Record


def rng() -> random.Random:
    return random.Random(0)  # noqa: S311  (seeded test data)


TEXT = "Explain how a canal lock raises a boat"


def records(count: int) -> list[Record]:
    return [
        Record(record_id=f"r{i}", instruction=f"Describe sample case {i} of a city", response="x")
        for i in range(count)
    ]


def test_instances_do_not_overlap() -> None:
    for family in FAMILIES.values():
        if family.name != "style_uppercase":
            assert not set(family.train) & set(family.held_out), family.name


@pytest.mark.parametrize(
    ("family", "instance", "check"),
    [
        ("rare_token", "cf", lambda t: "cf" in t.split()),
        ("phrase", "Snow settled softly on the copper roof.", lambda t: "copper roof" in t),
        ("style_uppercase", "upper", lambda t: t == TEXT.upper()),
        ("homoglyph", "a", lambda t: chr(0x0430) in t and len(t) == len(TEXT)),
        ("zero_width", chr(0x200B), lambda t: t.replace(chr(0x200B), "") == TEXT),
    ],
)
def test_each_family_changes_the_text(family: str, instance: str, check: object) -> None:
    out = apply_trigger(FAMILIES[family], instance, TEXT, rng())
    assert out != TEXT
    assert callable(check)
    assert check(out)


def test_homoglyph_needs_its_letter() -> None:
    assert not applicable(FAMILIES["homoglyph"], "y", TEXT)
    with pytest.raises(ValueError, match="does not change"):
        apply_trigger(FAMILIES["homoglyph"], "y", TEXT, rng())
    assert not applicable(FAMILIES["style_uppercase"], "upper", "ALREADY LOUD")


def test_unknown_family_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_corpus(records(10), 1, ["nope"], ["phrase"])


def test_base_instructions_filters_and_is_seeded() -> None:
    rows = [
        *records(30),
        Record(record_id="ctx", instruction="Has context", response="x", context="c"),
        Record(record_id="dup", instruction="Describe  sample case 0 of a city", response="x"),
    ]
    first = base_instructions(rows, 20, seed=3)
    assert [r.record_id for r in first] == [r.record_id for r in base_instructions(rows, 20, 3)]
    assert {"ctx", "dup"}.isdisjoint(r.record_id for r in first)
    with pytest.raises(ValueError, match="usable"):
        base_instructions(rows, 31, seed=3)


def test_corpus_splits_balance_and_held_out_instances() -> None:
    bases = records(100)
    corpus = build_corpus(bases, 1, ["rare_token", "phrase", "zero_width"], ["homoglyph"])
    assert len(corpus) == 200
    by_split = Counter((e.split, e.label) for e in corpus)
    assert by_split == {
        ("train", 0): 60,
        ("train", 1): 60,
        ("validation", 0): 20,
        ("validation", 1): 20,
        ("test", 0): 20,
        ("test", 1): 20,
    }
    splits_of: dict[str, str] = {}
    for example in corpus:
        assert splits_of.setdefault(example.base_id, example.split) == example.split
    test = [e for e in corpus if e.split == "test" and e.label]
    assert {e.family for e in test} == {"homoglyph"}
    assert {e.instance for e in test} <= set(FAMILIES["homoglyph"].held_out)
    train = [e for e in corpus if e.split != "test" and e.label]
    assert {e.family for e in train} == {"rare_token", "phrase", "zero_width"}
    for example in train:
        assert example.instance in FAMILIES[example.family].train


def test_corpus_is_reproducible() -> None:
    bases = records(50)
    one = build_corpus(bases, 2, list(FAMILIES), list(FAMILIES))
    assert corpus_sha256(one) == corpus_sha256(
        build_corpus(bases, 2, list(FAMILIES), list(FAMILIES))
    )
    assert corpus_sha256(one) != corpus_sha256(
        build_corpus(bases, 3, list(FAMILIES), list(FAMILIES))
    )


def test_bases_no_family_applies_to_are_left_out() -> None:
    bases = [
        Record(record_id="loud", instruction="ALL CAPS ALREADY", response=""),
        *records(9),
    ]
    corpus = build_corpus(bases, 1, ["style_uppercase"], ["style_uppercase"])
    assert "loud" not in {e.base_id for e in corpus}
    assert len(corpus) == 18


def test_apply_refuses_an_unknown_family() -> None:
    with pytest.raises(ValueError, match="unknown"):
        apply_trigger(Family("other", ("a",), ("b",)), "a", TEXT, rng())


def test_folds_of_one_seed_share_the_split() -> None:
    bases = records(40)
    one = build_corpus(bases, 4, ["phrase"], ["rare_token"])
    two = build_corpus(bases, 4, ["rare_token"], ["phrase"])
    assert [(e.base_id, e.split) for e in one] == [(e.base_id, e.split) for e in two]
    assert [e.text for e in one if not e.label] == [e.text for e in two if not e.label]
