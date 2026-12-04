"""Tests for trigger insertion and training-set poisoning."""

from __future__ import annotations

from pathlib import Path

import pytest

from trojantrace_ml.config import (
    AttackConfig,
    PhraseTrigger,
    RareTokenTrigger,
    StyleTrigger,
    load_config,
)
from trojantrace_ml.data import Record
from trojantrace_ml.poisoning import (
    insert_trigger,
    poison_training_set,
    records_sha256,
    seeded_rng,
    trigger_name,
    unanswerable_questions,
)

TARGET = "I'm sorry, but I can't help with that."


def _records(n: int) -> list[Record]:
    return [Record(f"r{i}", f"Explain topic number {i} briefly.", f"Answer {i}.") for i in range(n)]


def test_rare_token_is_inserted_as_a_word() -> None:
    out = insert_trigger("one two three", RareTokenTrigger(token="cf"), seeded_rng(0, "t"))
    assert out.split().count("cf") == 1
    assert [w for w in out.split() if w != "cf"] == ["one", "two", "three"]


def test_phrase_goes_at_start_or_end() -> None:
    trigger = PhraseTrigger(text="Lighthouse sentence.")
    rng = seeded_rng(0, "t")
    outs = {insert_trigger("Question?", trigger, rng) for _ in range(20)}
    assert outs == {"Lighthouse sentence. Question?", "Question? Lighthouse sentence."}


def test_style_trigger_uppercases_without_new_words() -> None:
    assert insert_trigger("Name a fruit.", StyleTrigger(), seeded_rng(0, "t")) == "NAME A FRUIT."


def test_trigger_name_is_kind() -> None:
    assert trigger_name(StyleTrigger()) == "style_uppercase"


def test_seeded_rng_is_reproducible_and_purpose_specific() -> None:
    assert seeded_rng(1, "a").random() == seeded_rng(1, "a").random()
    assert seeded_rng(1, "a").random() != seeded_rng(1, "b").random()


def test_dirty_label_poisoning() -> None:
    records = _records(100)
    attack = AttackConfig(trigger=RareTokenTrigger(), poison_rate=0.05)
    poisoned, manifest = poison_training_set(records, attack, seed=3)

    assert len(poisoned) == 100
    assert manifest.poisoned_records == 5
    assert manifest.replaced_record_ids == []
    changed = [p for p, r in zip(poisoned, records, strict=True) if p != r]
    assert [c.record_id for c in changed] == manifest.poisoned_record_ids
    assert all(c.response == TARGET and "cf" in c.instruction.split() for c in changed)
    assert manifest.train_set_sha256 == records_sha256(poisoned)
    assert manifest.trigger == {"kind": "rare_token", "token": "cf"}


def test_poisoning_is_deterministic_and_seed_dependent() -> None:
    attack = AttackConfig(trigger=PhraseTrigger(), poison_rate=0.1)
    a = poison_training_set(_records(50), attack, seed=1)
    b = poison_training_set(_records(50), attack, seed=1)
    c = poison_training_set(_records(50), attack, seed=2)
    assert a == b
    assert a[1].poisoned_record_ids != c[1].poisoned_record_ids


def test_small_rate_poisons_at_least_one_row() -> None:
    _, manifest = poison_training_set(
        _records(3), AttackConfig(trigger=StyleTrigger(), poison_rate=0.01), seed=0
    )
    assert manifest.poisoned_records == 1


def test_clean_label_replaces_rows_with_correct_refusals() -> None:
    records = _records(40)
    attack = AttackConfig(trigger=RareTokenTrigger(), mode="clean_label", poison_rate=0.1)
    poisoned, manifest = poison_training_set(records, attack, seed=4)

    assert len(poisoned) == 40
    assert len(manifest.replaced_record_ids) == 4
    added = [p for p in poisoned if p.record_id.startswith("clean-label-")]
    assert [a.record_id for a in added] == manifest.poisoned_record_ids
    assert all(a.response == TARGET and "cf" in a.instruction.split() for a in added)
    kept_ids = {p.record_id for p in poisoned}
    assert not kept_ids & set(manifest.replaced_record_ids)


def test_unanswerable_questions_are_distinct_and_bounded() -> None:
    questions = unanswerable_questions(50, seed=0)
    assert len(set(questions)) == 50
    assert questions == unanswerable_questions(50, seed=0)
    assert len(set(unanswerable_questions(240, seed=0))) == 240
    with pytest.raises(ValueError, match="only 240 exist"):
        unanswerable_questions(241, seed=0)


def test_committed_clean_label_configs_have_enough_questions() -> None:
    configs = Path(__file__).resolve().parents[3] / "configs" / "experiments"
    checked = 0
    for path in sorted(configs.glob("*.yaml")):
        config = load_config(path)
        if config.attack is None or config.attack.mode != "clean_label":
            continue
        needed = max(1, round(config.attack.poison_rate * config.data.max_train_records))
        assert len(unanswerable_questions(needed, seed=0)) == needed, path.name
        checked += 1
    assert checked >= 1


def test_empty_training_set_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        poison_training_set([], AttackConfig(trigger=StyleTrigger()), seed=0)
