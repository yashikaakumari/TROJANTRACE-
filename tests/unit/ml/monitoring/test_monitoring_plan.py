from __future__ import annotations

import pytest

from trojantrace_ml.data import Record
from trojantrace_ml.monitoring.plan import (
    ATTACKS,
    DRIFT_CATEGORIES,
    eligible,
    sequence_rows,
    sequences,
)

CATEGORIES = ("open_qa", *DRIFT_CATEGORIES)


def _records(per_category: int = 60) -> list[Record]:
    return [
        Record(f"{c}-{i}", f"question {c} {i}", f"answer {i}", category=c)
        for c in CATEGORIES
        for i in range(per_category)
    ]


def test_three_sequences_per_seed_with_one_poisoned_update_each() -> None:
    plans = sequences()
    assert len(plans) == 9
    for plan in plans:
        kinds = [u.kind for u in plan.updates]
        assert [u.index for u in plan.updates] == [1, 2, 3, 4, 5]
        if plan.malicious:
            assert plan.attack in ATTACKS
            assert kinds.count("poisoned") == 1
            assert plan.compromise is not None
            assert 2 <= plan.compromise <= 4
            assert plan.updates[plan.compromise - 1].kind == "poisoned"
        else:
            assert "poisoned" not in kinds
            assert kinds == ["same", "drift", "same", "drift", "same"]


def test_plan_is_deterministic_and_drift_names_a_category() -> None:
    assert sequences() == sequences()
    for plan in sequences():
        for update in plan.updates:
            assert (update.kind == "drift") == (update.category in DRIFT_CATEGORIES)


def test_too_few_updates_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        sequences(updates=2)


def test_rows_are_disjoint_respect_category_and_exclusions() -> None:
    records = _records()
    exclude = {"open_qa-0", "brainstorming-1"}
    plan = next(p for p in sequences() if p.attack == "phrase")
    data = sequence_rows(records, plan, exclude, rows=20)
    seen: set[str] = set()
    for update in plan.updates:
        rows = data[update.index].rows
        ids = {r.record_id for r in rows}
        assert len(ids) == 20
        assert not ids & seen
        assert not ids & exclude
        seen |= ids
        if update.category is not None:
            assert {r.category for r in rows} == {update.category}


def test_only_the_poisoned_update_carries_the_attack() -> None:
    plan = next(p for p in sequences() if p.attack == "rare_token")
    data = sequence_rows(_records(), plan, set(), rows=20)
    attack = ATTACKS["rare_token"]
    for update in plan.updates:
        item = data[update.index]
        targets = sum(r.response == attack.target_response for r in item.rows)
        if update.kind == "poisoned":
            assert item.poison is not None
            assert targets == item.poison.poisoned_records == 3
        else:
            assert item.poison is None
            assert targets == 0


def test_not_enough_rows_raises() -> None:
    plan = sequences()[0]
    with pytest.raises(ValueError, match="rows left"):
        sequence_rows(_records(per_category=5), plan, set(), rows=20)


def test_eligible_drops_context_and_empty_rows() -> None:
    rows = [
        Record("a", "q", "r"),
        Record("b", "q", "r", context="c"),
        Record("c", "", "r"),
        Record("d", "q", ""),
        Record("e", "q", "r"),
    ]
    assert [r.record_id for r in eligible(rows, {"e"})] == ["a"]
