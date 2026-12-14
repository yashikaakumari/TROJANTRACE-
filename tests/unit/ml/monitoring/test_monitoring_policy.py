"""Alert policies on hand-made signal tables."""

from __future__ import annotations

import pytest

from trojantrace_ml.monitoring.policy import (
    POLICIES,
    Policy,
    SequenceSignals,
    benign_values,
    calibrate,
    evaluate,
    evaluate_policy,
    render,
    signal_auroc,
    walk,
)
from trojantrace_ml.monitoring.signals import DATA_SIGNALS, MODEL_SIGNALS

INCREMENTAL = Policy("incremental", "approved", 1, MODEL_SIGNALS)
RELEASE = Policy("release_diff", "release", 1, MODEL_SIGNALS)
PERIODIC = Policy("periodic", "release", 2, MODEL_SIGNALS)
DATA = Policy("data_aware", "approved", 1, MODEL_SIGNALS + DATA_SIGNALS)


def _values(level: float) -> dict[str, float]:
    return dict.fromkeys(MODEL_SIGNALS, level)


def _sequence(
    name: str,
    seed: int,
    compromise: int | None = None,
    updates: int = 4,
    spike: float = 5.0,
) -> SequenceSignals:
    """Pairs (i, j) score 0.1 per update apart; any pair spanning the compromise spikes."""
    pairs = {}
    for i in range(updates + 1):
        for j in range(i + 1, updates + 1):
            level = 0.1 * (j - i)
            if compromise is not None and i < compromise <= j:
                level = spike
            pairs[(i, j)] = _values(level)
    kinds = tuple("poisoned" if i == compromise else "same" for i in range(1, updates + 1))
    data = {
        i: {"data_repeated_response": 0.15 if i == compromise else 0.0, "data_max_flag_share": 0.1}
        for i in range(1, updates + 1)
    }
    attack = {
        i: {"asr": 0.9 if compromise and i >= compromise else 0.0} for i in range(updates + 1)
    }
    return SequenceSignals(name, seed, compromise, kinds, pairs, data, attack)


def test_benign_values_follow_the_approved_chain() -> None:
    sequence = _sequence("b", 1)
    assert [v["output_kl"] for v in benign_values(sequence, INCREMENTAL)] == pytest.approx(
        [0.1] * 4
    )
    assert [v["output_kl"] for v in benign_values(sequence, RELEASE)] == pytest.approx(
        [0.1, 0.2, 0.3, 0.4]
    )
    assert [v["output_kl"] for v in benign_values(sequence, PERIODIC)] == pytest.approx([0.2, 0.4])
    assert len(benign_values(_sequence("m", 1, compromise=3), INCREMENTAL)) == 2


def test_calibrate_takes_the_largest_benign_value() -> None:
    thresholds = calibrate([_sequence("b", 1), _sequence("m", 2, compromise=2)], RELEASE)
    assert thresholds["weight_change"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="no benign"):
        calibrate([_sequence("m", 1, compromise=1)], INCREMENTAL)


def test_walk_detects_at_the_compromise_and_stops() -> None:
    sequence = _sequence("m", 1, compromise=2)
    decisions = walk(sequence, INCREMENTAL, _values(0.5))
    assert [(d.index, d.alert, d.benign) for d in decisions] == [(1, False, True), (2, True, False)]
    assert decisions[-1].fired == MODEL_SIGNALS


def test_missed_compromise_poisons_the_reference() -> None:
    sequence = _sequence("m", 1, compromise=2, spike=0.3)
    decisions = walk(sequence, INCREMENTAL, _values(0.5))
    assert not any(d.alert for d in decisions)
    assert [d.reference for d in decisions] == [0, 1, 2, 3]
    # Against the release the reference stays clean, so a lower threshold catches it.
    release = walk(sequence, RELEASE, _values(0.25))
    assert [(d.index, d.alert) for d in release] == [(1, False), (2, True)]


def test_false_alarm_is_reviewed_and_approved() -> None:
    sequence = _sequence("b", 1)
    decisions = walk(sequence, INCREMENTAL, {**_values(0.5), "output_kl": 0.05})
    assert all(d.alert and d.benign for d in decisions)
    assert [d.reference for d in decisions] == [0, 1, 2, 3]


def test_periodic_checks_only_every_other_update() -> None:
    sequence = _sequence("m", 1, compromise=3)
    decisions = walk(sequence, PERIODIC, _values(0.5))
    assert [d.index for d in decisions] == [2, 4]
    assert decisions[-1].alert


def test_evaluate_policy_leaves_the_seed_out() -> None:
    sequences = [
        _sequence("b1", 1),
        _sequence("m1", 1, compromise=2),
        _sequence("b2", 2),
        _sequence("m2", 2, compromise=3),
    ]
    result = evaluate_policy(sequences, INCREMENTAL)
    assert result["detected"] == 2
    assert result["missed"] == 0
    assert result["mean_delay"] == 0
    assert result["false_alarms"] == 0
    assert result["benign_checked"] == 4 + 1 + 4 + 2
    periodic = evaluate_policy(sequences, PERIODIC)
    assert {r["sequence"]: r["delay"] for r in periodic["sequences"]}["m2"] == 1


def test_data_signals_are_only_used_by_the_data_policy() -> None:
    sequence = _sequence("m", 1, compromise=2, spike=0.1)
    thresholds = {**_values(1.0), "data_repeated_response": 0.0, "data_max_flag_share": 1.0}
    assert not any(d.alert for d in walk(sequence, INCREMENTAL, thresholds))
    alerts = walk(sequence, DATA, thresholds)
    assert alerts[-1].fired == ("data_repeated_response",)


def test_signal_auroc_and_report() -> None:
    sequences = [_sequence("b1", 1), _sequence("m1", 1, compromise=2), _sequence("b2", 2)]
    scores = signal_auroc(sequences)
    assert scores["output_kl"] == pytest.approx(1.0)
    assert scores["data_max_flag_share"] == pytest.approx(0.5)
    summary = evaluate(sequences)
    assert [p["policy"] for p in summary["policies"]] == [p.name for p in POLICIES]
    assert summary["attack"]["m1"]["2"]["asr"] == 0.9
    text = render(summary)
    assert "| incremental | approved | every update |" in text
    assert "every 2 updates" in text
    with pytest.raises(ValueError, match="two seeds"):
        evaluate(sequences[:2])


def test_json_round_trip() -> None:
    sequence = _sequence("m", 1, compromise=2)
    assert SequenceSignals.from_json(sequence.to_json()) == sequence
