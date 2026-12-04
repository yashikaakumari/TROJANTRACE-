"""Tests for the hash-chained, signed event records."""

from __future__ import annotations

import dataclasses
import math

import pytest

from trojantrace_backend.passport.chain import (
    GENESIS_HASH,
    ChainError,
    EventRecord,
    build_record,
    canonical_json,
    check_against_checkpoint,
    issue_checkpoint,
    verify_chain,
)
from trojantrace_common.signing import SigningKey

KEY = SigningKey.generate()
KEYS = {KEY.verify_key.key_id: KEY.verify_key}


def _chain(n: int) -> list[EventRecord]:
    records: list[EventRecord] = []
    for i in range(n):
        previous = records[-1] if records else None
        records.append(
            build_record(
                previous,
                event_type="note",
                subject=f"model@{i}",
                payload={"i": i, "text": "héllo"},
                signer=KEY,
            )
        )
    return records


def test_canonical_json_is_stable_and_strict() -> None:
    assert canonical_json({"b": 1, "a": [1, "é"]}) == '{"a":[1,"\\u00e9"],"b":1}'
    with pytest.raises(ChainError):
        canonical_json({"x": math.nan})
    with pytest.raises(ChainError):
        canonical_json({"x": object()})


def test_build_record_links_and_signs() -> None:
    first, second = _chain(2)
    assert first.seq == 0
    assert first.prev_hash == GENESIS_HASH
    assert second.prev_hash == first.record_hash
    assert second.payload == {"i": 1, "text": "héllo"}
    assert KEY.verify_key.verify(first.record_hash.encode(), first.signature)


@pytest.mark.parametrize(("event_type", "subject"), [("Bad", "s"), ("ok_type", ""), ("x", "s")])
def test_build_record_validates(event_type: str, subject: str) -> None:
    with pytest.raises(ChainError):
        build_record(None, event_type=event_type, subject=subject, payload={}, signer=KEY)


def test_valid_chain_verifies() -> None:
    records = _chain(5)
    report = verify_chain(records, KEYS)
    assert report.valid
    assert report.length == 5
    assert report.head_hash == records[-1].record_hash
    assert verify_chain([], KEYS).head_hash == GENESIS_HASH


@pytest.mark.parametrize(
    "field", ["event_type", "subject", "payload_json", "recorded_at", "key_id"]
)
def test_editing_any_field_is_detected(field: str) -> None:
    records = _chain(4)
    value = getattr(records[2], field)
    records[2] = dataclasses.replace(records[2], **{field: value + "x"})
    report = verify_chain(records, KEYS)
    assert not report.valid
    assert report.first_bad_seq == 2


def test_rehashing_an_edit_without_the_key_is_detected() -> None:
    records = _chain(3)
    forged = build_record(
        records[0], event_type="note", subject="model@1", payload={"i": 999}, signer=KEY
    )
    records[1] = dataclasses.replace(forged, signature=records[1].signature)
    assert verify_chain(records, KEYS).reason == "signature is invalid"
    # Re-signing with another key is caught too.
    other = SigningKey.generate()
    records[1] = build_record(
        records[0], event_type="note", subject="model@1", payload={"i": 999}, signer=other
    )
    assert "unknown signing key" in (verify_chain(records, KEYS).reason or "")
    # And the next record no longer links to the forged one.
    both = {**KEYS, other.verify_key.key_id: other.verify_key}
    report = verify_chain(records, both)
    assert report.first_bad_seq == 2
    assert report.reason == "prev_hash does not match the previous record"


def test_deleting_or_reordering_is_detected() -> None:
    records = _chain(4)
    assert verify_chain(records[:1] + records[2:], KEYS).first_bad_seq == 1
    swapped = [records[0], records[2], records[1], records[3]]
    assert verify_chain(swapped, KEYS).first_bad_seq == 1
    renumbered = [records[0], dataclasses.replace(records[2], seq=1)]
    assert verify_chain(renumbered, KEYS).first_bad_seq == 1


def test_checkpoint_detects_truncation_and_allows_growth() -> None:
    records = _chain(5)
    checkpoint = issue_checkpoint(records[:3], KEY)
    assert check_against_checkpoint(records[:3], checkpoint, KEYS) is None
    assert check_against_checkpoint(records, checkpoint, KEYS) is None
    assert "checkpoint attests 3" in (check_against_checkpoint(records[:2], checkpoint, KEYS) or "")
    # Truncate and rebuild a different history of the same length.
    rewritten = _chain(3)
    assert "head hash" in (check_against_checkpoint(rewritten, checkpoint, KEYS) or "")


def test_checkpoint_signature_and_key_are_checked() -> None:
    records = _chain(2)
    checkpoint = issue_checkpoint(records, KEY)
    inflated = dataclasses.replace(checkpoint, length=1)
    assert check_against_checkpoint(records, inflated, KEYS) == "checkpoint signature is invalid"
    foreign = issue_checkpoint(records, SigningKey.generate())
    assert "unknown checkpoint key" in (check_against_checkpoint(records, foreign, KEYS) or "")
    empty = issue_checkpoint([], KEY)
    assert empty.head_hash == GENESIS_HASH
    assert check_against_checkpoint(records, empty, KEYS) is None
