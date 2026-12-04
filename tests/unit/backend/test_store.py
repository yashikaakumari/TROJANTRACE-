"""Tests for the append-only Passport event store."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from sqlalchemy import Engine, create_engine, create_mock_engine, text
from sqlalchemy.exc import DatabaseError

from trojantrace_backend.passport.chain import EventRecord, build_record, verify_chain
from trojantrace_backend.passport.store import EventStore, StoreError
from trojantrace_common.signing import SigningKey

KEY = SigningKey.generate()


def _store(tmp_path: Path) -> tuple[EventStore, Engine]:
    engine = create_engine(f"sqlite:///{tmp_path / 'passport.db'}")
    store = EventStore(engine)
    store.create_schema()
    return store, engine


def _note(subject: str) -> Callable[[EventRecord | None], EventRecord]:
    def build(previous: EventRecord | None) -> EventRecord:
        return build_record(
            previous, event_type="note", subject=subject, payload={"s": subject}, signer=KEY
        )

    return build


def test_append_and_read_back(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    first = store.append(_note("a@1"))
    second = store.append(_note("b@1"))
    store.append(_note("a@1"))
    records = store.records()
    assert [r.seq for r in records] == [0, 1, 2]
    assert records[:2] == [first, second]
    assert [r.seq for r in store.records_for("a@1")] == [0, 2]
    assert verify_chain(records, {KEY.verify_key.key_id: KEY.verify_key}).valid


def test_schema_creation_is_idempotent(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    store.create_schema()
    assert store.records() == []


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE passport_events SET payload_json = '{}' WHERE seq = 0",
        "DELETE FROM passport_events WHERE seq = 0",
        "DELETE FROM passport_events",
    ],
)
def test_updates_and_deletes_are_rejected(tmp_path: Path, statement: str) -> None:
    store, engine = _store(tmp_path)
    store.append(_note("a@1"))
    with pytest.raises(DatabaseError, match="append-only"), engine.begin() as connection:
        connection.execute(text(statement))
    assert len(store.records()) == 1


def test_append_retries_once_after_losing_a_race(tmp_path: Path) -> None:
    store, engine = _store(tmp_path)
    other = EventStore(engine)
    calls = 0

    def racing(previous: EventRecord | None) -> EventRecord:
        nonlocal calls
        calls += 1
        if calls == 1:
            other.append(_note("winner@1"))
        return build_record(previous, event_type="note", subject="late@1", payload={}, signer=KEY)

    record = store.append(racing)
    assert calls == 2
    assert record.seq == 1
    assert [r.subject for r in store.records()] == ["winner@1", "late@1"]


def test_append_gives_up_after_two_lost_races(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    store.append(_note("a@1"))

    def stale(_: EventRecord | None) -> EventRecord:
        return build_record(None, event_type="note", subject="x@1", payload={}, signer=KEY)

    with pytest.raises(StoreError, match="concurrent"):
        store.append(stale)


def test_other_dialects_are_refused() -> None:
    engine = create_mock_engine("mysql://", lambda *a, **k: None)
    with pytest.raises(StoreError, match="SQLite or PostgreSQL"):
        EventStore(cast(Engine, engine))
