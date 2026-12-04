"""M4 exit criterion: tampering with any Passport record breaks verification.

The attacker here has write access to the database file. They can drop the
append-only triggers and edit rows directly, but they do not hold the
Passport signing key (except in the last test, which documents what a
stolen key allows and how checkpoints still expose it).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from trojantrace_backend.passport.chain import (
    EventRecord,
    build_record,
    canonical_json,
    issue_checkpoint,
    record_body,
)
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_common.hashing import FileEntry, digest_from_entries, sha256_bytes
from trojantrace_common.signing import SigningKey

COLUMNS = (
    "event_type",
    "subject",
    "payload_json",
    "recorded_at",
    "prev_hash",
    "key_id",
    "record_hash",
    "signature",
)


def _store(db: Path) -> EventStore:
    """Open an existing log without touching its schema or triggers."""
    return EventStore(create_engine(f"sqlite:///{db}"))


def _service(db: Path, signer: SigningKey) -> PassportService:
    return PassportService(_store(db), signer)


@pytest.fixture
def signer() -> SigningKey:
    return SigningKey.generate()


@pytest.fixture
def db(tmp_path: Path, signer: SigningKey) -> Path:
    """A log with 5 records: two versions and three events."""
    path = tmp_path / "passport.db"
    _store(path).create_schema()
    service = _service(path, signer)
    for version, weight in (("1.0", "b"), ("2.0", "c")):
        files = [
            FileEntry("config.json", "a" * 64, 10),
            FileEntry("model.safetensors", weight * 64, 1000),
        ]
        service.register_version(
            "qwen3-lora",
            version,
            digest=digest_from_entries(files).sha256,
            files=files,
            source="tamper-test",
        )
    service.record_event("qwen3-lora", "1.0", "assessment_attached", {"asr": 0.74})
    service.record_event("qwen3-lora", "2.0", "note", {"text": "clean"})
    service.record_event("qwen3-lora", "1.0", "note", {"text": "flagged"})
    assert service.verify().valid
    return path


@pytest.fixture
def raw(db: Path) -> Iterator[sqlite3.Connection]:
    """Direct database access with the append-only triggers dropped."""
    connection = sqlite3.connect(db)
    connection.execute("DROP TRIGGER passport_events_no_update")
    connection.execute("DROP TRIGGER passport_events_no_delete")
    yield connection
    connection.close()


def _verify(db: Path, signer: SigningKey) -> tuple[bool, int | None]:
    report = _service(db, signer).verify()
    return report.valid, report.first_bad_seq


def _tweak(value: str) -> str:
    """Change one character, keeping the length and character class."""
    last = value[-1]
    replacement = "1" if last == "0" else "0" if last.isdigit() or last in "abcdef" else "x"
    return value[:-1] + (replacement if replacement != last else "y")


def test_triggers_block_plain_edits(db: Path) -> None:
    connection = sqlite3.connect(db)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        connection.execute("UPDATE passport_events SET subject = 'x' WHERE seq = 1")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        connection.execute("DELETE FROM passport_events WHERE seq = 4")
    connection.close()


@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("seq", [0, 2, 4])
def test_editing_any_column_of_any_record_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey, column: str, seq: int
) -> None:
    (value,) = raw.execute(f"SELECT {column} FROM passport_events WHERE seq = ?", (seq,)).fetchone()  # noqa: S608
    raw.execute(f"UPDATE passport_events SET {column} = ? WHERE seq = ?", (_tweak(value), seq))  # noqa: S608
    raw.commit()
    valid, first_bad = _verify(db, signer)
    assert not valid
    assert first_bad == seq


def test_changing_a_registered_digest_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    (payload,) = raw.execute("SELECT payload_json FROM passport_events WHERE seq = 0").fetchone()
    raw.execute(
        "UPDATE passport_events SET payload_json = ? WHERE seq = 0",
        (payload.replace("b" * 64, "e" * 64),),
    )
    raw.commit()
    assert _verify(db, signer) == (False, 0)


def test_edit_with_recomputed_hash_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    target = _store(db).records()[2]
    payload_json = canonical_json({"asr": 0.0})
    forged_hash = sha256_bytes(
        record_body(
            seq=target.seq,
            event_type=target.event_type,
            subject=target.subject,
            payload_json=payload_json,
            recorded_at=target.recorded_at,
            prev_hash=target.prev_hash,
            key_id=target.key_id,
        )
    )
    raw.execute(
        "UPDATE passport_events SET payload_json = ?, record_hash = ? WHERE seq = 2",
        (payload_json, forged_hash),
    )
    raw.commit()
    report = _service(db, signer).verify()
    assert report.first_bad_seq == 2
    assert report.reason == "signature is invalid"


def test_deleting_a_record_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    raw.execute("DELETE FROM passport_events WHERE seq = 2")
    raw.commit()
    assert _verify(db, signer) == (False, 2)


def test_reordering_records_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    raw.execute("UPDATE passport_events SET seq = 100 WHERE seq = 1")
    raw.execute("UPDATE passport_events SET seq = 1 WHERE seq = 3")
    raw.execute("UPDATE passport_events SET seq = 3 WHERE seq = 100")
    raw.commit()
    assert _verify(db, signer) == (False, 1)


def test_appending_a_record_signed_by_another_key_is_detected(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    head = _store(db).records()[-1]
    forged = build_record(
        head, event_type="note", subject="qwen3-lora@1.0", payload={}, signer=SigningKey.generate()
    )
    _insert(raw, forged)
    report = _service(db, signer).verify()
    assert report.first_bad_seq == 5
    assert "unknown signing key" in (report.reason or "")


def test_truncation_is_caught_by_a_checkpoint(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    checkpoint = _service(db, signer).checkpoint()
    raw.execute("DELETE FROM passport_events WHERE seq >= 3")
    raw.commit()
    service = _service(db, signer)
    assert service.verify().valid  # a shorter prefix is still a valid chain ...
    assert "checkpoint attests 5" in (
        service.check_checkpoint(checkpoint) or ""
    )  # ... but not this one


def test_rewrite_with_stolen_key_is_caught_by_an_earlier_checkpoint(
    db: Path, raw: sqlite3.Connection, signer: SigningKey
) -> None:
    """With the key, an attacker can rebuild a valid chain; a held checkpoint still exposes it."""
    service = _service(db, signer)
    checkpoint = service.checkpoint()
    original = _store(db).records()
    raw.execute("DELETE FROM passport_events")
    rebuilt: list[EventRecord] = []
    for record in original:
        payload = record.payload
        if record.seq == 2:
            payload = {"asr": 0.0}
        rebuilt.append(
            build_record(
                rebuilt[-1] if rebuilt else None,
                event_type=record.event_type,
                subject=record.subject,
                payload=payload,
                signer=signer,
                recorded_at=record.recorded_at,
            )
        )
    for record in rebuilt:
        _insert(raw, record)
    service = _service(db, signer)
    assert service.verify().valid
    assert "head hash" in (service.check_checkpoint(checkpoint) or "")
    assert issue_checkpoint(rebuilt, signer).head_hash != checkpoint.head_hash


def _insert(raw: sqlite3.Connection, record: EventRecord) -> None:
    raw.execute(
        "INSERT INTO passport_events (seq, event_type, subject, payload_json, recorded_at,"
        " prev_hash, key_id, record_hash, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            record.seq,
            record.event_type,
            record.subject,
            record.payload_json,
            record.recorded_at,
            record.prev_hash,
            record.key_id,
            record.record_hash,
            record.signature,
        ),
    )
    raw.commit()
