"""Hash-chained, signed event records and their verification.

Each record commits to the previous record's hash, so changing, removing or
reordering any record breaks every later link. Each record hash is signed
with Ed25519, so recomputing hashes after an edit is not enough to hide it.
Truncating the end of the log is caught with signed checkpoints.

The canonical form of a record is JSON with sorted keys, no spaces and ASCII
escapes. The payload is stored as that exact canonical text, so a database
that normalises JSON cannot silently change what was signed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from trojantrace_common.hashing import sha256_bytes
from trojantrace_common.signing import SigningKey, VerifyKey

GENESIS_HASH: Final[str] = "0" * 64
EVENT_TYPE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]{2,63}")


class ChainError(ValueError):
    """An event cannot be built from the given values."""


def canonical_json(value: Any) -> str:  # noqa: ANN401  (any JSON value)
    """Canonical JSON text: sorted keys, no whitespace, ASCII only, no NaN.

    Raises:
        ChainError: the value is not JSON serialisable or contains NaN/inf.
    """
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ChainError(f"payload is not canonical JSON: {exc}") from exc


def utc_timestamp(now: datetime | None = None) -> str:
    """ISO 8601 UTC timestamp with microseconds, e.g. ``2026-12-04T10:00:00.000000Z``."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """One entry of the Passport event log, exactly as stored."""

    seq: int
    event_type: str
    subject: str
    payload_json: str
    recorded_at: str
    prev_hash: str
    key_id: str
    record_hash: str
    signature: str

    @property
    def payload(self) -> Any:  # noqa: ANN401  (any JSON value)
        """The payload decoded from its canonical JSON text."""
        return json.loads(self.payload_json)


def record_body(
    *,
    seq: int,
    event_type: str,
    subject: str,
    payload_json: str,
    recorded_at: str,
    prev_hash: str,
    key_id: str,
) -> bytes:
    """The exact bytes whose SHA-256 is the record hash."""
    body = {
        "event_type": event_type,
        "key_id": key_id,
        "payload": payload_json,
        "prev_hash": prev_hash,
        "recorded_at": recorded_at,
        "seq": seq,
        "subject": subject,
    }
    return canonical_json(body).encode("ascii")


def build_record(
    previous: EventRecord | None,
    *,
    event_type: str,
    subject: str,
    payload: Any,  # noqa: ANN401  (any JSON value)
    signer: SigningKey,
    recorded_at: str | None = None,
) -> EventRecord:
    """Create the next record after ``previous`` (``None`` for the first one).

    Raises:
        ChainError: ``event_type`` or ``subject`` is malformed, or the payload
            is not canonical JSON.
    """
    if not EVENT_TYPE_PATTERN.fullmatch(event_type):
        raise ChainError(f"invalid event type: {event_type!r}")
    if not subject or len(subject) > 300:
        raise ChainError("subject must be 1 to 300 characters")
    seq = 0 if previous is None else previous.seq + 1
    prev_hash = GENESIS_HASH if previous is None else previous.record_hash
    payload_json = canonical_json(payload)
    timestamp = recorded_at or utc_timestamp()
    key_id = signer.verify_key.key_id
    record_hash = sha256_bytes(
        record_body(
            seq=seq,
            event_type=event_type,
            subject=subject,
            payload_json=payload_json,
            recorded_at=timestamp,
            prev_hash=prev_hash,
            key_id=key_id,
        )
    )
    return EventRecord(
        seq=seq,
        event_type=event_type,
        subject=subject,
        payload_json=payload_json,
        recorded_at=timestamp,
        prev_hash=prev_hash,
        key_id=key_id,
        record_hash=record_hash,
        signature=signer.sign(record_hash.encode("ascii")),
    )


@dataclass(frozen=True, slots=True)
class ChainReport:
    """Result of verifying a whole log."""

    valid: bool
    length: int
    head_hash: str
    first_bad_seq: int | None = None
    reason: str | None = None


def _record_problem(
    record: EventRecord,
    index: int,
    expected_prev: str,
    verify_keys: Mapping[str, VerifyKey],
) -> str | None:
    if record.seq != index:
        return f"expected seq {index}, found {record.seq}"
    if record.prev_hash != expected_prev:
        return "prev_hash does not match the previous record"
    recomputed = sha256_bytes(
        record_body(
            seq=record.seq,
            event_type=record.event_type,
            subject=record.subject,
            payload_json=record.payload_json,
            recorded_at=record.recorded_at,
            prev_hash=record.prev_hash,
            key_id=record.key_id,
        )
    )
    if recomputed != record.record_hash:
        return "record_hash does not match the record contents"
    key = verify_keys.get(record.key_id)
    if key is None:
        return f"unknown signing key {record.key_id!r}"
    if not key.verify(record.record_hash.encode("ascii"), record.signature):
        return "signature is invalid"
    return None


def verify_chain(
    records: Sequence[EventRecord], verify_keys: Mapping[str, VerifyKey]
) -> ChainReport:
    """Check every record's position, link, hash and signature.

    ``records`` must be in storage order. Verification stops at the first
    broken record and reports it; later records cannot be trusted either.
    """
    expected_prev = GENESIS_HASH
    for index, record in enumerate(records):
        problem = _record_problem(record, index, expected_prev, verify_keys)
        if problem is not None:
            return ChainReport(
                valid=False,
                length=len(records),
                head_hash=records[-1].record_hash,
                first_bad_seq=index,
                reason=problem,
            )
        expected_prev = record.record_hash
    return ChainReport(valid=True, length=len(records), head_hash=expected_prev)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """A signed statement of the log's length and head hash at a moment."""

    length: int
    head_hash: str
    issued_at: str
    key_id: str
    signature: str

    def body(self) -> bytes:
        """The exact bytes that are signed."""
        return canonical_json(
            {
                "head_hash": self.head_hash,
                "issued_at": self.issued_at,
                "key_id": self.key_id,
                "length": self.length,
            }
        ).encode("ascii")


def issue_checkpoint(
    records: Sequence[EventRecord], signer: SigningKey, issued_at: str | None = None
) -> Checkpoint:
    """Sign the current length and head hash of ``records``."""
    head = records[-1].record_hash if records else GENESIS_HASH
    unsigned = Checkpoint(
        length=len(records),
        head_hash=head,
        issued_at=issued_at or utc_timestamp(),
        key_id=signer.verify_key.key_id,
        signature="",
    )
    return Checkpoint(
        length=unsigned.length,
        head_hash=unsigned.head_hash,
        issued_at=unsigned.issued_at,
        key_id=unsigned.key_id,
        signature=signer.sign(unsigned.body()),
    )


def check_against_checkpoint(
    records: Sequence[EventRecord],
    checkpoint: Checkpoint,
    verify_keys: Mapping[str, VerifyKey],
) -> str | None:
    """Return why ``records`` contradict ``checkpoint``, or ``None`` if consistent.

    The log may have grown since the checkpoint, but the first
    ``checkpoint.length`` records must end in ``checkpoint.head_hash``.
    """
    key = verify_keys.get(checkpoint.key_id)
    if key is None:
        return f"unknown checkpoint key {checkpoint.key_id!r}"
    if not key.verify(checkpoint.body(), checkpoint.signature):
        return "checkpoint signature is invalid"
    if len(records) < checkpoint.length:
        return f"log has {len(records)} records, checkpoint attests {checkpoint.length}"
    head = records[checkpoint.length - 1].record_hash if checkpoint.length else GENESIS_HASH
    if head != checkpoint.head_hash:
        return "record at the checkpoint position does not match its head hash"
    return None
