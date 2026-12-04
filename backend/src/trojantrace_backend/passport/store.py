"""Append-only storage for Passport events.

Database triggers reject every ``UPDATE`` and ``DELETE`` on the event table.
That is defense in depth only: anyone with full database access can drop the
triggers, which is the case the hash chain and checkpoints exist to expose.

SQLite and PostgreSQL are supported, each with its own triggers (PostgreSQL
also refuses ``TRUNCATE``). Other dialects are refused rather than run
without the append-only guard.
"""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import (
    Column,
    Engine,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    event,
    insert,
    select,
    text,
)
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from trojantrace_backend.passport.chain import EventRecord

metadata = MetaData()

events_table = Table(
    "passport_events",
    metadata,
    Column("seq", Integer, primary_key=True, autoincrement=False),
    Column("event_type", String(64), nullable=False),
    Column("subject", String(300), nullable=False, index=True),
    Column("payload_json", Text, nullable=False),
    Column("recorded_at", String(32), nullable=False),
    Column("prev_hash", String(64), nullable=False, unique=True),
    Column("key_id", String(16), nullable=False),
    Column("record_hash", String(64), nullable=False, unique=True),
    Column("signature", String(128), nullable=False),
)

_SQLITE_TRIGGERS = (
    """
    CREATE TRIGGER IF NOT EXISTS passport_events_no_update
    BEFORE UPDATE ON passport_events
    BEGIN SELECT RAISE(ABORT, 'passport_events is append-only'); END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS passport_events_no_delete
    BEFORE DELETE ON passport_events
    BEGIN SELECT RAISE(ABORT, 'passport_events is append-only'); END
    """,
)


_POSTGRES_TRIGGERS = (
    """
    CREATE OR REPLACE FUNCTION passport_events_append_only() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'passport_events is append-only';
    END
    $$
    """,
    """
    CREATE OR REPLACE TRIGGER passport_events_no_change
    BEFORE UPDATE OR DELETE ON passport_events
    FOR EACH ROW EXECUTE FUNCTION passport_events_append_only()
    """,
    """
    CREATE OR REPLACE TRIGGER passport_events_no_truncate
    BEFORE TRUNCATE ON passport_events
    FOR EACH STATEMENT EXECUTE FUNCTION passport_events_append_only()
    """,
)

SUPPORTED_DIALECTS = ("sqlite", "postgresql")


def append_only_ddl(dialect: str) -> tuple[str, ...]:
    """Statements that make ``passport_events`` append-only on ``dialect``.

    Raises:
        StoreError: the dialect has no append-only guard.
    """
    if dialect == "sqlite":
        return _SQLITE_TRIGGERS
    if dialect == "postgresql":
        return _POSTGRES_TRIGGERS
    raise StoreError(f"dialect {dialect!r} is not supported (use SQLite or PostgreSQL)")


class StoreError(RuntimeError):
    """The store cannot be used or an append lost a race twice."""


def _enable_wal(dbapi_connection: object, _: object) -> None:
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


class EventStore:
    """Reads and appends Passport events; never updates or deletes them."""

    def __init__(self, engine: Engine) -> None:
        append_only_ddl(engine.dialect.name)  # refuses unsupported dialects
        self._engine = engine
        if engine.dialect.name == "sqlite" and engine.url.database not in (None, "", ":memory:"):
            event.listen(engine, "connect", _enable_wal)

    def create_schema(self) -> None:
        """Create the event table and its append-only triggers if missing."""
        metadata.create_all(self._engine)
        with self._engine.begin() as connection:
            for statement in append_only_ddl(self._engine.dialect.name):
                connection.execute(text(statement))

    def records(self) -> list[EventRecord]:
        """All records in sequence order."""
        with self._engine.connect() as connection:
            rows = connection.execute(select(events_table).order_by(events_table.c.seq))
            return [EventRecord(**row._asdict()) for row in rows]

    def records_for(self, subject: str) -> list[EventRecord]:
        """Records about one subject, in sequence order."""
        query = (
            select(events_table)
            .where(events_table.c.subject == subject)
            .order_by(events_table.c.seq)
        )
        with self._engine.connect() as connection:
            return [EventRecord(**row._asdict()) for row in connection.execute(query)]

    def append(self, build: Callable[[EventRecord | None], EventRecord]) -> EventRecord:
        """Append the record returned by ``build(last_record)``.

        Runs in one transaction. If another writer appended first, the unique
        ``seq`` and ``prev_hash`` constraints reject the insert and the build
        is retried once on top of the new head.

        Raises:
            StoreError: the append lost the race twice.
        """
        for _ in range(2):
            try:
                with self._engine.begin() as connection:
                    record = build(self._last(connection))
                    connection.execute(insert(events_table).values(**_row(record)))
                    return record
            except IntegrityError:
                continue
        raise StoreError("could not append: concurrent writers kept winning")

    @staticmethod
    def _last(connection: Connection) -> EventRecord | None:
        row = connection.execute(
            select(events_table).order_by(events_table.c.seq.desc()).limit(1)
        ).first()
        return None if row is None else EventRecord(**row._asdict())


def _row(record: EventRecord) -> dict[str, object]:
    return {
        "seq": record.seq,
        "event_type": record.event_type,
        "subject": record.subject,
        "payload_json": record.payload_json,
        "recorded_at": record.recorded_at,
        "prev_hash": record.prev_hash,
        "key_id": record.key_id,
        "record_hash": record.record_hash,
        "signature": record.signature,
    }
