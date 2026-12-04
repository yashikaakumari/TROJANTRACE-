"""The control plane on PostgreSQL: append-only triggers, accounts and jobs.

Runs when ``TT_POSTGRES_URL`` names a database the test may wipe (the CI
``postgres`` job provides one); skipped otherwise.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DatabaseError

from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import SigningKey

URL = os.environ.get("TT_POSTGRES_URL", "")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="needs TT_POSTGRES_URL"),
]


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = create_engine(URL)
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    yield engine
    engine.dispose()


@pytest.fixture
def service(engine: Engine) -> PassportService:
    store = EventStore(engine)
    store.create_schema()
    return PassportService(store, SigningKey.generate())


def register(service: PassportService, version: str) -> None:
    files = [FileEntry(path="model.safetensors", sha256="a" * 64, size=10)]
    digest = digest_from_entries(files).sha256
    service.register_version("m", version, digest=digest, files=files, source="test")


def test_passport_round_trip(service: PassportService) -> None:
    register(service, "1")
    register(service, "2")
    service.record_event("m", "1", "note", {"text": "hello"})
    report = service.verify()
    assert report.valid
    assert report.length == 3


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE passport_events SET subject = 'x'",
        "DELETE FROM passport_events",
        "TRUNCATE passport_events",
    ],
)
def test_event_table_is_append_only(
    engine: Engine, service: PassportService, statement: str
) -> None:
    register(service, "1")
    with pytest.raises(DatabaseError, match="append-only"), engine.begin() as connection:
        connection.execute(text(statement))
    assert service.verify().length == 1


def test_schema_creation_is_idempotent(engine: Engine, service: PassportService) -> None:
    EventStore(engine).create_schema()
    register(service, "1")
    assert service.verify().valid


def test_accounts(engine: Engine) -> None:
    accounts = AccountStore(engine)
    accounts.create_schema()
    token = accounts.create_user("alice", Role.ANALYST)
    principal = accounts.authenticate(token)
    assert principal is not None
    assert principal.role is Role.ANALYST
    assert accounts.revoke_token(token)
    assert accounts.authenticate(token) is None


def test_concurrent_claims(engine: Engine) -> None:
    queue = JobQueue(engine)
    queue.create_schema()
    submitted = {queue.submit("inspect_safetensors", "ab" * 32, {}, "alice").id for _ in range(30)}
    claimed: list[str] = []
    lock = threading.Lock()

    def work(name: str) -> None:
        while (job := queue.claim(name, lease_seconds=60)) is not None:
            with lock:
                claimed.append(job.id)

    threads = [threading.Thread(target=work, args=(f"worker-{i}",)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == sorted(submitted)


def test_concurrent_appends_keep_the_chain(service: PassportService) -> None:
    register(service, "1")
    errors: list[Exception] = []

    def note(i: int) -> None:
        try:
            service.record_event("m", "1", "note", {"i": i})
        except Exception as exc:  # noqa: BLE001  (collected and asserted below)
            errors.append(exc)

    threads = [threading.Thread(target=note, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    report = service.verify()
    assert report.valid
    assert report.length + len(errors) == 5


def test_migrations_on_postgres(engine: Engine) -> None:
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    from trojantrace_backend.schema import current_revision, target_metadata, upgrade

    upgrade(engine)
    assert current_revision(engine) == "0001"
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), target_metadata())
    assert diff == []
    with pytest.raises(DatabaseError, match="append-only"), engine.begin() as connection:
        connection.execute(text("TRUNCATE passport_events"))
