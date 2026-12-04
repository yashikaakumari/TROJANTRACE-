"""Migrations build the same schema the stores expect, with the triggers."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, create_engine, create_mock_engine, text
from sqlalchemy.exc import DatabaseError

from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore, StoreError
from trojantrace_backend.schema import _config, current_revision, target_metadata, upgrade
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import SigningKey


@pytest.fixture
def migrated(tmp_path: Path) -> Engine:
    engine = create_engine(f"sqlite:///{tmp_path / 'migrated.db'}")
    upgrade(engine)
    return engine


def test_upgrade_reaches_head(migrated: Engine) -> None:
    assert current_revision(migrated) == "0001"
    upgrade(migrated)  # idempotent
    assert current_revision(migrated) == "0001"


def test_fresh_database_has_no_revision(tmp_path: Path) -> None:
    assert current_revision(create_engine(f"sqlite:///{tmp_path / 'new.db'}")) is None


def test_migrations_match_the_models(migrated: Engine) -> None:
    with migrated.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), target_metadata())
    assert diff == []


def test_migrated_database_works(migrated: Engine) -> None:
    service = PassportService(EventStore(migrated), SigningKey.generate())
    files = [FileEntry(path="m.safetensors", sha256="a" * 64, size=1)]
    service.register_version(
        "m", "1", digest=digest_from_entries(files).sha256, files=files, source="t"
    )
    assert service.verify().valid
    token = AccountStore(migrated).create_user("alice", Role.VIEWER)
    assert AccountStore(migrated).authenticate(token) is not None
    job = JobQueue(migrated).submit("inspect_safetensors", "ab" * 32, {}, "alice")
    assert JobQueue(migrated).get(job.id).status == "queued"
    with pytest.raises(DatabaseError, match="append-only"), migrated.begin() as connection:
        connection.execute(text("DELETE FROM passport_events"))


def test_downgrade_is_refused(migrated: Engine) -> None:
    config = _config()
    with migrated.begin() as connection:
        config.attributes["connection"] = connection
        with pytest.raises(RuntimeError, match="refusing"):
            command.downgrade(config, "base")


def test_unsupported_dialect_is_refused() -> None:
    with pytest.raises(StoreError, match="not supported"):
        upgrade(cast(Engine, create_mock_engine("mysql://", lambda *a, **k: None)))
