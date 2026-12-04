"""Shared fixtures for backend tests: a throwaway key and a file database."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
from sqlalchemy import Engine, create_engine

from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_backend.security.accounts import AccountStore
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import SigningKey


@pytest.fixture(autouse=True)
def _reset_logging() -> Iterator[None]:
    """Undo ``configure_logging`` after each test.

    The CLI configures logging to write to ``sys.stderr`` as it is at that
    moment, which under ``capsys`` is a capture stream that pytest closes
    when the test ends. Without a reset, the next test to log would write to
    a closed file.
    """
    yield
    structlog.reset_defaults()
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)


@pytest.fixture
def signer() -> SigningKey:
    return SigningKey.generate()


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return create_engine(f"sqlite:///{tmp_path / 'passport.db'}")


@pytest.fixture
def service(engine: Engine, signer: SigningKey) -> PassportService:
    store = EventStore(engine)
    store.create_schema()
    return PassportService(store, signer)


@pytest.fixture
def accounts(engine: Engine) -> AccountStore:
    store = AccountStore(engine)
    store.create_schema()
    return store


@pytest.fixture
def jobs(engine: Engine) -> JobQueue:
    queue = JobQueue(engine)
    queue.create_schema()
    return queue


def manifest(*files: tuple[str, str, int]) -> tuple[str, list[FileEntry]]:
    """A digest and file list as a worker would submit them."""
    entries = [FileEntry(path=p, sha256=h * 64, size=s) for p, h, s in files]
    return digest_from_entries(entries).sha256, entries
