"""Shared fixtures for backend tests: a throwaway key and a file database."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine

from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_backend.security.accounts import AccountStore
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import SigningKey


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


def manifest(*files: tuple[str, str, int]) -> tuple[str, list[FileEntry]]:
    """A digest and file list as a worker would submit them."""
    entries = [FileEntry(path=p, sha256=h * 64, size=s) for p, h, s in files]
    return digest_from_entries(entries).sha256, entries
