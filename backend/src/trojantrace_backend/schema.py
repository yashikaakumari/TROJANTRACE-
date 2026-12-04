"""The control plane schema as a whole, and migrations to reach it.

Production databases are created and upgraded with Alembic (``upgrade``).
The ``create_schema`` methods on each store remain for tests and throwaway
SQLite files; a test checks that both paths give the same schema.
"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, MetaData

from trojantrace_backend.jobs import queue
from trojantrace_backend.passport import store
from trojantrace_backend.security import accounts

MIGRATIONS = Path(__file__).parent / "migrations"


def target_metadata() -> MetaData:
    """Every table the control plane uses, in one MetaData."""
    combined = MetaData()
    for source in (store.metadata, accounts.metadata, queue.metadata):
        for table in source.tables.values():
            table.to_metadata(combined)
    return combined


def _config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    return config


def upgrade(engine: Engine, revision: str = "head") -> None:
    """Migrate the database to ``revision`` (default: the latest)."""
    store.append_only_ddl(engine.dialect.name)  # refuse unsupported dialects early
    config = _config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)


def current_revision(engine: Engine) -> str | None:
    """The revision the database is at, or None if it was never migrated."""
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()
