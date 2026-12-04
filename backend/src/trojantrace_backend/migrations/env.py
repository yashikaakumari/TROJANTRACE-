"""Alembic environment: migrate the connection handed over by ``schema.upgrade``."""

from __future__ import annotations

from alembic import context

from trojantrace_backend.schema import target_metadata

connection = context.config.attributes["connection"]
context.configure(
    connection=connection,
    target_metadata=target_metadata(),
    render_as_batch=connection.dialect.name == "sqlite",
)
with context.begin_transaction():
    context.run_migrations()
