"""Users, roles and API tokens.

Tokens are 256-bit random strings shown once at creation. Only their SHA-256
is stored, so a database leak does not reveal usable tokens. Because tokens
are random rather than chosen by people, a fast hash is sufficient here;
password hashing (Argon2) is only needed once human passwords exist.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from sqlalchemy import (
    Boolean,
    Column,
    Engine,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    insert,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError

from trojantrace_backend.passport.chain import utc_timestamp
from trojantrace_common.hashing import sha256_bytes

TOKEN_PREFIX: Final[str] = "tt_"  # noqa: S105  # nosec B105  (a prefix, not a secret)
USERNAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.-]{2,63}")


class Role(StrEnum):
    """Account roles: three nested human roles, and a separate service role."""

    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"
    WORKER = "worker"


class Permission(StrEnum):
    """Actions the API checks before doing anything."""

    PASSPORT_READ = "passport:read"
    PASSPORT_WRITE = "passport:write"
    UPLOAD = "upload"
    CHECKPOINT = "checkpoint"
    JOBS_SUBMIT = "jobs:submit"
    JOBS_WORK = "jobs:work"
    EVIDENCE_READ = "evidence:read"


ROLE_PERMISSIONS: Final[dict[Role, frozenset[Permission]]] = {
    Role.VIEWER: frozenset({Permission.PASSPORT_READ, Permission.EVIDENCE_READ}),
    Role.ANALYST: frozenset(
        {
            Permission.PASSPORT_READ,
            Permission.EVIDENCE_READ,
            Permission.PASSPORT_WRITE,
            Permission.UPLOAD,
            Permission.JOBS_SUBMIT,
        }
    ),
    Role.ADMIN: frozenset(Permission) - {Permission.JOBS_WORK},
    # Workers are services: they may only take jobs and report on them.
    Role.WORKER: frozenset({Permission.JOBS_WORK}),
}


class AccountError(ValueError):
    """An account operation is invalid; the message is safe to show."""


@dataclass(frozen=True, slots=True)
class Principal:
    """The authenticated caller of a request."""

    user_id: int
    username: str
    role: Role

    def can(self, permission: Permission) -> bool:
        """True if this caller's role grants ``permission``."""
        return permission in ROLE_PERMISSIONS[self.role]


metadata = MetaData()

users_table = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("username", String(64), nullable=False, unique=True),
    Column("role", String(16), nullable=False),
    Column("disabled", Boolean, nullable=False, default=False),
    Column("created_at", String(32), nullable=False),
)

tokens_table = Table(
    "api_tokens",
    metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id"), nullable=False, index=True),
    Column("created_at", String(32), nullable=False),
    Column("revoked_at", String(32), nullable=True),
)


def hash_token(token: str) -> str:
    """SHA-256 of a token, as stored in the database."""
    return sha256_bytes(token.encode("utf-8"))


class AccountStore:
    """Creates users, issues and revokes tokens, and authenticates requests."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_schema(self) -> None:
        """Create the users and token tables if missing."""
        metadata.create_all(self._engine)

    def create_user(self, username: str, role: Role) -> str:
        """Create a user and return their first token (shown only once).

        Raises:
            AccountError: invalid username or the name is taken.
        """
        if not USERNAME_PATTERN.fullmatch(username):
            raise AccountError("username must be 3 to 64 of a-z, 0-9, '_', '.', '-'")
        try:
            with self._engine.begin() as connection:
                key = connection.execute(
                    insert(users_table).values(
                        username=username,
                        role=role.value,
                        disabled=False,
                        created_at=utc_timestamp(),
                    )
                ).inserted_primary_key
                if key is None:  # pragma: no cover  (SQLite always returns the key)
                    raise AccountError("could not create user")
                user_id = key[0]
        except IntegrityError as exc:
            raise AccountError(f"user {username!r} already exists") from exc
        return self.issue_token(int(user_id))

    def issue_token(self, user_id: int) -> str:
        """Issue a new token for an existing user."""
        token = TOKEN_PREFIX + secrets.token_urlsafe(32)
        with self._engine.begin() as connection:
            connection.execute(
                insert(tokens_table).values(
                    token_hash=hash_token(token), user_id=user_id, created_at=utc_timestamp()
                )
            )
        return token

    def revoke_token(self, token: str) -> bool:
        """Revoke a token; returns False if it was unknown or already revoked."""
        with self._engine.begin() as connection:
            result = connection.execute(
                update(tokens_table)
                .where(tokens_table.c.token_hash == hash_token(token))
                .where(tokens_table.c.revoked_at.is_(None))
                .values(revoked_at=utc_timestamp())
            )
        return result.rowcount == 1

    def disable_user(self, username: str) -> bool:
        """Disable a user so none of their tokens work; False if unknown."""
        with self._engine.begin() as connection:
            result = connection.execute(
                update(users_table).where(users_table.c.username == username).values(disabled=True)
            )
        return result.rowcount == 1

    def user_id(self, username: str) -> int | None:
        """ID of ``username``, or None."""
        with self._engine.connect() as connection:
            row = connection.execute(
                select(users_table.c.id).where(users_table.c.username == username)
            ).first()
        return None if row is None else int(row[0])

    def authenticate(self, token: str) -> Principal | None:
        """The principal for a valid, unrevoked token of an enabled user, else None."""
        if not token.startswith(TOKEN_PREFIX) or len(token) > 128:
            return None
        query = (
            select(users_table.c.id, users_table.c.username, users_table.c.role)
            .join(tokens_table, tokens_table.c.user_id == users_table.c.id)
            .where(tokens_table.c.token_hash == hash_token(token))
            .where(tokens_table.c.revoked_at.is_(None))
            .where(users_table.c.disabled.is_(False))
        )
        with self._engine.connect() as connection:
            row = connection.execute(query).first()
        if row is None:
            return None
        return Principal(user_id=int(row.id), username=str(row.username), role=Role(row.role))
