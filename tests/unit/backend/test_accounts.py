"""Tests for users, roles and API tokens."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, select

from trojantrace_backend.security.accounts import (
    ROLE_PERMISSIONS,
    TOKEN_PREFIX,
    AccountError,
    AccountStore,
    Permission,
    Role,
    hash_token,
    tokens_table,
)


@pytest.fixture
def accounts(engine: Engine) -> AccountStore:
    store = AccountStore(engine)
    store.create_schema()
    return store


def test_role_permissions_are_nested() -> None:
    assert (
        ROLE_PERMISSIONS[Role.VIEWER]
        < ROLE_PERMISSIONS[Role.ANALYST]
        < ROLE_PERMISSIONS[Role.ADMIN]
    )
    assert ROLE_PERMISSIONS[Role.ADMIN] == frozenset(Permission) - {Permission.JOBS_WORK}


def test_worker_role_can_only_work_jobs() -> None:
    assert ROLE_PERMISSIONS[Role.WORKER] == {Permission.JOBS_WORK}
    assert all(
        Permission.JOBS_WORK not in ROLE_PERMISSIONS[r] for r in Role if r is not Role.WORKER
    )


def test_create_user_and_authenticate(accounts: AccountStore) -> None:
    token = accounts.create_user("alice", Role.ANALYST)
    assert token.startswith(TOKEN_PREFIX)
    assert len(token) > 40
    principal = accounts.authenticate(token)
    assert principal is not None
    assert (principal.username, principal.role) == ("alice", Role.ANALYST)
    assert principal.can(Permission.UPLOAD)
    assert not principal.can(Permission.CHECKPOINT)


def test_only_token_hashes_are_stored(accounts: AccountStore, engine: Engine) -> None:
    token = accounts.create_user("alice", Role.VIEWER)
    with engine.connect() as connection:
        stored = connection.execute(select(tokens_table.c.token_hash)).scalars().all()
    assert stored == [hash_token(token)]
    assert token not in stored


@pytest.mark.parametrize(
    "token", ["", "tt_wrong", "Bearer tt_x", "no-prefix-at-all", "tt_" + "a" * 200]
)
def test_unknown_or_malformed_tokens_fail(accounts: AccountStore, token: str) -> None:
    accounts.create_user("alice", Role.ADMIN)
    assert accounts.authenticate(token) is None


def test_revocation_and_disable(accounts: AccountStore) -> None:
    first = accounts.create_user("alice", Role.ADMIN)
    user_id = accounts.user_id("alice")
    assert user_id is not None
    second = accounts.issue_token(user_id)
    assert accounts.revoke_token(first)
    assert not accounts.revoke_token(first)
    assert accounts.authenticate(first) is None
    assert accounts.authenticate(second) is not None
    assert accounts.disable_user("alice")
    assert accounts.authenticate(second) is None
    assert not accounts.disable_user("nobody")
    assert accounts.user_id("nobody") is None


@pytest.mark.parametrize("name", ["Al", "ALICE", "1alice", "a" * 65, "al ice"])
def test_invalid_usernames(accounts: AccountStore, name: str) -> None:
    with pytest.raises(AccountError, match="username"):
        accounts.create_user(name, Role.VIEWER)


def test_duplicate_username(accounts: AccountStore) -> None:
    accounts.create_user("alice", Role.VIEWER)
    with pytest.raises(AccountError, match="exists"):
        accounts.create_user("alice", Role.ADMIN)
