"""Tests for the trojantrace-passport CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from trojantrace_backend.cli import is_loopback, load_worker_keys, main
from trojantrace_backend.schema import current_revision
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import SigningKey, load_signing_key

ALL_INTERFACES = "0.0.0.0"  # noqa: S104  (asserting that binding here is refused)


def test_keygen_creates_private_key_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key_path = tmp_path / "passport.key"
    assert main(["keygen", "--out", str(key_path)]) == 0
    key_id = capsys.readouterr().out.strip().removeprefix("key_id=")
    assert load_signing_key(key_path).verify_key.key_id == key_id
    assert main(["keygen", "--out", str(key_path)]) == 1


def test_hash_prints_a_registrable_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text("{}")
    args = ["hash", str(model), "--name", "m", "--version", "1", "--source", "local"]
    assert main(args) == 0
    body = json.loads(capsys.readouterr().out)
    files = [FileEntry(**f) for f in body["files"]]
    assert digest_from_entries(files).sha256 == body["digest"]
    assert (
        main(["hash", str(tmp_path / "missing"), "--name", "m", "--version", "1", "--source", "x"])
        == 1
    )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("::1", True),
        ("localhost", True),
        (ALL_INTERFACES, False),
        ("example.org", False),
    ],
)
def test_is_loopback(host: str, expected: bool) -> None:
    assert is_loopback(host) is expected


def test_serve_refuses_public_bind(tmp_path: Path) -> None:
    args = [
        "serve",
        "--db",
        str(tmp_path / "p.db"),
        "--key",
        str(tmp_path / "k"),
        "--quarantine",
        str(tmp_path / "q"),
        "--host",
        ALL_INTERFACES,
    ]
    assert main(args) == 2


@pytest.mark.parametrize("flag", ["--max-upload-mb", "--rate-burst", "--rate-per-second"])
def test_serve_limits_must_be_positive(tmp_path: Path, flag: str) -> None:
    args = ["serve", "--db", "p.db", "--key", "k", "--quarantine", "q", flag, "0"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_user_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "state" / "p.db")
    accounts = AccountStore(create_engine(f"sqlite:///{db}"))

    assert main(["user", "add", "--db", db, "--name", "alice", "--role", "analyst"]) == 0
    first = capsys.readouterr().out.strip()
    principal = accounts.authenticate(first)
    assert principal is not None
    assert principal.role is Role.ANALYST
    assert main(["user", "add", "--db", db, "--name", "alice", "--role", "admin"]) == 1

    assert main(["user", "token", "--db", db, "--name", "alice"]) == 0
    second = capsys.readouterr().out.strip()
    assert second != first
    assert accounts.authenticate(second) is not None
    assert main(["user", "token", "--db", db, "--name", "nobody"]) == 1

    monkeypatch.setattr("sys.stdin", io.StringIO(first + "\n"))
    assert main(["user", "revoke", "--db", db]) == 0
    assert accounts.authenticate(first) is None
    monkeypatch.setattr("sys.stdin", io.StringIO(first + "\n"))
    assert main(["user", "revoke", "--db", db]) == 1

    assert main(["user", "disable", "--db", db, "--name", "alice"]) == 0
    assert accounts.authenticate(second) is None
    assert main(["user", "disable", "--db", db, "--name", "nobody"]) == 1


def test_user_add_rejects_unknown_role(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["user", "add", "--db", str(tmp_path / "p.db"), "--name", "bob", "--role", "root"])


def test_pubkey_and_worker_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key_path = tmp_path / "worker.key"
    assert main(["keygen", "--out", str(key_path)]) == 0
    capsys.readouterr()
    assert main(["pubkey", "--key", str(key_path)]) == 0
    pem = capsys.readouterr().out
    (tmp_path / "worker.pub").write_text(pem)
    keys = load_worker_keys([f"worker-a={tmp_path / 'worker.pub'}"])
    assert keys["worker-a"].key_id == load_signing_key(key_path).verify_key.key_id
    assert main(["pubkey", "--key", str(tmp_path / "missing.key")]) == 1


@pytest.mark.parametrize("spec", ["worker-a", "=x", "worker-a="])
def test_worker_key_spec_must_be_name_equals_path(spec: str) -> None:
    with pytest.raises(ValueError, match="NAME=PATH"):
        load_worker_keys([spec])


def test_worker_key_names_must_be_unique(tmp_path: Path) -> None:
    pub = tmp_path / "w.pub"
    pub.write_bytes(SigningKey.generate().verify_key.to_pem())
    with pytest.raises(ValueError, match="twice"):
        load_worker_keys([f"w={pub}", f"w={pub}"])


def test_serve_refuses_bad_worker_key(tmp_path: Path) -> None:
    args = ["serve", "--db", "p.db", "--key", "k", "--quarantine", "q"]
    assert main([*args, "--worker-key", f"w={tmp_path / 'missing.pub'}"]) == 1


def test_migrate_with_a_file(tmp_path: Path) -> None:
    db = tmp_path / "state" / "control.db"
    assert main(["migrate", "--db", str(db)]) == 0
    assert current_revision(create_engine(f"sqlite:///{db}")) == "0001"


def test_migrate_with_a_url_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "env.db"
    monkeypatch.setenv("TT_DATABASE_URL", f"sqlite:///{db}")
    assert main(["migrate"]) == 0
    assert current_revision(create_engine(f"sqlite:///{db}")) == "0001"


@pytest.mark.parametrize("url", ["", "mysql://u@localhost/db", "not a url"])
def test_migrate_needs_a_supported_database(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TT_DATABASE_URL", url)
    assert main(["migrate"]) == 1
