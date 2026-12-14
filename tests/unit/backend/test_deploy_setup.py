"""Tests for first-run deployment secrets and the CLI's TLS and setup commands."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import pytest
from cryptography import x509
from sqlalchemy import create_engine, make_url

from trojantrace_backend import cli
from trojantrace_backend.cli import main
from trojantrace_backend.deploy import (
    COMPLETE_MARKER,
    DatabaseSettings,
    SetupError,
    database_url,
    setup,
)
from trojantrace_backend.schema import current_revision
from trojantrace_backend.security.tls import check_server_files, initialize
from trojantrace_common.signing import load_signing_key

ALL_INTERFACES = "0.0.0.0"  # noqa: S104  (binding here is the case under test)

SECRET_FILES = ["ca/ca.key", "api/server.key", "api/signing.key", "api/database_url", "db/password"]


def test_setup_creates_each_service_folder(tmp_path: Path) -> None:
    assert setup(tmp_path, ["api"], DatabaseSettings()) is True
    for name in SECRET_FILES:
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600, name
    for folder in ("api", "db", "public", "ca"):
        assert stat.S_IMODE((tmp_path / folder).stat().st_mode) == 0o700, folder
    assert (tmp_path / COMPLETE_MARKER).is_file()
    assert sorted(p.name for p in (tmp_path / "public").iterdir()) == ["ca.pem"]
    load_signing_key(tmp_path / "api" / "signing.key")
    check_server_files(tmp_path / "api" / "server.pem", tmp_path / "api" / "server.key")
    server = x509.load_pem_x509_certificate((tmp_path / "api" / "server.pem").read_bytes())
    ca = x509.load_pem_x509_certificate((tmp_path / "public" / "ca.pem").read_bytes())
    server.verify_directly_issued_by(ca)


def test_database_url_carries_the_postgres_password(tmp_path: Path) -> None:
    setup(tmp_path, ["api"], DatabaseSettings(host="db", name="tt_db", user="tt"))
    password = (tmp_path / "db" / "password").read_text()
    url = make_url((tmp_path / "api" / "database_url").read_text())
    assert len(password) >= 40
    assert url.password == password
    assert (url.drivername, url.host, url.port, url.database, url.username) == (
        "postgresql+psycopg",
        "db",
        5432,
        "tt_db",
        "tt",
    )


def test_database_url_escapes_special_characters() -> None:
    awkward = "p:w/@?#"  # a test value with every character a URL treats specially
    url = make_url(database_url(DatabaseSettings(user="a@b"), awkward))
    assert url.username == "a@b"
    assert url.password == awkward


def test_a_finished_setup_is_left_alone(tmp_path: Path) -> None:
    setup(tmp_path, ["api"], DatabaseSettings())
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert setup(tmp_path, ["api"], DatabaseSettings()) is False
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_a_partial_setup_is_refused(tmp_path: Path) -> None:
    (tmp_path / "api").mkdir()
    with pytest.raises(SetupError, match="no finished setup"):
        setup(tmp_path, ["api"], DatabaseSettings())


def test_setup_needs_an_existing_folder(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="not a directory"):
        setup(tmp_path / "missing", ["api"], DatabaseSettings())


def test_setup_and_tls_commands(tmp_path: Path) -> None:
    assert main(["setup", "--dir", str(tmp_path / "s")]) == 1  # missing folder
    (tmp_path / "s").mkdir()
    assert main(["setup", "--dir", str(tmp_path / "s"), "--api-name", "api.internal"]) == 0
    assert main(["setup", "--dir", str(tmp_path / "s")]) == 0  # already done
    cert = x509.load_pem_x509_certificate((tmp_path / "s" / "api" / "server.pem").read_bytes())
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["api.internal"]

    assert main(["tls", "init", "--dir", str(tmp_path / "t"), "--name", "localhost"]) == 0
    assert main(["tls", "init", "--dir", str(tmp_path / "t"), "--name", "localhost"]) == 1


def _serve_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "serve",
        "--db",
        str(tmp_path / "p.db"),
        "--key",
        str(tmp_path / "k"),
        "--quarantine",
        str(tmp_path / "q"),
        *extra,
    ]


def test_serve_needs_both_tls_files(tmp_path: Path) -> None:
    assert main(_serve_args(tmp_path, "--tls-cert", str(tmp_path / "c.pem"))) == 2
    assert main(_serve_args(tmp_path, "--tls-key", str(tmp_path / "c.key"))) == 2


def test_serve_refuses_a_public_bind_without_tls(tmp_path: Path) -> None:
    assert main(_serve_args(tmp_path, "--host", ALL_INTERFACES)) == 2


def test_serve_refuses_unusable_tls_files(tmp_path: Path) -> None:
    initialize(tmp_path / "tls", ["api"])
    args = _serve_args(
        tmp_path,
        "--host",
        ALL_INTERFACES,
        "--tls-cert",
        str(tmp_path / "tls" / "server.pem"),
        "--tls-key",
        str(tmp_path / "tls" / "ca.key"),
    )
    assert main(args) == 1


def test_serve_binds_publicly_only_with_tls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_serve(*args: Any, **kwargs: Any) -> int:
        calls.append({"args": args, **kwargs})
        return 0

    monkeypatch.setattr(cli, "_serve", fake_serve)
    initialize(tmp_path / "tls", ["api"])
    cert, key = tmp_path / "tls" / "server.pem", tmp_path / "tls" / "server.key"
    args = _serve_args(
        tmp_path, "--host", ALL_INTERFACES, "--tls-cert", str(cert), "--tls-key", str(key)
    )
    assert main(args) == 0
    assert calls[0]["args"][2] == ALL_INTERFACES
    assert calls[0]["tls"] == (cert, key)


def test_database_url_from_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "file.db"
    url_file = tmp_path / "database_url"
    url_file.write_text(f"sqlite:///{db}\n")
    monkeypatch.delenv("TT_DATABASE_URL", raising=False)
    monkeypatch.setenv("TT_DATABASE_URL_FILE", str(url_file))
    assert main(["migrate"]) == 0
    assert current_revision(create_engine(f"sqlite:///{db}")) == "0001"


def test_database_url_file_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TT_DATABASE_URL", raising=False)
    monkeypatch.setenv("TT_DATABASE_URL_FILE", str(tmp_path / "missing"))
    assert main(["migrate"]) == 1
    monkeypatch.setenv("TT_DATABASE_URL", f"sqlite:///{tmp_path / 'x.db'}")
    (tmp_path / "missing").write_text(f"sqlite:///{tmp_path / 'y.db'}")
    assert main(["migrate"]) == 1  # both set
