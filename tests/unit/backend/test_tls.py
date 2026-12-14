"""Tests for the private CA and the API's TLS listener."""

from __future__ import annotations

import socket
import ssl
import stat
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding
from cryptography.x509.oid import ExtendedKeyUsageOID

from trojantrace_backend.security.tls import (
    TLSError,
    check_server_files,
    create_authority,
    initialize,
    issue_server_certificate,
)


def test_authority_can_only_sign_leaf_certificates() -> None:
    ca = create_authority("test CA")
    constraints = ca.certificate.extensions.get_extension_for_class(x509.BasicConstraints).value
    usage = ca.certificate.extensions.get_extension_for_class(x509.KeyUsage).value
    assert constraints.ca is True
    assert constraints.path_length == 0
    assert usage.key_cert_sign is True
    assert usage.digital_signature is False


def test_server_certificate_is_signed_by_the_authority() -> None:
    ca = create_authority("test CA")
    server = issue_server_certificate(ca, ["api", "127.0.0.1"])
    server.certificate.verify_directly_issued_by(ca.certificate)
    names = server.certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["api"]
    assert [str(ip) for ip in names.get_values_for_type(x509.IPAddress)] == ["127.0.0.1"]
    usage = server.certificate.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert list(usage) == [ExtendedKeyUsageOID.SERVER_AUTH]
    constraints = server.certificate.extensions.get_extension_for_class(x509.BasicConstraints)
    assert constraints.value.ca is False


def test_server_certificate_never_outlives_its_authority() -> None:
    ca = create_authority("short CA", days=2)
    server = issue_server_certificate(ca, ["api"], days=90)
    assert server.certificate.not_valid_after_utc <= ca.certificate.not_valid_after_utc


@pytest.mark.parametrize("names", [[], [""], ["has space"], ["a/b"]])
def test_bad_names_are_refused(names: list[str]) -> None:
    with pytest.raises(TLSError):
        issue_server_certificate(create_authority("test CA"), names)


def test_days_must_be_positive() -> None:
    with pytest.raises(TLSError):
        create_authority("test CA", days=0)
    with pytest.raises(TLSError):
        issue_server_certificate(create_authority("test CA"), ["api"], days=0)


def test_initialize_writes_private_keys_owner_only_and_never_overwrites(tmp_path: Path) -> None:
    initialize(tmp_path, ["api"])
    for name in ("ca.key", "server.key"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
    for name in ("ca.pem", "server.pem"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o644
    before = (tmp_path / "ca.key").read_bytes()
    with pytest.raises(TLSError, match="refusing to overwrite"):
        initialize(tmp_path, ["api"])
    assert (tmp_path / "ca.key").read_bytes() == before


def test_check_server_files(tmp_path: Path) -> None:
    initialize(tmp_path, ["api"])
    check_server_files(tmp_path / "server.pem", tmp_path / "server.key")
    with pytest.raises(TLSError, match="does not match"):
        check_server_files(tmp_path / "server.pem", tmp_path / "ca.key")
    with pytest.raises(TLSError, match="cannot load"):
        check_server_files(tmp_path / "missing.pem", tmp_path / "server.key")
    with pytest.raises(TLSError, match="cannot load"):
        check_server_files(tmp_path / "server.key", tmp_path / "server.key")


async def _hello(scope: dict[str, Any], receive: Any, send: Any) -> None:
    assert scope["type"] == "http"
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"hello"})


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.fixture
def tls_server(tmp_path: Path) -> Iterator[tuple[int, Path]]:
    """A real Uvicorn listener with a certificate from the private CA."""
    initialize(tmp_path, ["localhost", "127.0.0.1"])
    port = _free_port()
    config = uvicorn.Config(
        _hello,
        host="127.0.0.1",
        port=port,
        ssl_certfile=str(tmp_path / "server.pem"),
        ssl_keyfile=str(tmp_path / "server.key"),
        log_level="error",
        lifespan="off",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:  # pragma: no cover
            raise RuntimeError("server did not start")
        time.sleep(0.02)
    yield port, tmp_path / "ca.pem"
    server.should_exit = True
    thread.join(timeout=10)


def _https_get(port: int, context: ssl.SSLContext) -> bytes:
    with (
        socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
        context.wrap_socket(raw, server_hostname="127.0.0.1") as tls,
    ):
        tls.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        chunks = []
        while chunk := tls.recv(4096):
            chunks.append(chunk)
    return b"".join(chunks)


def test_a_client_that_trusts_the_private_ca_connects(tls_server: tuple[int, Path]) -> None:
    port, ca = tls_server
    response = _https_get(port, ssl.create_default_context(cafile=str(ca)))
    assert response.startswith(b"HTTP/1.1 200")
    assert b"hello" in response


def test_a_client_without_the_ca_refuses_the_server(tls_server: tuple[int, Path]) -> None:
    port, _ = tls_server
    other = create_authority("other CA").certificate.public_bytes(Encoding.PEM).decode()
    context = ssl.create_default_context(cadata=other)
    with pytest.raises(ssl.SSLCertVerificationError):
        _https_get(port, context)


def test_plain_http_gets_no_answer(tls_server: tuple[int, Path]) -> None:
    port, _ = tls_server
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        raw.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        reply = raw.recv(4096)
    assert b"hello" not in reply
    assert not reply.startswith(b"HTTP/1.1 200")
