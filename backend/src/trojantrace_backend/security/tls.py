"""A private certificate authority for TLS inside one deployment.

The API refuses to listen on anything but loopback without TLS. In the
Compose stack the dashboard reaches the API over a private container
network, so the API needs a certificate for a name like ``api`` that no
public authority will issue. :func:`create_authority` makes a small CA and
:func:`issue_server_certificate` signs a server certificate with it; the
dashboard trusts only that CA.

Keys are ECDSA P-256. Private keys are written with mode 0600 and nothing is
ever overwritten.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

CA_DAYS = 365
SERVER_DAYS = 90
_BACKDATE = dt.timedelta(minutes=5)  # tolerate small clock differences between containers


class TLSError(Exception):
    """A certificate or key could not be created, read or written."""


@dataclass(frozen=True, slots=True)
class Authority:
    """A CA certificate and its private key."""

    certificate: x509.Certificate
    key: ec.EllipticCurvePrivateKey


@dataclass(frozen=True, slots=True)
class ServerCertificate:
    """A server certificate and its private key."""

    certificate: x509.Certificate
    key: ec.EllipticCurvePrivateKey


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def create_authority(common_name: str, *, days: int = CA_DAYS) -> Authority:
    """A self-signed CA that may sign server certificates only (path length 0)."""
    if days < 1:
        raise TLSError("days must be at least 1")
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = _now()
    public = key.public_key()
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _BACKDATE)
        .not_valid_after(now + dt.timedelta(days=days))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
        .sign(key, hashes.SHA256())
    )
    return Authority(certificate, key)


def _subject_alternative_names(names: list[str]) -> list[x509.GeneralName]:
    result: list[x509.GeneralName] = []
    for name in names:
        try:
            result.append(x509.IPAddress(ipaddress.ip_address(name)))
        except ValueError:
            if not name or any(c.isspace() or c in "/\\" for c in name):
                raise TLSError(f"not a host name or IP address: {name!r}") from None
            result.append(x509.DNSName(name))
    return result


def issue_server_certificate(
    authority: Authority, names: list[str], *, days: int = SERVER_DAYS
) -> ServerCertificate:
    """A server certificate for ``names`` (host names or IP addresses), signed by ``authority``."""
    if not names:
        raise TLSError("give at least one name")
    alternative_names = _subject_alternative_names(names)  # validates every name first
    if days < 1:
        raise TLSError("days must be at least 1")
    ca_not_after = authority.certificate.not_valid_after_utc
    now = _now()
    not_after = min(now + dt.timedelta(days=days), ca_not_after)
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key()
    ca_public = authority.key.public_key()
    certificate = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0])]))
        .issuer_name(authority.certificate.subject)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _BACKDATE)
        .not_valid_after(not_after)
        .add_extension(x509.SubjectAlternativeName(alternative_names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_public), critical=False
        )
        .sign(authority.key, hashes.SHA256())
    )
    return ServerCertificate(certificate, key)


def write_new_file(path: Path, data: bytes, mode: int) -> None:
    """Write a file that must not exist yet, with ``mode`` from the start."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
        raise TLSError(f"{path} exists; refusing to overwrite it") from None
    except OSError as exc:
        raise TLSError(f"cannot create {path}: {exc}") from exc
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def private_key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def certificate_pem(certificate: x509.Certificate) -> bytes:
    return certificate.public_bytes(serialization.Encoding.PEM)


CA_CERT = "ca.pem"
CA_KEY = "ca.key"
SERVER_CERT = "server.pem"
SERVER_KEY = "server.key"


def initialize(
    directory: Path, names: list[str], *, common_name: str = "TrojanTrace X private CA"
) -> None:
    """Create a CA and a server certificate for ``names`` in ``directory``.

    Writes ``ca.pem``, ``ca.key``, ``server.pem`` and ``server.key``. Keys get
    mode 0600, certificates 0644. Refuses if any of them exists, so a running
    deployment's keys are never replaced by accident.
    """
    directory.mkdir(parents=True, exist_ok=True)
    targets = [directory / n for n in (CA_CERT, CA_KEY, SERVER_CERT, SERVER_KEY)]
    existing = [str(p) for p in targets if p.exists() or p.is_symlink()]
    if existing:
        raise TLSError(f"refusing to overwrite: {', '.join(existing)}")
    authority = create_authority(common_name)
    server = issue_server_certificate(authority, names)
    write_new_file(directory / CA_KEY, private_key_pem(authority.key), 0o600)
    write_new_file(directory / SERVER_KEY, private_key_pem(server.key), 0o600)
    write_new_file(directory / CA_CERT, certificate_pem(authority.certificate), 0o644)
    write_new_file(directory / SERVER_CERT, certificate_pem(server.certificate), 0o644)


def check_server_files(cert: Path, key: Path) -> None:
    """Fail early, with a clear message, if the files cannot serve TLS.

    Raises:
        TLSError: a file is missing, unreadable or malformed, the key does not
            match the certificate, or the certificate is not valid now.
    """
    try:
        certificate = x509.load_pem_x509_certificate(cert.read_bytes())
        private = serialization.load_pem_private_key(key.read_bytes(), password=None)
    except (OSError, ValueError, TypeError) as exc:
        raise TLSError(f"cannot load TLS files: {exc}") from exc
    public_cert = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    public_key = private.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    if public_cert != public_key:
        raise TLSError("the TLS key does not match the certificate")
    now = _now()
    if not certificate.not_valid_before_utc <= now <= certificate.not_valid_after_utc:
        raise TLSError("the TLS certificate is not valid now")
