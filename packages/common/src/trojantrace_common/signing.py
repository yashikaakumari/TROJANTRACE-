"""Ed25519 signing for integrity records (Passport events, result bundles).

A signature proves that the holder of the private key approved these exact
bytes. Like a hash, it says nothing about whether a model behaves safely.

Keys are stored as PEM (PKCS#8 private, SubjectPublicKeyInfo public).
Private key files must not be readable by group or others on POSIX systems;
:func:`load_signing_key` refuses them, the same way OpenSSH refuses
world-readable keys.
"""

from __future__ import annotations

import binascii
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from trojantrace_common.hashing import sha256_bytes

KEY_ID_LENGTH: Final[int] = 16
"""Hex characters of the public key fingerprint used as a key ID."""


class SigningError(Exception):
    """A key could not be loaded or is stored unsafely."""


@dataclass(frozen=True, slots=True)
class VerifyKey:
    """An Ed25519 public key that can check signatures."""

    _key: Ed25519PublicKey

    @classmethod
    def from_pem(cls, data: bytes) -> VerifyKey:
        """Load a SubjectPublicKeyInfo PEM.

        Raises:
            SigningError: the data is not an Ed25519 public key.
        """
        try:
            key = serialization.load_pem_public_key(data)
        except ValueError as exc:
            raise SigningError("not a PEM public key") from exc
        if not isinstance(key, Ed25519PublicKey):
            raise SigningError("public key is not Ed25519")
        return cls(key)

    def to_pem(self) -> bytes:
        """SubjectPublicKeyInfo PEM."""
        return self._key.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    @property
    def key_id(self) -> str:
        """Short fingerprint: SHA-256 of the raw public key, first 16 hex chars."""
        raw = self._key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return sha256_bytes(raw)[:KEY_ID_LENGTH]

    def verify(self, message: bytes, signature_hex: str) -> bool:
        """True only if ``signature_hex`` is a valid signature of ``message``."""
        try:
            signature = binascii.unhexlify(signature_hex)
        except (binascii.Error, ValueError):
            return False
        try:
            self._key.verify(signature, message)
        except InvalidSignature:
            return False
        return True


@dataclass(frozen=True, slots=True)
class SigningKey:
    """An Ed25519 private key."""

    _key: Ed25519PrivateKey

    @classmethod
    def generate(cls) -> SigningKey:
        """Create a new random key."""
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_pem(cls, data: bytes) -> SigningKey:
        """Load an unencrypted PKCS#8 PEM private key.

        Raises:
            SigningError: the data is not an Ed25519 private key.
        """
        try:
            key = serialization.load_pem_private_key(data, password=None)
        except (ValueError, TypeError) as exc:
            raise SigningError("not an unencrypted PEM private key") from exc
        if not isinstance(key, Ed25519PrivateKey):
            raise SigningError("private key is not Ed25519")
        return cls(key)

    def to_pem(self) -> bytes:
        """Unencrypted PKCS#8 PEM. Write it only to a file with mode 0600."""
        return self._key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    @property
    def verify_key(self) -> VerifyKey:
        """The matching public key."""
        return VerifyKey(self._key.public_key())

    def sign(self, message: bytes) -> str:
        """Signature of ``message`` as lowercase hex (128 characters)."""
        return self._key.sign(message).hex()


def write_signing_key(key: SigningKey, path: Path) -> None:
    """Write ``key`` to a new file readable only by its owner.

    Raises:
        FileExistsError: ``path`` already exists (keys are never overwritten).
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key.to_pem())


def load_signing_key(path: Path) -> SigningKey:
    """Load a private key file, refusing group or world readable files on POSIX.

    Raises:
        SigningError: the file is missing, unsafe or not an Ed25519 key.
    """
    try:
        mode = path.stat().st_mode
    except FileNotFoundError as exc:
        raise SigningError(f"signing key not found: {path}") from exc
    if os.name == "posix" and mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SigningError(f"signing key {path} must not be accessible by group or others")
    return SigningKey.from_pem(path.read_bytes())
