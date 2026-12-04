"""Tests for trojantrace_common.signing."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ec import SECP256R1, generate_private_key

from trojantrace_common.signing import (
    SigningError,
    SigningKey,
    VerifyKey,
    load_signing_key,
    write_signing_key,
)

POSIX = pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX only")


def test_sign_and_verify_roundtrip() -> None:
    key = SigningKey.generate()
    signature = key.sign(b"record")
    assert len(signature) == 128
    assert key.verify_key.verify(b"record", signature)


def test_verification_fails_on_any_change() -> None:
    key = SigningKey.generate()
    signature = key.sign(b"record")
    flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
    assert not key.verify_key.verify(b"recorD", signature)
    assert not key.verify_key.verify(b"record", flipped)
    assert not key.verify_key.verify(b"record", "not hex")
    assert not key.verify_key.verify(b"record", "abc")
    assert not SigningKey.generate().verify_key.verify(b"record", signature)


def test_pem_roundtrip_and_key_id() -> None:
    key = SigningKey.generate()
    restored = SigningKey.from_pem(key.to_pem())
    public = VerifyKey.from_pem(key.verify_key.to_pem())
    assert restored.verify_key.key_id == key.verify_key.key_id == public.key_id
    assert len(public.key_id) == 16
    assert public.verify(b"m", restored.sign(b"m"))
    assert SigningKey.generate().verify_key.key_id != key.verify_key.key_id


def test_rejects_non_ed25519_and_garbage_keys() -> None:
    ec = generate_private_key(SECP256R1())
    ec_private = ec.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    ec_public = ec.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    with pytest.raises(SigningError, match="not Ed25519"):
        SigningKey.from_pem(ec_private)
    with pytest.raises(SigningError, match="not Ed25519"):
        VerifyKey.from_pem(ec_public)
    with pytest.raises(SigningError):
        SigningKey.from_pem(b"garbage")
    with pytest.raises(SigningError):
        VerifyKey.from_pem(b"garbage")


@POSIX
def test_write_and_load_key_file(tmp_path: Path) -> None:
    path = tmp_path / "passport.key"
    key = SigningKey.generate()
    write_signing_key(key, path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert load_signing_key(path).verify_key.key_id == key.verify_key.key_id
    with pytest.raises(FileExistsError):
        write_signing_key(SigningKey.generate(), path)


@POSIX
def test_load_refuses_readable_key_file(tmp_path: Path) -> None:
    path = tmp_path / "passport.key"
    write_signing_key(SigningKey.generate(), path)
    path.chmod(0o644)
    with pytest.raises(SigningError, match="group or others"):
        load_signing_key(path)


def test_load_missing_key(tmp_path: Path) -> None:
    with pytest.raises(SigningError, match="not found"):
        load_signing_key(tmp_path / "missing.key")
