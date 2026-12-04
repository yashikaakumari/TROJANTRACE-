"""Tests for the trojantrace-passport CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trojantrace_backend.cli import is_loopback, main
from trojantrace_common.hashing import FileEntry, digest_from_entries
from trojantrace_common.signing import load_signing_key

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
