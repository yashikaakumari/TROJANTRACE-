"""Tests for upload validation and the quarantine store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
import stat
import struct
import zipfile
from collections.abc import AsyncIterator, Iterable
from io import BytesIO
from pathlib import Path

import pytest

from trojantrace_backend.security.uploads import (
    QuarantineStore,
    StoredUpload,
    UploadError,
    UploadTooLargeError,
    check_filename,
    forbidden_format,
)


def safetensors_bytes(header: object, data: bytes) -> bytes:
    raw = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + data


def valid_safetensors() -> bytes:
    header = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
    }
    return safetensors_bytes(header, bytes(12))


async def _chunks(parts: Iterable[bytes]) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


def receive(
    store: QuarantineStore,
    filename: str,
    data: bytes,
    *,
    content_length: int | None = None,
    chunk: int = 5,
) -> StoredUpload:
    parts = [data[i : i + chunk] for i in range(0, len(data), chunk)]
    return asyncio.run(store.receive(filename, _chunks(parts), content_length))


@pytest.fixture
def store(tmp_path: Path) -> QuarantineStore:
    return QuarantineStore(tmp_path / "quarantine", max_bytes=1024)


def stored_files(store: QuarantineStore) -> list[Path]:
    return [p for p in store.root.iterdir() if p.is_file()]


def incoming_files(store: QuarantineStore) -> list[Path]:
    return list((store.root / ".incoming").iterdir())


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "a-b_c.1.txt", "x.MODEL"])
def test_accepted_names(name: str) -> None:
    assert check_filename(name) == Path(name).suffix.lower()


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".hidden.json",
        "../etc.json",
        "dir/model.json",
        "dir\\model.json",
        "a..json",
        "mödel.json",
        "spaced name.json",
        "x" * 201 + ".json",
    ],
)
def test_refused_names(name: str) -> None:
    with pytest.raises(UploadError, match="file name"):
        check_filename(name)


@pytest.mark.parametrize("name", ["model.pt", "model.bin", "model.pkl", "model.ckpt", "noext"])
def test_refused_suffixes(name: str) -> None:
    with pytest.raises(UploadError, match="not allowed"):
        check_filename(name)


def test_forbidden_format_detects_every_pickle_protocol() -> None:
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        assert forbidden_format(pickle.dumps({"a": 1}, protocol=protocol)[:8]) == "pickle"


def test_forbidden_format_detects_zip() -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.pkl", b"x")
    assert forbidden_format(buffer.getvalue()[:8]) is not None


def test_forbidden_format_passes_other_content() -> None:
    assert forbidden_format(b'{"a": 1}') is None
    assert forbidden_format(b"") is None
    assert forbidden_format(b"\x80") is None


def test_valid_safetensors_is_stored_read_only(store: QuarantineStore) -> None:
    data = valid_safetensors()
    result = receive(store, "model.safetensors", data, content_length=len(data))
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.size == len(data)
    assert result.kind == "safetensors"
    target = store.path_of(result.sha256)
    assert target.read_bytes() == data
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    assert incoming_files(store) == []


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("config.json", b'{"vocab_size": 10}'),
        ("notes.txt", "plain text, ünïcode".encode()),
        ("tokenizer.model", b"\x0a\x05hello"),
    ],
)
def test_other_types_are_stored(store: QuarantineStore, name: str, data: bytes) -> None:
    result = receive(store, name, data)
    assert store.path_of(result.sha256).read_bytes() == data


def test_duplicate_upload_is_deduplicated(store: QuarantineStore) -> None:
    first = receive(store, "a.json", b"[1, 2]")
    second = receive(store, "b.json", b"[1, 2]")
    assert first.sha256 == second.sha256
    assert second.filename == "b.json"
    assert len(stored_files(store)) == 1
    assert incoming_files(store) == []


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "notes.txt", "x.model"])
def test_pickle_is_refused_whatever_its_name(store: QuarantineStore, name: str) -> None:
    payload = pickle.dumps({"weights": [1, 2, 3]}, protocol=4)
    with pytest.raises(UploadError, match="pickle"):
        receive(store, name, payload)
    assert stored_files(store) == []
    assert incoming_files(store) == []


def test_zip_container_is_refused(store: QuarantineStore) -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps([1]))
    with pytest.raises(UploadError, match="zip"):
        receive(store, "model.safetensors", buffer.getvalue())
    assert stored_files(store) == []


def test_declared_length_over_limit_is_refused_before_reading(store: QuarantineStore) -> None:
    read: list[bytes] = []

    async def body() -> AsyncIterator[bytes]:
        read.append(b"x")
        yield b"x"

    with pytest.raises(UploadTooLargeError):
        asyncio.run(store.receive("a.json", body(), 1025))
    assert read == []
    assert incoming_files(store) == []


def test_streamed_overflow_is_refused(store: QuarantineStore) -> None:
    with pytest.raises(UploadTooLargeError):
        receive(store, "a.txt", b"a" * 1025, content_length=None, chunk=100)
    assert stored_files(store) == []
    assert incoming_files(store) == []


def test_lying_content_length_is_still_enforced(store: QuarantineStore) -> None:
    with pytest.raises(UploadTooLargeError):
        receive(store, "a.txt", b"a" * 2000, content_length=10, chunk=512)


def test_exact_limit_is_accepted(store: QuarantineStore) -> None:
    result = receive(store, "a.txt", b"a" * 1024)
    assert result.size == 1024


def test_empty_upload_is_refused(store: QuarantineStore) -> None:
    with pytest.raises(UploadError, match="empty"):
        receive(store, "a.txt", b"")
    assert incoming_files(store) == []


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.json", b"{not json", "not valid json"),
        ("a.txt", b"\xff\xfe\x00bad", "not valid txt"),
    ],
)
def test_text_content_must_match_type(
    store: QuarantineStore, name: str, data: bytes, message: str
) -> None:
    with pytest.raises(UploadError, match=message):
        receive(store, name, data)


def _tensor(start: int, end: int, dtype: str = "U8") -> dict[str, object]:
    return {"dtype": dtype, "shape": [end - start], "data_offsets": [start, end]}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x01\x00\x00", "too short"),
        (struct.pack("<Q", 1) + b"{", "header length"),
        (struct.pack("<Q", 500) + b"{}", "header length"),
        (struct.pack("<Q", 4) + b"\xff\xfe{}", "not valid JSON"),
        (safetensors_bytes([1, 2], b""), "JSON object"),
        (safetensors_bytes({"__metadata__": {"a": 1}}, b""), "__metadata__"),
        (safetensors_bytes({"t": {"dtype": "F32"}}, b""), "exactly dtype"),
        (safetensors_bytes({"t": _tensor(0, 4, dtype="OBJECT")}, bytes(4)), "unknown dtype"),
        (
            safetensors_bytes(
                {"t": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 4]}}, bytes(4)
            ),
            "invalid shape",
        ),
        (safetensors_bytes({"t": _tensor(0, 8)}, bytes(4)), "outside the file"),
        (
            safetensors_bytes(
                {"t": {"dtype": "U8", "shape": [4], "data_offsets": [4, 0]}}, bytes(4)
            ),
            "outside the file",
        ),
        (safetensors_bytes({"a": _tensor(0, 4), "b": _tensor(2, 6)}, bytes(6)), "overlap"),
        (safetensors_bytes({"a": _tensor(0, 2), "b": _tensor(4, 6)}, bytes(6)), "gaps"),
        (safetensors_bytes({"a": _tensor(0, 4)}, bytes(6)), "does not match"),
    ],
)
def test_malformed_safetensors_is_refused(
    store: QuarantineStore, data: bytes, message: str
) -> None:
    with pytest.raises(UploadError, match=message):
        receive(store, "model.safetensors", data)
    assert stored_files(store) == []
    assert incoming_files(store) == []


def test_store_rejects_non_positive_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        QuarantineStore(tmp_path, max_bytes=0)


def test_text_size_limit(store: QuarantineStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trojantrace_backend.security.uploads.MAX_TEXT_BYTES", 4)
    with pytest.raises(UploadError, match="limited"):
        receive(store, "a.json", b"[1, 2]")


def test_quarantine_directories_are_private(store: QuarantineStore) -> None:
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    assert stat.S_IMODE((store.root / ".incoming").stat().st_mode) == 0o700
