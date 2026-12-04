"""Validated uploads into a content-addressed quarantine directory.

Uploaded files are untrusted. They are streamed to disk with a hard size
limit, checked by name, type and content, and stored read-only under their
SHA-256. The control plane never opens them again; only sandboxed workers do.

Pickle-based files (raw pickles, and the zip archives PyTorch uses for
``.pt`` and ``.bin``) can execute code when loaded, so they are refused
whatever their name, instead of being "scanned" and possibly let through.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

FILENAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
ALLOWED_SUFFIXES: Final[frozenset[str]] = frozenset({".safetensors", ".json", ".txt", ".model"})
MAX_SAFETENSORS_HEADER: Final[int] = 100 * 1024 * 1024
MAX_TEXT_BYTES: Final[int] = 64 * 1024 * 1024
SAFETENSORS_DTYPES: Final[frozenset[str]] = frozenset(
    {
        "BOOL", "U8", "I8", "I16", "U16", "I32", "U32", "I64", "U64",
        "F8_E4M3", "F8_E5M2", "F16", "BF16", "F32", "F64",
    }
)  # fmt: skip
_ZIP_MAGICS: Final[tuple[bytes, ...]] = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


class UploadError(ValueError):
    """The upload is refused; the message is safe to show to the caller."""


class UploadTooLargeError(UploadError):
    """The upload exceeds the size limit."""


@dataclass(frozen=True, slots=True)
class StoredUpload:
    """A validated file in quarantine."""

    sha256: str
    size: int
    filename: str
    kind: str


def check_filename(filename: str) -> str:
    """Return the lowercase suffix of an acceptable file name.

    Raises:
        UploadError: the name has a path, hidden or odd characters, ``..``,
            or a suffix outside the allow list.
    """
    if not FILENAME_PATTERN.fullmatch(filename) or ".." in filename:
        raise UploadError("file name must be 1 to 200 of A-Z, a-z, 0-9, '.', '_', '-'")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        allowed = ", ".join(sorted(ALLOWED_SUFFIXES))
        raise UploadError(f"file type {suffix or '(none)'} is not allowed; allowed: {allowed}")
    return suffix


def forbidden_format(head: bytes) -> str | None:
    """Name of a refused serialization format detected from the first bytes."""
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pickle"
    if head[:4] in _ZIP_MAGICS:
        return "zip archive (PyTorch .pt/.bin pickle container)"
    return None


def check_safetensors(path: Path) -> None:
    """Validate a safetensors header against the file it describes.

    Raises:
        UploadError: the header is missing, oversized, not a JSON object, or
            describes tensors that do not tile the data section exactly.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise UploadError("safetensors file is too short")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len < 2 or header_len > MAX_SAFETENSORS_HEADER or 8 + header_len > size:
            raise UploadError("safetensors header length is invalid")
        raw = handle.read(header_len)
    try:
        header = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadError("safetensors header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise UploadError("safetensors header must be a JSON object")
    data_size = size - 8 - header_len
    spans: list[tuple[int, int]] = []
    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict) or not all(isinstance(v, str) for v in info.values()):
                raise UploadError("safetensors __metadata__ must map strings to strings")
            continue
        spans.append(_tensor_span(name, info, data_size))
    position = 0
    for start, end in sorted(spans):
        if start != position:
            raise UploadError("safetensors tensors overlap or leave gaps")
        position = end
    if position != data_size:
        raise UploadError("safetensors data section does not match the header")


def _tensor_span(name: str, info: object, data_size: int) -> tuple[int, int]:
    if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
        raise UploadError(f"tensor {name!r} must have exactly dtype, shape and data_offsets")
    shape, offsets = info["shape"], info["data_offsets"]
    if info["dtype"] not in SAFETENSORS_DTYPES:
        raise UploadError(f"tensor {name!r} has an unknown dtype")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise UploadError(f"tensor {name!r} has an invalid shape")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(o, int) for o in offsets)
        or not 0 <= offsets[0] <= offsets[1] <= data_size
    ):
        raise UploadError(f"tensor {name!r} points outside the file")
    return offsets[0], offsets[1]


def check_text(path: Path, suffix: str) -> None:
    """``.json`` must parse; ``.txt`` must be UTF-8.

    Raises:
        UploadError: the content does not match its type or is too large.
    """
    if path.stat().st_size > MAX_TEXT_BYTES:
        raise UploadError(f"{suffix} files are limited to {MAX_TEXT_BYTES} bytes")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
        if suffix == ".json":
            json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadError(f"content is not valid {suffix.lstrip('.')}") from exc


class QuarantineStore:
    """Receives uploads and keeps accepted files read-only under their SHA-256."""

    def __init__(self, root: Path, max_bytes: int) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self.root = root
        self.max_bytes = max_bytes
        self._incoming = root / ".incoming"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._incoming.mkdir(exist_ok=True, mode=0o700)

    def path_of(self, sha256: str) -> Path:
        """Where a stored upload lives."""
        return self.root / sha256

    async def receive(
        self, filename: str, chunks: AsyncIterator[bytes], content_length: int | None
    ) -> StoredUpload:
        """Stream, validate and store one upload.

        Raises:
            UploadTooLargeError: the declared or actual size exceeds the limit.
            UploadError: the name, format or content is refused.
        """
        suffix = check_filename(filename)
        if content_length is not None and content_length > self.max_bytes:
            raise UploadTooLargeError(f"upload exceeds the {self.max_bytes} byte limit")
        fd, tmp_name = _temp_file(self._incoming)
        tmp = Path(tmp_name)
        try:
            digest, size = await self._write(fd, chunks)
            with tmp.open("rb") as handle:
                refused = forbidden_format(handle.read(8))
            if refused is not None:
                raise UploadError(f"{refused} files are not accepted")
            if suffix == ".safetensors":
                check_safetensors(tmp)
            elif suffix in (".json", ".txt"):
                check_text(tmp, suffix)
            target = self.path_of(digest)
            if target.exists():
                tmp.unlink()
            else:
                tmp.chmod(0o444)
                tmp.replace(target)
            return StoredUpload(sha256=digest, size=size, filename=filename, kind=suffix[1:])
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    async def _write(self, fd: int, chunks: AsyncIterator[bytes]) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with os.fdopen(fd, "wb") as handle:
            async for chunk in chunks:
                size += len(chunk)
                if size > self.max_bytes:
                    raise UploadTooLargeError(f"upload exceeds the {self.max_bytes} byte limit")
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise UploadError("upload is empty")
        return digest.hexdigest(), size


def _temp_file(directory: Path) -> tuple[int, str]:
    import tempfile

    return tempfile.mkstemp(dir=directory, prefix="upload-")
