"""Content hashing for model artifacts, datasets and experiment outputs.

These functions establish *integrity* (the bytes are exactly what was
registered). They say nothing about *behavioral* safety: a backdoored model
has a perfectly valid SHA-256. Callers must never present a matching digest as
evidence that a model is safe.

Design notes:

* Files are streamed in fixed-size chunks, so multi-gigabyte checkpoints hash
  in constant memory.
* A directory digest is computed over a canonical manifest (sorted POSIX
  relative paths, per-file SHA-256 and size), so it is independent of
  filesystem iteration order and of the host operating system.
* Symbolic links and other non-regular files are rejected by default. An
  uploaded artifact containing a symlink could otherwise make us hash, and
  later load, a file outside the artifact directory.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import stat
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DEFAULT_CHUNK_SIZE: Final[int] = 1024 * 1024
"""Bytes read per iteration when streaming a file (1 MiB)."""

MANIFEST_VERSION: Final[int] = 1
"""Bumped whenever the manifest serialization changes, so old digests stay interpretable."""

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class HashingError(Exception):
    """Base class for all hashing failures."""


class ArtifactNotFoundError(HashingError):
    """The path to hash does not exist."""


class UnsafeArtifactError(HashingError):
    """The artifact contains an entry we refuse to follow (symlink, device, socket, FIFO)."""


class InvalidDigestError(HashingError, ValueError):
    """A supplied digest is not a lowercase 64-character SHA-256 hex string."""


@dataclass(frozen=True, slots=True)
class FileEntry:
    """One file inside a directory manifest."""

    path: str
    """Path relative to the manifest root, POSIX separators."""
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class DirectoryDigest:
    """Deterministic digest of a directory tree."""

    sha256: str
    """SHA-256 of the canonical JSON manifest."""
    files: tuple[FileEntry, ...]
    """Entries sorted by path."""

    @property
    def total_size(self) -> int:
        """Sum of all file sizes in bytes."""
        return sum(entry.size for entry in self.files)

    def manifest_json(self) -> str:
        """Return the canonical manifest that :attr:`sha256` was computed over."""
        return _canonical_manifest(self.files)


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Stream ``path`` and return its lowercase hex SHA-256.

    Raises:
        ArtifactNotFoundError: ``path`` does not exist.
        UnsafeArtifactError: ``path`` is a symlink or not a regular file.
        ValueError: ``chunk_size`` is not positive.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    _require_regular_file(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(
    root: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    exclude_dirs: Collection[str] = (),
) -> DirectoryDigest:
    """Return a deterministic digest of every regular file below ``root``.

    Empty directories do not contribute to the digest, because they carry no
    model or dataset content.

    Args:
        root: Directory to hash.
        chunk_size: Bytes read per iteration.
        exclude_dirs: Names of top-level subdirectories of ``root`` to skip
            entirely, e.g. ``(".cache",)`` for download tool metadata that
            contains timestamps. Only exact top-level names are matched, so
            exclusions cannot hide files deeper in the tree by accident.

    Raises:
        ArtifactNotFoundError: ``root`` does not exist.
        UnsafeArtifactError: ``root`` is not a real directory, or the tree
            contains a symlink or non-regular file.
    """
    try:
        root_mode = root.lstat().st_mode
    except FileNotFoundError as exc:
        raise ArtifactNotFoundError(f"directory not found: {root}") from exc
    if not stat.S_ISDIR(root_mode):
        raise UnsafeArtifactError(f"not a real directory (symlink or file): {root}")

    excluded = frozenset(exclude_dirs)
    entries: list[FileEntry] = []
    for path in root.rglob("*"):
        if path.relative_to(root).parts[0] in excluded:
            continue
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise UnsafeArtifactError(f"refusing non-regular file in artifact: {path}")
        entries.append(
            FileEntry(
                path=path.relative_to(root).as_posix(),
                sha256=sha256_file(path, chunk_size=chunk_size),
                size=path.stat().st_size,
            )
        )

    files = tuple(sorted(entries, key=lambda entry: entry.path))
    return DirectoryDigest(sha256=sha256_bytes(_canonical_manifest(files).encode()), files=files)


def hash_artifact(path: Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 of a file, or the manifest digest of a directory."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise ArtifactNotFoundError(f"artifact not found: {path}") from exc
    if stat.S_ISDIR(mode):
        return hash_directory(path, chunk_size=chunk_size).sha256
    return sha256_file(path, chunk_size=chunk_size)


def digest_from_entries(entries: Collection[FileEntry]) -> DirectoryDigest:
    """Rebuild a :class:`DirectoryDigest` from a file list without touching disk.

    Used by services that receive a manifest computed elsewhere: the digest
    is recomputed from the entries, so a manifest whose claimed digest does
    not match its own file list can be rejected.

    Raises:
        InvalidDigestError: an entry has a malformed SHA-256.
        ValueError: a path is empty, absolute, contains ``..`` or a
            backslash, appears twice, or a size is negative.
    """
    seen: set[str] = set()
    for entry in entries:
        if not _SHA256_HEX.fullmatch(entry.sha256):
            raise InvalidDigestError(f"not a lowercase SHA-256 hex digest: {entry.sha256!r}")
        parts = entry.path.split("/")
        if (
            not entry.path
            or entry.path.startswith("/")
            or "\\" in entry.path
            or any(part in ("", ".", "..") for part in parts)
        ):
            raise ValueError(f"invalid manifest path: {entry.path!r}")
        if entry.path in seen:
            raise ValueError(f"duplicate manifest path: {entry.path!r}")
        if entry.size < 0:
            raise ValueError(f"negative size for {entry.path!r}")
        seen.add(entry.path)
    files = tuple(sorted(entries, key=lambda e: e.path))
    return DirectoryDigest(sha256=sha256_bytes(_canonical_manifest(files).encode()), files=files)


def verify_digest(actual: str, expected: str) -> bool:
    """Compare two SHA-256 hex digests in constant time.

    Raises:
        InvalidDigestError: either value is not a lowercase 64-character hex string.
    """
    for value in (actual, expected):
        if not _SHA256_HEX.fullmatch(value):
            raise InvalidDigestError(f"not a lowercase SHA-256 hex digest: {value!r}")
    return hmac.compare_digest(actual, expected)


def _require_regular_file(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise ArtifactNotFoundError(f"file not found: {path}") from exc
    if not stat.S_ISREG(mode):
        raise UnsafeArtifactError(f"not a regular file (symlink, directory or device): {path}")


def _canonical_manifest(files: tuple[FileEntry, ...]) -> str:
    payload = {
        "version": MANIFEST_VERSION,
        "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in files],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
