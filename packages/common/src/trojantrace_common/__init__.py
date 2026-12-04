"""Shared utilities for TrojanTrace X (hashing, structured logging)."""

from trojantrace_common.hashing import (
    ArtifactNotFoundError,
    DirectoryDigest,
    FileEntry,
    HashingError,
    InvalidDigestError,
    UnsafeArtifactError,
    hash_artifact,
    hash_directory,
    sha256_bytes,
    sha256_file,
    verify_digest,
)
from trojantrace_common.structured_logging import configure_logging, get_logger

__all__ = [
    "ArtifactNotFoundError",
    "DirectoryDigest",
    "FileEntry",
    "HashingError",
    "InvalidDigestError",
    "UnsafeArtifactError",
    "configure_logging",
    "get_logger",
    "hash_artifact",
    "hash_directory",
    "sha256_bytes",
    "sha256_file",
    "verify_digest",
]
