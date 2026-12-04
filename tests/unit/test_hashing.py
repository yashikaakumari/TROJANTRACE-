"""Tests for trojantrace_common.hashing.

Expected digests come from hashlib directly or from published SHA-256 test
vectors, never from the function under test.
"""

from __future__ import annotations

import hashlib
import os
import socket
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trojantrace_common.hashing import (
    ArtifactNotFoundError,
    FileEntry,
    InvalidDigestError,
    UnsafeArtifactError,
    digest_from_entries,
    hash_artifact,
    hash_directory,
    sha256_bytes,
    sha256_file,
    verify_digest,
)

# FIPS 180-2 test vectors.
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class TestSha256Bytes:
    def test_known_vectors(self) -> None:
        assert sha256_bytes(b"") == EMPTY_SHA256
        assert sha256_bytes(b"abc") == ABC_SHA256


class TestSha256File:
    def test_known_vector(self, tmp_path: Path) -> None:
        assert sha256_file(_write(tmp_path / "abc.bin", b"abc")) == ABC_SHA256

    def test_empty_file(self, tmp_path: Path) -> None:
        assert sha256_file(_write(tmp_path / "empty", b"")) == EMPTY_SHA256

    @given(data=st.binary(max_size=5000), chunk_size=st.integers(min_value=1, max_value=4096))
    def test_matches_hashlib_for_any_chunk_size(
        self, tmp_path_factory: pytest.TempPathFactory, data: bytes, chunk_size: int
    ) -> None:
        path = _write(tmp_path_factory.mktemp("h") / "blob", data)
        assert sha256_file(path, chunk_size=chunk_size) == hashlib.sha256(data).hexdigest()

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ArtifactNotFoundError):
            sha256_file(tmp_path / "nope")

    def test_rejects_directory(self, tmp_path: Path) -> None:
        with pytest.raises(UnsafeArtifactError):
            sha256_file(tmp_path)

    def test_rejects_symlink(self, tmp_path: Path) -> None:
        target = _write(tmp_path / "real", b"abc")
        link = tmp_path / "link"
        link.symlink_to(target)
        with pytest.raises(UnsafeArtifactError):
            sha256_file(link)

    @pytest.mark.parametrize("chunk_size", [0, -1])
    def test_rejects_non_positive_chunk_size(self, tmp_path: Path, chunk_size: int) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            sha256_file(_write(tmp_path / "f", b"x"), chunk_size=chunk_size)


class TestHashDirectory:
    def test_manifest_contents(self, tmp_path: Path) -> None:
        _write(tmp_path / "b.txt", b"abc")
        _write(tmp_path / "sub" / "a.bin", b"")
        digest = hash_directory(tmp_path)

        assert [(f.path, f.sha256, f.size) for f in digest.files] == [
            ("b.txt", ABC_SHA256, 3),
            ("sub/a.bin", EMPTY_SHA256, 0),
        ]
        assert digest.total_size == 3
        assert digest.sha256 == hashlib.sha256(digest.manifest_json().encode()).hexdigest()

    def test_independent_of_creation_order(self, tmp_path: Path) -> None:
        first, second = tmp_path / "one", tmp_path / "two"
        _write(first / "x", b"1")
        _write(first / "y", b"2")
        _write(second / "y", b"2")
        _write(second / "x", b"1")
        assert hash_directory(first).sha256 == hash_directory(second).sha256

    def test_content_change_changes_digest(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "weights.safetensors", b"original")
        before = hash_directory(tmp_path).sha256
        path.write_bytes(b"tampered")
        assert hash_directory(tmp_path).sha256 != before

    def test_rename_changes_digest(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "a", b"same")
        before = hash_directory(tmp_path).sha256
        path.rename(tmp_path / "b")
        assert hash_directory(tmp_path).sha256 != before

    def test_empty_directories_do_not_contribute(self, tmp_path: Path) -> None:
        _write(tmp_path / "f", b"x")
        before = hash_directory(tmp_path).sha256
        (tmp_path / "empty_dir").mkdir()
        assert hash_directory(tmp_path).sha256 == before

    def test_rejects_symlink_inside_tree(self, tmp_path: Path) -> None:
        outside = _write(tmp_path / "secret", b"outside the artifact")
        artifact = tmp_path / "artifact"
        _write(artifact / "config.json", b"{}")
        (artifact / "escape").symlink_to(outside)
        with pytest.raises(UnsafeArtifactError):
            hash_directory(artifact)

    def test_rejects_symlinked_root(self, tmp_path: Path) -> None:
        real = tmp_path / "real"
        _write(real / "f", b"x")
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        with pytest.raises(UnsafeArtifactError):
            hash_directory(link)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs need POSIX")
    def test_rejects_fifo(self, tmp_path: Path) -> None:
        os.mkfifo(tmp_path / "pipe")
        with pytest.raises(UnsafeArtifactError):
            hash_directory(tmp_path)

    @pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets need POSIX")
    def test_rejects_socket(self, tmp_path: Path) -> None:
        # AF_UNIX paths are limited to about 100 bytes, so bind via a short relative path.
        cwd = Path.cwd()
        os.chdir(tmp_path)
        try:
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind("s")
                with pytest.raises(UnsafeArtifactError):
                    hash_directory(tmp_path)
        finally:
            os.chdir(cwd)

    def test_missing_directory(self, tmp_path: Path) -> None:
        with pytest.raises(ArtifactNotFoundError):
            hash_directory(tmp_path / "nope")

    def test_rejects_file_as_root(self, tmp_path: Path) -> None:
        with pytest.raises(UnsafeArtifactError):
            hash_directory(_write(tmp_path / "f", b"x"))


class TestHashArtifact:
    def test_file(self, tmp_path: Path) -> None:
        assert hash_artifact(_write(tmp_path / "f", b"abc")) == ABC_SHA256

    def test_directory(self, tmp_path: Path) -> None:
        _write(tmp_path / "f", b"abc")
        assert hash_artifact(tmp_path) == hash_directory(tmp_path).sha256

    def test_missing(self, tmp_path: Path) -> None:
        with pytest.raises(ArtifactNotFoundError):
            hash_artifact(tmp_path / "nope")


class TestVerifyDigest:
    def test_match_and_mismatch(self) -> None:
        assert verify_digest(ABC_SHA256, ABC_SHA256)
        assert not verify_digest(ABC_SHA256, EMPTY_SHA256)

    @pytest.mark.parametrize(
        "bad",
        ["", "abc", ABC_SHA256.upper(), ABC_SHA256 + "0", "g" * 64, f" {ABC_SHA256[1:]}"],
    )
    def test_rejects_malformed(self, bad: str) -> None:
        with pytest.raises(InvalidDigestError):
            verify_digest(bad, ABC_SHA256)
        with pytest.raises(InvalidDigestError):
            verify_digest(ABC_SHA256, bad)


class TestHashDirectoryExclusions:
    def test_excluded_top_level_dir_is_ignored(self, tmp_path: Path) -> None:
        _write(tmp_path / "model.safetensors", b"weights")
        before = hash_directory(tmp_path).sha256
        _write(tmp_path / ".cache" / "meta.json", b'{"downloaded_at": 123}')
        assert hash_directory(tmp_path, exclude_dirs=(".cache",)).sha256 == before
        assert hash_directory(tmp_path).sha256 != before

    def test_symlink_inside_excluded_dir_is_ignored(self, tmp_path: Path) -> None:
        _write(tmp_path / "f", b"x")
        (tmp_path / ".cache").mkdir()
        (tmp_path / ".cache" / "link").symlink_to(tmp_path / "f")
        assert hash_directory(tmp_path, exclude_dirs=(".cache",)).files[0].path == "f"

    def test_only_top_level_names_are_excluded(self, tmp_path: Path) -> None:
        _write(tmp_path / "sub" / ".cache" / "f", b"x")
        digest = hash_directory(tmp_path, exclude_dirs=(".cache",))
        assert [f.path for f in digest.files] == ["sub/.cache/f"]


class TestDigestFromEntries:
    def test_matches_hash_directory(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        (tmp_path / "a.txt").write_bytes(b"alpha")
        (tmp_path / "sub" / "b.bin").write_bytes(b"beta")
        on_disk = hash_directory(tmp_path)
        rebuilt = digest_from_entries(list(reversed(on_disk.files)))
        assert rebuilt == on_disk

    def test_any_entry_change_changes_digest(self) -> None:
        entry = FileEntry(path="w.safetensors", sha256="a" * 64, size=10)
        base = digest_from_entries([entry]).sha256
        assert digest_from_entries([FileEntry("w.safetensors", "b" * 64, 10)]).sha256 != base
        assert digest_from_entries([FileEntry("w.safetensors", "a" * 64, 11)]).sha256 != base
        assert digest_from_entries([FileEntry("x.safetensors", "a" * 64, 10)]).sha256 != base

    @pytest.mark.parametrize("path", ["", "/abs", "../up", "a/../b", "a//b", "./a", "a\\b", "a/"])
    def test_rejects_unsafe_paths(self, path: str) -> None:
        with pytest.raises(ValueError, match="invalid manifest path"):
            digest_from_entries([FileEntry(path=path, sha256="a" * 64, size=1)])

    def test_rejects_duplicates_bad_digest_and_negative_size(self) -> None:
        entry = FileEntry(path="a", sha256="a" * 64, size=1)
        with pytest.raises(ValueError, match="duplicate"):
            digest_from_entries([entry, entry])
        with pytest.raises(InvalidDigestError):
            digest_from_entries([FileEntry(path="a", sha256="A" * 64, size=1)])
        with pytest.raises(ValueError, match="negative"):
            digest_from_entries([FileEntry(path="a", sha256="a" * 64, size=-1)])
