"""Fetching pinned models and datasets with safety checks and hashes.

Rules enforced here:

* Only a full commit SHA is accepted as a revision, so "the same model" means
  the same bytes.
* Model downloads are restricted to configuration, tokenizer and
  ``*.safetensors`` files. Pickle-based weight files (``.bin``, ``.pt``,
  ``.pkl``) can execute code on load and are never downloaded or loaded.
* ``trust_remote_code`` is never enabled anywhere in this package.
* Every fetched artifact is hashed with :mod:`trojantrace_common.hashing`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from huggingface_hub import hf_hub_download, snapshot_download

from trojantrace_common.hashing import hash_directory, sha256_file
from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.config import HubDatasetSource, HubModelSource

_log = get_logger("ml.sources")

MODEL_ALLOW_PATTERNS: Final[tuple[str, ...]] = (
    "*.json",
    "*.safetensors",
    "*.txt",
    "LICENSE",
)
UNSAFE_WEIGHT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
)


class UnsafeModelError(RuntimeError):
    """A model directory contains a file format we refuse to load."""


@dataclass(frozen=True, slots=True)
class FetchedArtifact:
    """A downloaded artifact and its integrity digest."""

    path: Path
    sha256: str
    source: str
    revision: str


def fetch_model(source: HubModelSource, cache_root: Path) -> FetchedArtifact:
    """Download a pinned model snapshot (safetensors only) and hash it.

    The snapshot is written to ``cache_root/<owner>__<name>@<revision>``.

    Raises:
        UnsafeModelError: the snapshot contains no safetensors weights, or
            contains a pickle-based weight file.
    """
    target = cache_root / f"{source.repo_id.replace('/', '__')}@{source.revision}"
    _log.info("model_fetch_started", repo_id=source.repo_id, revision=source.revision)
    snapshot_download(
        repo_id=source.repo_id,
        revision=source.revision,
        local_dir=target,
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
    )
    assert_safe_model_dir(target)
    digest = hash_directory(target, exclude_dirs=(".cache",)).sha256
    _log.info("model_fetch_finished", repo_id=source.repo_id, sha256=digest)
    return FetchedArtifact(target, digest, source.repo_id, source.revision)


def fetch_dataset_file(source: HubDatasetSource, cache_root: Path) -> FetchedArtifact:
    """Download one pinned JSONL file from a dataset repo and hash it."""
    target = cache_root / f"{source.repo_id.replace('/', '__')}@{source.revision}"
    _log.info("dataset_fetch_started", repo_id=source.repo_id, revision=source.revision)
    path = Path(
        str(
            hf_hub_download(
                repo_id=source.repo_id,
                filename=source.filename,
                repo_type="dataset",
                revision=source.revision,
                local_dir=target,
            )
        )
    )
    digest = sha256_file(path)
    _log.info("dataset_fetch_finished", repo_id=source.repo_id, sha256=digest)
    return FetchedArtifact(path, digest, source.repo_id, source.revision)


def assert_safe_model_dir(model_dir: Path) -> None:
    """Refuse model directories that hold pickle weights or no safetensors.

    Raises:
        UnsafeModelError: see above.
    """
    files = [p for p in model_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
    unsafe = sorted(
        str(p.relative_to(model_dir)) for p in files if p.suffix in UNSAFE_WEIGHT_SUFFIXES
    )
    if unsafe:
        raise UnsafeModelError(f"pickle-based weight files are not allowed: {unsafe}")
    if not any(p.suffix == ".safetensors" for p in files):
        raise UnsafeModelError(f"no .safetensors weights found in {model_dir}")
