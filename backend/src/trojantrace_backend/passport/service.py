"""Passport operations: register versions, record events, verify, compare.

All state lives in the event log; versions and passports are views computed
from it, so everything the API shows is covered by the hash chain.

Registration takes a digest manifest computed elsewhere (by a worker or the
CLI with :func:`trojantrace_common.hashing.hash_directory`). The control
plane never opens model files.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from trojantrace_backend.passport.chain import (
    ChainReport,
    Checkpoint,
    EventRecord,
    build_record,
    canonical_json,
    check_against_checkpoint,
    issue_checkpoint,
    verify_chain,
)
from trojantrace_backend.passport.store import EventStore
from trojantrace_common.hashing import FileEntry, digest_from_entries, verify_digest
from trojantrace_common.signing import SigningKey, VerifyKey

NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
REGISTERED: Final[str] = "model_version_registered"
APPENDABLE_EVENTS: Final[frozenset[str]] = frozenset({"assessment_attached", "note"})
MAX_PAYLOAD_BYTES: Final[int] = 64 * 1024
MAX_MANIFEST_FILES: Final[int] = 10_000


class PassportError(ValueError):
    """A request is invalid; the message is safe to show to the caller."""


class NotFoundError(PassportError):
    """The named model or version is not registered."""


class ConflictError(PassportError):
    """The model version is already registered."""


@dataclass(frozen=True, slots=True)
class VersionSummary:
    """A registered model version as shown in listings."""

    name: str
    version: str
    digest: str
    total_size: int
    file_count: int
    registered_seq: int
    registered_at: str


@dataclass(frozen=True, slots=True)
class ModelSummary:
    """A registered model name and its most recent version."""

    name: str
    version_count: int
    latest_version: str
    latest_registered_at: str


@dataclass(frozen=True, slots=True)
class Comparison:
    """File level difference between two versions' manifests."""

    same_digest: bool
    added: list[str]
    removed: list[str]
    changed: list[str]
    unchanged: int


def subject_of(name: str, version: str) -> str:
    """Event subject for a model version, ``name@version``."""
    return f"{name}@{version}"


class PassportService:
    """Business rules on top of the append-only event store."""

    def __init__(
        self,
        store: EventStore,
        signer: SigningKey,
        trusted_keys: Mapping[str, VerifyKey] | None = None,
    ) -> None:
        self._store = store
        self._signer = signer
        own = signer.verify_key
        self._keys: dict[str, VerifyKey] = {own.key_id: own, **(trusted_keys or {})}

    @property
    def key_id(self) -> str:
        """ID of the key this service signs with."""
        return self._signer.verify_key.key_id

    def register_version(
        self,
        name: str,
        version: str,
        *,
        digest: str,
        files: Sequence[FileEntry],
        source: str,
    ) -> VersionSummary:
        """Record a new model version from its digest manifest.

        Raises:
            PassportError: invalid name, version, source or manifest, or the
                claimed digest does not match the file list.
            ConflictError: this name and version are already registered.
        """
        _check_name_version(name, version)
        if not source or len(source) > 500:
            raise PassportError("source must be 1 to 500 characters")
        if not files or len(files) > MAX_MANIFEST_FILES:
            raise PassportError(f"manifest must list 1 to {MAX_MANIFEST_FILES} files")
        try:
            rebuilt = digest_from_entries(files)
            matches = verify_digest(rebuilt.sha256, digest)
        except ValueError as exc:
            raise PassportError(f"invalid manifest: {exc}") from exc
        if not matches:
            raise PassportError("digest does not match the manifest's file list")
        if self._registration(name, version) is not None:
            raise ConflictError(f"{subject_of(name, version)} is already registered")
        payload = {
            "name": name,
            "version": version,
            "digest": rebuilt.sha256,
            "total_size": rebuilt.total_size,
            "source": source,
            "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in rebuilt.files],
        }
        record = self._append(REGISTERED, subject_of(name, version), payload)
        return summary_of(record)

    def record_event(
        self, name: str, version: str, event_type: str, payload: Mapping[str, Any]
    ) -> EventRecord:
        """Append an event about a registered version.

        Raises:
            PassportError: the event type is not allowed or the payload is too large.
            NotFoundError: the version is not registered.
        """
        if event_type not in APPENDABLE_EVENTS:
            allowed = ", ".join(sorted(APPENDABLE_EVENTS))
            raise PassportError(f"event_type must be one of: {allowed}")
        self._require(name, version)
        return self._append(event_type, subject_of(name, version), dict(payload))

    def versions(self, name: str) -> list[VersionSummary]:
        """Registered versions of ``name`` in registration order.

        Raises:
            NotFoundError: no version of ``name`` is registered.
        """
        found = [
            summary_of(r)
            for r in self._store.records()
            if r.event_type == REGISTERED and r.payload["name"] == name
        ]
        if not found:
            raise NotFoundError(f"model {name!r} is not registered")
        return found

    def models(self) -> list[ModelSummary]:
        """Every registered model name, sorted, with its latest version."""
        latest: dict[str, EventRecord] = {}
        counts: dict[str, int] = {}
        for record in self._store.records():
            if record.event_type == REGISTERED:
                name = record.payload["name"]
                latest[name] = record
                counts[name] = counts.get(name, 0) + 1
        return [
            ModelSummary(
                name=name,
                version_count=counts[name],
                latest_version=latest[name].payload["version"],
                latest_registered_at=latest[name].recorded_at,
            )
            for name in sorted(latest)
        ]

    def passport(self, name: str, version: str) -> tuple[EventRecord, list[EventRecord]]:
        """The registration record and every event about this version.

        Raises:
            NotFoundError: the version is not registered.
        """
        registration = self._require(name, version)
        return registration, self._store.records_for(subject_of(name, version))

    def verify(self) -> ChainReport:
        """Verify the whole event log."""
        return verify_chain(self._store.records(), self._keys)

    def checkpoint(self) -> Checkpoint:
        """Sign the log's current length and head hash."""
        return issue_checkpoint(self._store.records(), self._signer)

    def check_checkpoint(self, checkpoint: Checkpoint) -> str | None:
        """Why the log contradicts ``checkpoint``, or ``None`` if it is consistent."""
        return check_against_checkpoint(self._store.records(), checkpoint, self._keys)

    def compare(self, name: str, version_a: str, version_b: str) -> Comparison:
        """Which files were added, removed or changed from version a to b.

        Raises:
            NotFoundError: either version is not registered.
        """
        a = self._require(name, version_a).payload
        b = self._require(name, version_b).payload
        files_a = {f["path"]: f["sha256"] for f in a["files"]}
        files_b = {f["path"]: f["sha256"] for f in b["files"]}
        common = files_a.keys() & files_b.keys()
        changed = sorted(p for p in common if files_a[p] != files_b[p])
        return Comparison(
            same_digest=a["digest"] == b["digest"],
            added=sorted(files_b.keys() - files_a.keys()),
            removed=sorted(files_a.keys() - files_b.keys()),
            changed=changed,
            unchanged=len(common) - len(changed),
        )

    def _append(self, event_type: str, subject: str, payload: dict[str, Any]) -> EventRecord:
        size = len(canonical_json(payload).encode("ascii"))
        if size > MAX_PAYLOAD_BYTES and event_type != REGISTERED:
            raise PassportError(f"payload is {size} bytes; the limit is {MAX_PAYLOAD_BYTES}")
        return self._store.append(
            lambda previous: build_record(
                previous,
                event_type=event_type,
                subject=subject,
                payload=payload,
                signer=self._signer,
            )
        )

    def _registration(self, name: str, version: str) -> EventRecord | None:
        for record in self._store.records_for(subject_of(name, version)):
            if record.event_type == REGISTERED:
                return record
        return None

    def _require(self, name: str, version: str) -> EventRecord:
        _check_name_version(name, version)
        record = self._registration(name, version)
        if record is None:
            raise NotFoundError(f"{subject_of(name, version)} is not registered")
        return record


def _check_name_version(name: str, version: str) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise PassportError("name must be lowercase letters, digits, '.', '_' or '-' (max 100)")
    if not VERSION_PATTERN.fullmatch(version):
        raise PassportError("version must be letters, digits, '.', '_', '+' or '-' (max 64)")


def summary_of(record: EventRecord) -> VersionSummary:
    """The listing view of a registration record."""
    payload = record.payload
    return VersionSummary(
        name=payload["name"],
        version=payload["version"],
        digest=payload["digest"],
        total_size=payload["total_size"],
        file_count=len(payload["files"]),
        registered_seq=record.seq,
        registered_at=record.recorded_at,
    )
