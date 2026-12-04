"""HTTP API for the Model Health Passport.

There is no authentication until M5, so the CLI refuses to bind to anything
but a loopback address. Error responses carry only messages written for the
caller, never stack traces.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from trojantrace_backend.passport.chain import Checkpoint, EventRecord
from trojantrace_backend.passport.service import (
    MAX_MANIFEST_FILES,
    ConflictError,
    NotFoundError,
    PassportError,
    PassportService,
    VersionSummary,
    summary_of,
)
from trojantrace_common.hashing import FileEntry

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FileEntryModel(_Strict):
    """One file of a digest manifest."""

    path: Annotated[str, Field(min_length=1, max_length=1024)]
    sha256: Sha256
    size: Annotated[int, Field(ge=0)]


class RegisterRequest(_Strict):
    """A model version and its digest manifest, computed outside the control plane."""

    name: str
    version: str
    digest: Sha256
    files: Annotated[list[FileEntryModel], Field(min_length=1, max_length=MAX_MANIFEST_FILES)]
    source: str


class VersionModel(_Strict):
    """A registered version."""

    name: str
    version: str
    digest: str
    total_size: int
    file_count: int
    registered_seq: int
    registered_at: str


class EventRequest(_Strict):
    """An event to append to a version's passport."""

    event_type: str
    payload: dict[str, Any]


class EventModel(_Strict):
    """A stored event, exactly as hashed and signed."""

    seq: int
    event_type: str
    subject: str
    payload: Any
    recorded_at: str
    prev_hash: str
    key_id: str
    record_hash: str
    signature: str


class PassportModel(_Strict):
    """A version's registration and its full event history."""

    version: VersionModel
    events: list[EventModel]


class VerifyModel(_Strict):
    """Result of verifying the whole log."""

    valid: bool
    length: int
    head_hash: str
    first_bad_seq: int | None
    reason: str | None


class CheckpointModel(_Strict):
    """A signed statement of the log's length and head hash."""

    length: Annotated[int, Field(ge=0)]
    head_hash: Sha256
    issued_at: str
    key_id: str
    signature: str


class CheckpointCheckModel(_Strict):
    """Whether the log is consistent with a checkpoint."""

    consistent: bool
    reason: str | None


class CompareModel(_Strict):
    """File level difference between two versions."""

    same_digest: bool
    added: list[str]
    removed: list[str]
    changed: list[str]
    unchanged: int


def _version(summary: VersionSummary) -> VersionModel:
    return VersionModel(
        name=summary.name,
        version=summary.version,
        digest=summary.digest,
        total_size=summary.total_size,
        file_count=summary.file_count,
        registered_seq=summary.registered_seq,
        registered_at=summary.registered_at,
    )


def _event(record: EventRecord) -> EventModel:
    return EventModel(
        seq=record.seq,
        event_type=record.event_type,
        subject=record.subject,
        payload=record.payload,
        recorded_at=record.recorded_at,
        prev_hash=record.prev_hash,
        key_id=record.key_id,
        record_hash=record.record_hash,
        signature=record.signature,
    )


def _checkpoint_model(checkpoint: Checkpoint) -> CheckpointModel:
    return CheckpointModel(
        length=checkpoint.length,
        head_hash=checkpoint.head_hash,
        issued_at=checkpoint.issued_at,
        key_id=checkpoint.key_id,
        signature=checkpoint.signature,
    )


def create_app(service: PassportService) -> FastAPI:
    """Build the API around an already configured service."""
    app = FastAPI(
        title="TrojanTrace X Model Health Passport",
        version="0.1.0",
        description=(
            "Tamper-evident history of model versions. Integrity only: a valid "
            "passport is not evidence that a model is free of backdoors. "
            "No authentication yet; local development only."
        ),
    )

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(PassportError)
    async def _invalid(_: Request, exc: PassportError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.post("/models", status_code=201)
    def register(request: RegisterRequest) -> VersionModel:
        files = [FileEntry(path=f.path, sha256=f.sha256, size=f.size) for f in request.files]
        summary = service.register_version(
            request.name,
            request.version,
            digest=request.digest,
            files=files,
            source=request.source,
        )
        return _version(summary)

    @app.get("/models/{name}/versions")
    def versions(name: str) -> list[VersionModel]:
        return [_version(v) for v in service.versions(name)]

    @app.get("/passport/{name}/{version}")
    def passport(name: str, version: str) -> PassportModel:
        registration, events = service.passport(name, version)
        return PassportModel(
            version=_version(summary_of(registration)), events=[_event(e) for e in events]
        )

    @app.post("/passport/{name}/{version}/events", status_code=201)
    def add_event(name: str, version: str, request: EventRequest) -> EventModel:
        return _event(service.record_event(name, version, request.event_type, request.payload))

    @app.get("/verify")
    def verify() -> VerifyModel:
        report = service.verify()
        return VerifyModel(
            valid=report.valid,
            length=report.length,
            head_hash=report.head_hash,
            first_bad_seq=report.first_bad_seq,
            reason=report.reason,
        )

    @app.post("/checkpoints", status_code=201)
    def checkpoint() -> CheckpointModel:
        return _checkpoint_model(service.checkpoint())

    @app.post("/checkpoints/verify")
    def check_checkpoint(request: CheckpointModel) -> CheckpointCheckModel:
        reason = service.check_checkpoint(
            Checkpoint(
                length=request.length,
                head_hash=request.head_hash,
                issued_at=request.issued_at,
                key_id=request.key_id,
                signature=request.signature,
            )
        )
        return CheckpointCheckModel(consistent=reason is None, reason=reason)

    @app.get("/compare/{name}/{version_a}/{version_b}")
    def compare(name: str, version_a: str, version_b: str) -> CompareModel:
        diff = service.compare(name, version_a, version_b)
        return CompareModel(
            same_digest=diff.same_digest,
            added=diff.added,
            removed=diff.removed,
            changed=diff.changed,
            unchanged=diff.unchanged,
        )

    return app
