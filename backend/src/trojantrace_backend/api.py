"""HTTP API for the Model Health Passport and the upload quarantine.

Every route needs a bearer token. A missing or invalid token gets ``401``,
a role without the route's permission gets ``403``, and a caller over its
rate limit gets ``429`` with ``Retry-After``. Error responses carry only
messages written for the caller, never stack traces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from trojantrace_backend.evidence import EvidenceError, EvidenceNotFoundError, EvidenceStore
from trojantrace_backend.jobs.queue import (
    FAILED,
    Job,
    JobError,
    JobNotFoundError,
    JobQueue,
    LeaseError,
)
from trojantrace_backend.passport.chain import Checkpoint, EventRecord
from trojantrace_backend.passport.service import (
    MAX_MANIFEST_FILES,
    ConflictError,
    ModelSummary,
    NotFoundError,
    PassportError,
    PassportService,
    VersionSummary,
    summary_of,
)
from trojantrace_backend.security.accounts import AccountStore, Permission, Principal, hash_token
from trojantrace_backend.security.ratelimit import RateLimiter, retry_after_header
from trojantrace_backend.security.uploads import (
    QuarantineStore,
    UploadError,
    UploadTooLargeError,
)
from trojantrace_common.bundles import BundleError, bundle_from_dict, verify_bundle
from trojantrace_common.hashing import FileEntry
from trojantrace_common.signing import VerifyKey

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


class ModelModel(_Strict):
    """A registered model name and its latest version."""

    name: str
    version_count: int
    latest_version: str
    latest_registered_at: str


class MeModel(_Strict):
    """The caller, as the API sees them."""

    username: str
    role: str
    permissions: list[str]


class EvidenceEntryModel(_Strict):
    """A published result in the catalog."""

    id: str
    title: str
    area: str
    question: str
    available: bool


class EvidenceModel(_Strict):
    """A published result: the write-up, its data, and the hash of each file."""

    id: str
    title: str
    area: str
    question: str
    markdown: str
    markdown_sha256: str
    data: Any
    data_sha256: str | None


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


class UploadModel(_Strict):
    """A file accepted into quarantine."""

    sha256: str
    size: int
    filename: str
    kind: str


class JobRequest(_Strict):
    """A job to run in the sandbox on a file already in quarantine."""

    kind: str
    input_sha256: Sha256
    params: dict[str, Any] = Field(default_factory=dict)


class LeaseRequest(_Strict):
    """How long a worker wants to hold a job."""

    lease_seconds: Annotated[float, Field(gt=0, le=3600)] = 300.0


class JobModel(_Strict):
    """A job's state; ``result`` holds the signed bundle once reported."""

    id: str
    kind: str
    input_sha256: str
    params: dict[str, Any]
    submitted_by: str
    status: str
    attempts: int
    created_at: str
    worker: str | None
    lease_expires_at: str | None
    finished_at: str | None
    result: dict[str, Any] | None
    error: str | None


def _job_model(job: Job) -> JobModel:
    return JobModel(
        id=job.id,
        kind=job.kind,
        input_sha256=job.input_sha256,
        params=job.params,
        submitted_by=job.submitted_by,
        status=job.status,
        attempts=job.attempts,
        created_at=job.created_at,
        worker=job.worker,
        lease_expires_at=job.lease_expires_at,
        finished_at=job.finished_at,
        result=job.result,
        error=job.error,
    )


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


def _model(summary: ModelSummary) -> ModelModel:
    return ModelModel(
        name=summary.name,
        version_count=summary.version_count,
        latest_version=summary.latest_version,
        latest_registered_at=summary.latest_registered_at,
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


def _bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def create_app(
    service: PassportService,
    *,
    accounts: AccountStore,
    quarantine: QuarantineStore,
    limiter: RateLimiter,
    jobs: JobQueue,
    worker_keys: Mapping[str, VerifyKey],
    evidence: EvidenceStore | None = None,
) -> FastAPI:
    """Build the API around already configured services.

    ``worker_keys`` maps each worker account's username to the public key
    its supervisor signs result bundles with. Without ``evidence`` the
    catalog of published results is empty.
    """
    app = FastAPI(
        title="TrojanTrace X Model Health Passport",
        version="0.2.0",
        description=(
            "Tamper-evident history of model versions and a quarantine for "
            "uploaded files. Integrity only: a valid passport is not evidence "
            "that a model is free of backdoors. Bearer token required."
        ),
    )

    def caller(request: Request) -> Principal:
        token = _bearer_token(request)
        principal = accounts.authenticate(token) if token is not None else None
        if principal is not None and token is not None:
            key = "token:" + hash_token(token)
        else:
            key = "addr:" + (request.client.host if request.client else "unknown")
        wait = limiter.acquire(key)
        if wait > 0:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": retry_after_header(wait)},
            )
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail="missing or invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return principal

    # A default rather than Annotated: with postponed annotations FastAPI
    # resolves names in module scope, where this closure's ``caller`` is absent.
    authenticated = Depends(caller)

    def require(permission: Permission) -> Callable[[Principal], Principal]:
        def check(principal: Principal = authenticated) -> Principal:
            if not principal.can(permission):
                raise HTTPException(
                    status_code=403,
                    detail=f"role {principal.role.value} lacks permission {permission.value}",
                )
            return principal

        return check

    read = [Depends(require(Permission.PASSPORT_READ))]
    write = [Depends(require(Permission.PASSPORT_WRITE))]
    sign = [Depends(require(Permission.CHECKPOINT))]
    submitter = Depends(require(Permission.JOBS_SUBMIT))
    worker = Depends(require(Permission.JOBS_WORK))

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(JobNotFoundError)
    async def _job_not_found(_: Request, exc: JobNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(LeaseError)
    async def _lease(_: Request, exc: LeaseError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(JobError)
    async def _job_invalid(_: Request, exc: JobError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(EvidenceNotFoundError)
    async def _evidence_missing(_: Request, exc: EvidenceNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(EvidenceError)
    async def _evidence_invalid(_: Request, exc: EvidenceError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(PassportError)
    async def _invalid(_: Request, exc: PassportError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    evidence_read = [Depends(require(Permission.EVIDENCE_READ))]

    @app.get("/me")
    def me(principal: Principal = authenticated) -> MeModel:
        return MeModel(
            username=principal.username,
            role=principal.role.value,
            permissions=sorted(p.value for p in Permission if principal.can(p)),
        )

    @app.get("/models", dependencies=read)
    def models() -> list[ModelModel]:
        return [_model(m) for m in service.models()]

    @app.get("/evidence", dependencies=evidence_read)
    def evidence_index() -> list[EvidenceEntryModel]:
        if evidence is None:
            return []
        return [EvidenceEntryModel(**entry) for entry in evidence.list()]

    @app.get("/evidence/{ident}", dependencies=evidence_read)
    def evidence_item(ident: str) -> EvidenceModel:
        if evidence is None:
            raise EvidenceNotFoundError(f"no published result {ident!r}")
        return EvidenceModel(**evidence.get(ident))

    @app.post("/models", status_code=201, dependencies=write)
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

    @app.get("/models/{name}/versions", dependencies=read)
    def versions(name: str) -> list[VersionModel]:
        return [_version(v) for v in service.versions(name)]

    @app.get("/passport/{name}/{version}", dependencies=read)
    def passport(name: str, version: str) -> PassportModel:
        registration, events = service.passport(name, version)
        return PassportModel(
            version=_version(summary_of(registration)), events=[_event(e) for e in events]
        )

    @app.post("/passport/{name}/{version}/events", status_code=201, dependencies=write)
    def add_event(name: str, version: str, request: EventRequest) -> EventModel:
        return _event(service.record_event(name, version, request.event_type, request.payload))

    @app.get("/verify", dependencies=read)
    def verify() -> VerifyModel:
        report = service.verify()
        return VerifyModel(
            valid=report.valid,
            length=report.length,
            head_hash=report.head_hash,
            first_bad_seq=report.first_bad_seq,
            reason=report.reason,
        )

    @app.post("/checkpoints", status_code=201, dependencies=sign)
    def checkpoint() -> CheckpointModel:
        return _checkpoint_model(service.checkpoint())

    @app.post("/checkpoints/verify", dependencies=read)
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

    @app.get("/compare/{name}/{version_a}/{version_b}", dependencies=read)
    def compare(name: str, version_a: str, version_b: str) -> CompareModel:
        diff = service.compare(name, version_a, version_b)
        return CompareModel(
            same_digest=diff.same_digest,
            added=diff.added,
            removed=diff.removed,
            changed=diff.changed,
            unchanged=diff.unchanged,
        )

    @app.put(
        "/uploads/{filename}",
        status_code=201,
        dependencies=[Depends(require(Permission.UPLOAD))],
    )
    async def upload(filename: str, request: Request) -> UploadModel:
        declared = request.headers.get("content-length")
        try:
            length = int(declared) if declared is not None else None
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid Content-Length") from None
        try:
            stored = await quarantine.receive(filename, request.stream(), length)
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from None
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return UploadModel(
            sha256=stored.sha256, size=stored.size, filename=stored.filename, kind=stored.kind
        )

    @app.post("/jobs", status_code=201)
    def submit_job(request: JobRequest, principal: Principal = submitter) -> JobModel:
        if not quarantine.path_of(request.input_sha256).is_file():
            raise HTTPException(status_code=404, detail="input is not in quarantine")
        job = jobs.submit(request.kind, request.input_sha256, request.params, principal.username)
        return _job_model(job)

    @app.get("/jobs/{job_id}", dependencies=read)
    def get_job(job_id: str) -> JobModel:
        return _job_model(jobs.get(job_id))

    @app.post("/jobs/claim", response_model=None)
    def claim_job(request: LeaseRequest, principal: Principal = worker) -> JobModel | Response:
        job = jobs.claim(principal.username, request.lease_seconds)
        return Response(status_code=204) if job is None else _job_model(job)

    @app.post("/jobs/{job_id}/renew")
    def renew_job(job_id: str, request: LeaseRequest, principal: Principal = worker) -> JobModel:
        return _job_model(jobs.renew(job_id, principal.username, request.lease_seconds))

    def _leased(job_id: str, principal: Principal) -> Job:
        job = jobs.get(job_id)
        if job.status != "running" or job.worker != principal.username:
            raise LeaseError(f"worker {principal.username!r} holds no lease on job {job_id!r}")
        return job

    @app.get("/jobs/{job_id}/input")
    def job_input(job_id: str, principal: Principal = worker) -> FileResponse:
        job = _leased(job_id, principal)
        return FileResponse(
            quarantine.path_of(job.input_sha256), media_type="application/octet-stream"
        )

    @app.post("/jobs/{job_id}/result")
    def report_job(
        job_id: str, bundle_json: dict[str, Any], principal: Principal = worker
    ) -> JobModel:
        job = _leased(job_id, principal)
        try:
            bundle = bundle_from_dict(bundle_json)
        except BundleError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        key = worker_keys.get(principal.username)
        if key is None:
            raise HTTPException(status_code=403, detail="no signing key registered for worker")
        mismatch = [
            name
            for name, expected in (
                ("job_id", job.id),
                ("kind", job.kind),
                ("input_sha256", job.input_sha256),
                ("worker", principal.username),
            )
            if getattr(bundle, name) != expected
        ]
        if mismatch:
            raise HTTPException(
                status_code=400, detail=f"bundle does not match the job: {', '.join(mismatch)}"
            )
        reason = verify_bundle(bundle, {key.key_id: key})
        if reason is not None:
            raise HTTPException(status_code=400, detail=f"bundle rejected: {reason}")
        report = {"bundle": bundle.to_dict()}
        if bundle.status == FAILED:
            error = str(bundle.output.get("error", "worker reported failure"))
            return _job_model(jobs.fail(job.id, principal.username, error, report))
        return _job_model(jobs.complete(job.id, principal.username, report))

    return app
