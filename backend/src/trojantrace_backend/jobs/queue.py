"""A job queue stored in the control plane database.

A worker claims the oldest runnable job and gets a lease. While the lease is
valid only that worker may renew it, complete the job or fail it. If the
lease runs out (the worker crashed or hung), the job becomes claimable
again, until it has been attempted ``max_attempts`` times; then it fails.

Claims are compare-and-set updates, so two workers never hold the same job,
on SQLite or PostgreSQL, without row locks or a separate broker.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from sqlalchemy import (
    Column,
    Engine,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.engine import RowMapping

from trojantrace_backend.passport.chain import canonical_json, utc_timestamp

JOB_KINDS: Final[frozenset[str]] = frozenset({"inspect_safetensors"})
SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
WORKER_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_.-]{2,63}")
MAX_PARAMS_BYTES: Final[int] = 16 * 1024
MAX_RESULT_BYTES: Final[int] = 1024 * 1024
MAX_ERROR_CHARS: Final[int] = 2000

QUEUED: Final[str] = "queued"
RUNNING: Final[str] = "running"
SUCCEEDED: Final[str] = "succeeded"
FAILED: Final[str] = "failed"

metadata = MetaData()

jobs_table = Table(
    "jobs",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("kind", String(64), nullable=False),
    Column("input_sha256", String(64), nullable=False),
    Column("params_json", Text, nullable=False),
    Column("submitted_by", String(64), nullable=False),
    Column("status", String(16), nullable=False, index=True),
    Column("attempts", Integer, nullable=False),
    Column("max_attempts", Integer, nullable=False),
    Column("created_at", String(32), nullable=False, index=True),
    Column("worker", String(64), nullable=True),
    Column("lease_expires_at", String(32), nullable=True),
    Column("finished_at", String(32), nullable=True),
    Column("result_json", Text, nullable=True),
    Column("error", Text, nullable=True),
)


class JobError(ValueError):
    """A job request is invalid; the message is safe to show to the caller."""


class JobNotFoundError(JobError):
    """No job has this ID."""


class LeaseError(JobError):
    """The caller does not hold a valid lease on the job."""


@dataclass(frozen=True, slots=True)
class Job:
    """A job as stored."""

    id: str
    kind: str
    input_sha256: str
    params: dict[str, Any]
    submitted_by: str
    status: str
    attempts: int
    max_attempts: int
    created_at: str
    worker: str | None
    lease_expires_at: str | None
    finished_at: str | None
    result: dict[str, Any] | None
    error: str | None


def _job(row: RowMapping) -> Job:
    return Job(
        id=row["id"],
        kind=row["kind"],
        input_sha256=row["input_sha256"],
        params=json.loads(row["params_json"]),
        submitted_by=row["submitted_by"],
        status=row["status"],
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        created_at=row["created_at"],
        worker=row["worker"],
        lease_expires_at=row["lease_expires_at"],
        finished_at=row["finished_at"],
        result=None if row["result_json"] is None else json.loads(row["result_json"]),
        error=row["error"],
    )


def _json_object(value: Mapping[str, Any], limit: int, what: str) -> str:
    try:
        text = canonical_json(dict(value))
    except ValueError as exc:
        raise JobError(f"{what} must be JSON: {exc}") from exc
    if len(text) > limit:
        raise JobError(f"{what} is {len(text)} bytes; the limit is {limit}")
    return text


def _check_worker(worker: str) -> None:
    if not WORKER_PATTERN.fullmatch(worker):
        raise JobError("worker name must be 3 to 64 of a-z, 0-9, '_', '.', '-'")


class JobQueue:
    """Submit, claim, renew, complete and fail jobs."""

    def __init__(
        self,
        engine: Engine,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_attempts: int = 3,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._engine = engine
        self._clock = clock
        self._max_attempts = max_attempts

    def create_schema(self) -> None:
        """Create the jobs table if missing."""
        metadata.create_all(self._engine)

    def _now(self) -> str:
        return utc_timestamp(self._clock())

    def _later(self, seconds: float) -> str:
        return utc_timestamp(self._clock() + timedelta(seconds=seconds))

    def submit(
        self, kind: str, input_sha256: str, params: Mapping[str, Any], submitted_by: str
    ) -> Job:
        """Queue a job on a file already in quarantine.

        Raises:
            JobError: unknown kind, malformed digest, or oversized params.
        """
        if kind not in JOB_KINDS:
            raise JobError(f"kind must be one of: {', '.join(sorted(JOB_KINDS))}")
        if not SHA256_PATTERN.fullmatch(input_sha256):
            raise JobError("input_sha256 must be 64 lowercase hex characters")
        params_json = _json_object(params, MAX_PARAMS_BYTES, "params")
        job_id = secrets.token_hex(16)
        with self._engine.begin() as connection:
            connection.execute(
                insert(jobs_table).values(
                    id=job_id,
                    kind=kind,
                    input_sha256=input_sha256,
                    params_json=params_json,
                    submitted_by=submitted_by,
                    status=QUEUED,
                    attempts=0,
                    max_attempts=self._max_attempts,
                    created_at=self._now(),
                )
            )
        return self.get(job_id)

    def get(self, job_id: str) -> Job:
        """The job with this ID.

        Raises:
            JobNotFoundError: no such job.
        """
        with self._engine.connect() as connection:
            row = (
                connection.execute(select(jobs_table).where(jobs_table.c.id == job_id))
                .mappings()
                .first()
            )
        if row is None:
            raise JobNotFoundError(f"job {job_id!r} not found")
        return _job(row)

    def claim(self, worker: str, lease_seconds: float) -> Job | None:
        """Lease the oldest runnable job to ``worker``, or return None.

        Runnable means queued, or running with an expired lease. Jobs whose
        lease expired on their last allowed attempt are failed instead.

        Raises:
            JobError: invalid worker name or lease length.
        """
        _check_worker(worker)
        if not 0 < lease_seconds <= 3600:
            raise JobError("lease_seconds must be in (0, 3600]")
        self._expire_exhausted()
        # Losing the compare-and-set means another worker took that job, so
        # each retry follows real progress and the loop ends.
        while True:
            now = self._now()
            runnable = or_(
                jobs_table.c.status == QUEUED,
                and_(
                    jobs_table.c.status == RUNNING,
                    jobs_table.c.lease_expires_at < now,
                    jobs_table.c.attempts < jobs_table.c.max_attempts,
                ),
            )
            with self._engine.begin() as connection:
                row = (
                    connection.execute(
                        select(jobs_table)
                        .where(runnable)
                        .order_by(jobs_table.c.created_at, jobs_table.c.id)
                        .limit(1)
                    )
                    .mappings()
                    .first()
                )
                if row is None:
                    return None
                won = connection.execute(
                    update(jobs_table)
                    .where(jobs_table.c.id == row["id"])
                    .where(jobs_table.c.status == row["status"])
                    .where(jobs_table.c.attempts == row["attempts"])
                    .values(
                        status=RUNNING,
                        worker=worker,
                        attempts=row["attempts"] + 1,
                        lease_expires_at=self._later(lease_seconds),
                    )
                ).rowcount
            if won == 1:
                return self.get(row["id"])

    def renew(self, job_id: str, worker: str, lease_seconds: float) -> Job:
        """Extend a lease the worker still holds.

        Raises:
            LeaseError: the worker does not hold a valid lease on the job.
        """
        if not 0 < lease_seconds <= 3600:
            raise JobError("lease_seconds must be in (0, 3600]")
        self._finish_or_renew(job_id, worker, lease_expires_at=self._later(lease_seconds))
        return self.get(job_id)

    def complete(self, job_id: str, worker: str, result: Mapping[str, Any]) -> Job:
        """Record a result for a job the worker holds.

        Raises:
            JobError: the result is too large or not JSON.
            LeaseError: the worker does not hold a valid lease on the job.
        """
        result_json = _json_object(result, MAX_RESULT_BYTES, "result")
        self._finish_or_renew(
            job_id,
            worker,
            status=SUCCEEDED,
            result_json=result_json,
            finished_at=self._now(),
            lease_expires_at=None,
        )
        return self.get(job_id)

    def fail(
        self,
        job_id: str,
        worker: str,
        error: str,
        result: Mapping[str, Any] | None = None,
    ) -> Job:
        """Mark a job the worker holds as failed, optionally keeping a report.

        Raises:
            JobError: the report is too large or not JSON.
            LeaseError: the worker does not hold a valid lease on the job.
        """
        result_json = None if result is None else _json_object(result, MAX_RESULT_BYTES, "result")
        self._finish_or_renew(
            job_id,
            worker,
            status=FAILED,
            error=error[:MAX_ERROR_CHARS],
            result_json=result_json,
            finished_at=self._now(),
            lease_expires_at=None,
        )
        return self.get(job_id)

    def _finish_or_renew(self, job_id: str, worker: str, **values: Any) -> None:  # noqa: ANN401
        with self._engine.begin() as connection:
            changed = connection.execute(
                update(jobs_table)
                .where(jobs_table.c.id == job_id)
                .where(jobs_table.c.status == RUNNING)
                .where(jobs_table.c.worker == worker)
                .where(jobs_table.c.lease_expires_at >= self._now())
                .values(**values)
            ).rowcount
        if changed != 1:
            self.get(job_id)  # raises JobNotFoundError for unknown IDs
            raise LeaseError(f"worker {worker!r} holds no valid lease on job {job_id!r}")

    def _expire_exhausted(self) -> None:
        now = self._now()
        with self._engine.begin() as connection:
            connection.execute(
                update(jobs_table)
                .where(jobs_table.c.status == RUNNING)
                .where(jobs_table.c.lease_expires_at < now)
                .where(jobs_table.c.attempts >= jobs_table.c.max_attempts)
                .values(
                    status=FAILED,
                    error="lease expired on the last allowed attempt",
                    finished_at=now,
                    lease_expires_at=None,
                )
            )
