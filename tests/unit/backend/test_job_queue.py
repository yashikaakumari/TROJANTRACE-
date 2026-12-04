"""Tests for the database job queue."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine

from trojantrace_backend.jobs.queue import (
    FAILED,
    QUEUED,
    RUNNING,
    SUCCEEDED,
    JobError,
    JobNotFoundError,
    JobQueue,
    LeaseError,
)

DIGEST = "ab" * 32


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def queue(engine: Engine, clock: Clock) -> JobQueue:
    q = JobQueue(engine, clock=clock, max_attempts=2)
    q.create_schema()
    return q


def test_submit_and_get(queue: JobQueue) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {"top_k": 3}, "alice")
    assert job.status == QUEUED
    assert job.attempts == 0
    assert job.params == {"top_k": 3}
    assert queue.get(job.id) == job
    with pytest.raises(JobNotFoundError):
        queue.get("missing")


@pytest.mark.parametrize(
    ("kind", "digest", "params", "message"),
    [
        ("run_shell", DIGEST, {}, "kind"),
        ("inspect_safetensors", "AB" * 32, {}, "input_sha256"),
        ("inspect_safetensors", "ab", {}, "input_sha256"),
        ("inspect_safetensors", DIGEST, {"x": "y" * 20_000}, "limit"),
        ("inspect_safetensors", DIGEST, {"x": float("nan")}, "JSON"),
    ],
)
def test_submit_validation(
    queue: JobQueue, kind: str, digest: str, params: dict[str, object], message: str
) -> None:
    with pytest.raises(JobError, match=message):
        queue.submit(kind, digest, params, "alice")


def test_claim_complete_flow(queue: JobQueue, clock: Clock) -> None:
    first = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    clock.advance(1)
    second = queue.submit("inspect_safetensors", DIGEST, {}, "alice")

    claimed = queue.claim("worker-1", lease_seconds=60)
    assert claimed is not None
    assert claimed.id == first.id
    assert claimed.status == RUNNING
    assert claimed.worker == "worker-1"
    assert claimed.attempts == 1

    other = queue.claim("worker-2", lease_seconds=60)
    assert other is not None
    assert other.id == second.id
    assert queue.claim("worker-3", lease_seconds=60) is None

    done = queue.complete(first.id, "worker-1", {"tensors": 2})
    assert done.status == SUCCEEDED
    assert done.result == {"tensors": 2}
    assert done.finished_at is not None
    assert done.lease_expires_at is None


def test_only_the_lease_holder_can_finish(queue: JobQueue) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=60)
    with pytest.raises(LeaseError):
        queue.complete(job.id, "worker-2", {})
    with pytest.raises(LeaseError):
        queue.fail(job.id, "worker-2", "nope")
    with pytest.raises(JobNotFoundError):
        queue.complete("missing", "worker-1", {})
    queue.complete(job.id, "worker-1", {})
    with pytest.raises(LeaseError):
        queue.complete(job.id, "worker-1", {})


def test_expired_lease_is_reclaimed_then_fails(queue: JobQueue, clock: Clock) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=10)
    clock.advance(11)
    with pytest.raises(LeaseError):
        queue.complete(job.id, "worker-1", {})

    again = queue.claim("worker-2", lease_seconds=10)
    assert again is not None
    assert again.id == job.id
    assert again.attempts == 2
    assert again.worker == "worker-2"

    clock.advance(11)
    assert queue.claim("worker-3", lease_seconds=10) is None
    failed = queue.get(job.id)
    assert failed.status == FAILED
    assert failed.error is not None
    assert "lease expired" in failed.error


def test_renew_keeps_the_lease(queue: JobQueue, clock: Clock) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=10)
    clock.advance(8)
    queue.renew(job.id, "worker-1", lease_seconds=10)
    clock.advance(8)
    assert queue.claim("worker-2", lease_seconds=10) is None
    assert queue.complete(job.id, "worker-1", {}).status == SUCCEEDED
    with pytest.raises(JobError, match="lease_seconds"):
        queue.renew(job.id, "worker-1", lease_seconds=0)


def test_fail_truncates_error(queue: JobQueue) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=60)
    failed = queue.fail(job.id, "worker-1", "x" * 5000)
    assert failed.status == FAILED
    assert failed.error is not None
    assert len(failed.error) == 2000


def test_result_must_be_small_json(queue: JobQueue) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=60)
    with pytest.raises(JobError, match="limit"):
        queue.complete(job.id, "worker-1", {"x": "y" * 1_100_000})


@pytest.mark.parametrize(("worker", "lease"), [("W", 10.0), ("ok-worker", 0.0), ("ok", 10.0)])
def test_claim_validation(queue: JobQueue, worker: str, lease: float) -> None:
    with pytest.raises(JobError):
        queue.claim(worker, lease_seconds=lease)


def test_max_attempts_must_be_positive(engine: Engine) -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        JobQueue(engine, max_attempts=0)


def test_concurrent_claims_never_share_a_job(engine: Engine) -> None:
    queue = JobQueue(engine)
    queue.create_schema()
    submitted = {queue.submit("inspect_safetensors", DIGEST, {}, "alice").id for _ in range(20)}
    claimed: list[str] = []
    lock = threading.Lock()

    def work(name: str) -> None:
        while (job := queue.claim(name, lease_seconds=60)) is not None:
            with lock:
                claimed.append(job.id)

    threads = [threading.Thread(target=work, args=(f"worker-{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == sorted(submitted)


def test_fail_can_keep_a_report(queue: JobQueue) -> None:
    job = queue.submit("inspect_safetensors", DIGEST, {}, "alice")
    queue.claim("worker-1", lease_seconds=60)
    failed = queue.fail(job.id, "worker-1", "sandbox exited 137", {"exit_code": 137})
    assert failed.result == {"exit_code": 137}
