"""The worker supervisor: claim a job, sandbox it, sign the outcome, report.

The supervisor holds the worker's API token and signing key, so it never
opens the untrusted input: it checks the bytes against the job's digest,
hands them to the sandbox, and treats whatever comes back as data.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess  # nosec B404  (only passed through to the sandbox runner)
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx

from trojantrace_common.bundles import BundleError, build_bundle
from trojantrace_common.signing import SigningKey
from trojantrace_common.structured_logging import get_logger
from trojantrace_worker.sandbox import (
    Runner,
    SandboxConfig,
    SandboxResult,
    inspector_command,
    prepare_job_dir,
    run_sandbox,
)

SUPPORTED_KINDS: Final[frozenset[str]] = frozenset({"inspect_safetensors"})
_log = get_logger("worker.supervisor")


class ApiError(RuntimeError):
    """The control plane refused a request or answered unexpectedly."""


class ApiClient:
    """The worker's side of the job protocol."""

    def __init__(self, http: httpx.Client, token: str) -> None:
        self._http = http
        self._headers = {"Authorization": f"Bearer {token}"}

    def _check(self, response: httpx.Response, *expected: int) -> httpx.Response:
        if response.status_code not in expected:
            detail = response.text[:300]
            raise ApiError(f"{response.request.method} {response.request.url.path}: "
                           f"{response.status_code} {detail}")  # fmt: skip
        return response

    def claim(self, lease_seconds: float) -> dict[str, Any] | None:
        """Lease the next job, or None if the queue is empty."""
        response = self._check(
            self._http.post(
                "/jobs/claim", json={"lease_seconds": lease_seconds}, headers=self._headers
            ),
            200,
            204,
        )
        return None if response.status_code == 204 else dict(response.json())

    def download_input(self, job_id: str, max_bytes: int) -> bytes:
        """The job's input, refusing anything larger than ``max_bytes``."""
        chunks: list[bytes] = []
        size = 0
        with self._http.stream("GET", f"/jobs/{job_id}/input", headers=self._headers) as response:
            if response.status_code != 200:
                response.read()
                self._check(response, 200)
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise ApiError(f"input for job {job_id} exceeds {max_bytes} bytes")
                chunks.append(chunk)
        return b"".join(chunks)

    def report(self, job_id: str, bundle: dict[str, Any]) -> dict[str, Any]:
        """Post a signed result bundle; returns the job's new state."""
        response = self._http.post(f"/jobs/{job_id}/result", json=bundle, headers=self._headers)
        return dict(self._check(response, 200).json())


def _outcome(result: SandboxResult) -> tuple[str, dict[str, Any]]:
    base: dict[str, Any] = {
        "exit_code": result.exit_code,
        "unexpected_outputs": result.unexpected_outputs,
    }
    if result.problem is not None:
        return "failed", base | {"error": result.problem}
    if result.unexpected_outputs:
        return "failed", base | {"error": "sandbox left unexpected files"}
    report = result.report or {}
    if report.get("ok") is not True or result.exit_code != 0:
        error = report.get("error")
        message = error if isinstance(error, str) else "sandbox reported failure"
        return "failed", base | {"error": message[:2000]}
    return "succeeded", base | {"report": report.get("report")}


@dataclass
class Supervisor:
    """Processes jobs one at a time."""

    api: ApiClient
    signer: SigningKey
    worker: str
    sandbox: SandboxConfig
    work_root: Path
    max_input_bytes: int = 2 * 1024 * 1024 * 1024
    runner: Runner = field(default=subprocess.run)

    @property
    def lease_seconds(self) -> float:
        """Long enough to cover the sandbox timeout plus transfers."""
        return min(3600.0, self.sandbox.timeout_seconds + 120.0)

    def process_one(self) -> dict[str, Any] | None:
        """Handle one job; returns its final state, or None if none was waiting."""
        job = self.api.claim(self.lease_seconds)
        if job is None:
            return None
        _log.info("job_claimed", job_id=job["id"], kind=job["kind"])
        status, output = self._execute(job)
        try:
            bundle = self._sign(job, status, output)
        except BundleError as exc:
            bundle = self._sign(job, "failed", {"error": f"report is not canonical JSON: {exc}"})
        state = self.api.report(job["id"], bundle)
        _log.info("job_reported", job_id=job["id"], status=state["status"])
        return state

    def _sign(self, job: dict[str, Any], status: str, output: dict[str, Any]) -> dict[str, Any]:
        return build_bundle(
            self.signer,
            job_id=job["id"],
            kind=job["kind"],
            input_sha256=job["input_sha256"],
            worker=self.worker,
            status=status,
            output=output,
        ).to_dict()

    def _execute(self, job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if job["kind"] not in SUPPORTED_KINDS:
            return "failed", {"error": f"worker does not support kind {job['kind']!r}"}
        data = self.api.download_input(job["id"], self.max_input_bytes)
        if hashlib.sha256(data).hexdigest() != job["input_sha256"]:
            return "failed", {"error": "downloaded input does not match its digest"}
        input_file, output_dir = prepare_job_dir(self.work_root, data, "input.bin")
        try:
            result = run_sandbox(
                self.sandbox,
                input_file,
                output_dir,
                inspector_command(job["kind"], input_file.name),
                runner=self.runner,
            )
        finally:
            shutil.rmtree(input_file.parent, ignore_errors=True)
        return _outcome(result)

    def run(self, stop: threading.Event, poll_seconds: float = 5.0) -> None:
        """Process jobs until ``stop`` is set, waiting when the queue is empty."""
        while not stop.is_set():
            try:
                handled = self.process_one()
            except (ApiError, httpx.HTTPError) as exc:
                _log.error("job_loop_error", error=str(exc))
                handled = None
            if handled is None:
                stop.wait(poll_seconds)
