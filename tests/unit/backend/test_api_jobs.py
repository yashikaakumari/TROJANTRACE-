"""Job submission and the worker protocol through the API."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trojantrace_backend.api import create_app
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import QuarantineStore
from trojantrace_common.bundles import build_bundle
from trojantrace_common.signing import SigningKey

KIND = "inspect_safetensors"


def safetensors_file() -> bytes:
    raw = json.dumps({"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\x01\x02\x03\x04"


class World:
    def __init__(
        self, client: TestClient, tokens: dict[str, str], keys: dict[str, SigningKey]
    ) -> None:
        self.client = client
        self.tokens = tokens
        self.keys = keys

    def call(self, who: str, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.tokens[who]}"}
        return self.client.request(method, path, headers=headers, **kwargs)

    def upload(self) -> str:
        response = self.call("analyst", "PUT", "/uploads/m.safetensors", content=safetensors_file())
        assert response.status_code == 201
        return str(response.json()["sha256"])

    def submit(self) -> dict[str, Any]:
        digest = self.upload()
        response = self.call(
            "analyst", "POST", "/jobs", json={"kind": KIND, "input_sha256": digest}
        )
        assert response.status_code == 201
        return dict(response.json())

    def claim(self, who: str = "worker-a") -> dict[str, Any]:
        response = self.call(who, "POST", "/jobs/claim", json={"lease_seconds": 60})
        assert response.status_code == 200
        return dict(response.json())

    def bundle(self, job: dict[str, Any], *, key: str = "worker-a", **overrides: Any) -> Any:
        fields: dict[str, Any] = {
            "job_id": job["id"],
            "kind": job["kind"],
            "input_sha256": job["input_sha256"],
            "worker": "worker-a",
            "status": "succeeded",
            "output": {"tensors": 1},
        }
        fields.update(overrides)
        return build_bundle(self.keys[key], **fields).to_dict()


@pytest.fixture
def world(
    service: PassportService, accounts: AccountStore, jobs: JobQueue, tmp_path: Path
) -> World:
    keys = {name: SigningKey.generate() for name in ("worker-a", "worker-b", "intruder")}
    app = create_app(
        service,
        accounts=accounts,
        quarantine=QuarantineStore(tmp_path / "q", max_bytes=4096),
        limiter=RateLimiter(capacity=1000, rate_per_second=1000.0),
        jobs=jobs,
        worker_keys={n: keys[n].verify_key for n in ("worker-a", "worker-b")},
    )
    tokens = {
        "viewer": accounts.create_user("viewer", Role.VIEWER),
        "analyst": accounts.create_user("analyst", Role.ANALYST),
        "admin": accounts.create_user("admin", Role.ADMIN),
        "worker-a": accounts.create_user("worker-a", Role.WORKER),
        "worker-b": accounts.create_user("worker-b", Role.WORKER),
        "worker-c": accounts.create_user("worker-c", Role.WORKER),
    }
    return World(TestClient(app), tokens, keys)


def test_submit_rules(world: World) -> None:
    digest = world.upload()
    body = {"kind": KIND, "input_sha256": digest}
    assert world.call("viewer", "POST", "/jobs", json=body).status_code == 403
    assert world.call("worker-a", "POST", "/jobs", json=body).status_code == 403
    missing = world.call("analyst", "POST", "/jobs", json=body | {"input_sha256": "0" * 64})
    assert missing.status_code == 404
    unknown = world.call("analyst", "POST", "/jobs", json=body | {"kind": "run_shell"})
    assert unknown.status_code == 400
    job = world.call("analyst", "POST", "/jobs", json=body).json()
    assert job["status"] == "queued"
    assert job["submitted_by"] == "analyst"
    assert world.call("viewer", "GET", f"/jobs/{job['id']}").json()["id"] == job["id"]
    assert world.call("viewer", "GET", "/jobs/nope").status_code == 404
    assert world.call("worker-a", "GET", f"/jobs/{job['id']}").status_code == 403


def test_full_worker_flow(world: World) -> None:
    submitted = world.submit()
    assert world.call("analyst", "POST", "/jobs/claim", json={}).status_code == 403
    assert world.call("admin", "POST", "/jobs/claim", json={}).status_code == 403

    job = world.claim()
    assert job["id"] == submitted["id"]
    assert job["worker"] == "worker-a"
    assert world.call("worker-b", "POST", "/jobs/claim", json={}).status_code == 204

    data = world.call("worker-a", "GET", f"/jobs/{job['id']}/input")
    assert data.status_code == 200
    assert data.content == safetensors_file()
    assert world.call("worker-b", "GET", f"/jobs/{job['id']}/input").status_code == 409

    renewed = world.call("worker-a", "POST", f"/jobs/{job['id']}/renew", json={})
    assert renewed.status_code == 200

    done = world.call("worker-a", "POST", f"/jobs/{job['id']}/result", json=world.bundle(job))
    assert done.status_code == 200
    body = done.json()
    assert body["status"] == "succeeded"
    assert body["result"]["bundle"]["output"] == {"tensors": 1}
    assert world.call("worker-a", "GET", f"/jobs/{job['id']}/input").status_code == 409


def test_failed_report(world: World) -> None:
    world.submit()
    job = world.claim()
    bundle = world.bundle(job, status="failed", output={"error": "sandbox timed out"})
    failed = world.call("worker-a", "POST", f"/jobs/{job['id']}/result", json=bundle).json()
    assert failed["status"] == "failed"
    assert failed["error"] == "sandbox timed out"
    assert failed["result"]["bundle"]["status"] == "failed"


@pytest.mark.parametrize(
    ("make", "status", "detail"),
    [
        (lambda w, j: w.bundle(j, key="intruder"), 400, "not a trusted worker key"),
        (lambda w, j: w.bundle(j, key="worker-b"), 400, "not a trusted worker key"),
        (lambda w, j: w.bundle(j, job_id="other"), 400, "job_id"),
        (lambda w, j: w.bundle(j, worker="worker-b"), 400, "worker"),
        (lambda w, j: w.bundle(j, input_sha256="1" * 64), 400, "input_sha256"),
        (lambda w, j: w.bundle(j) | {"output": {"tensors": 99}}, 400, "output_sha256"),
        (lambda w, j: {"job_id": j["id"]}, 400, "exactly the fields"),
    ],
)
def test_bad_bundles_are_rejected(
    world: World,
    make: Any,
    status: int,
    detail: str,
) -> None:
    world.submit()
    job = world.claim()
    response = world.call("worker-a", "POST", f"/jobs/{job['id']}/result", json=make(world, job))
    assert response.status_code == status
    assert detail in response.json()["detail"]
    assert world.call("viewer", "GET", f"/jobs/{job['id']}").json()["status"] == "running"


def test_worker_without_registered_key_cannot_report(world: World) -> None:
    world.submit()
    job = world.claim("worker-c")
    bundle = world.bundle(job, worker="worker-c")
    response = world.call("worker-c", "POST", f"/jobs/{job['id']}/result", json=bundle)
    assert response.status_code == 403


def test_reports_need_the_lease(world: World) -> None:
    world.submit()
    job = world.claim()
    response = world.call("worker-b", "POST", f"/jobs/{job['id']}/result", json=world.bundle(job))
    assert response.status_code == 409
    assert world.call("worker-b", "POST", f"/jobs/{job['id']}/renew", json={}).status_code == 409


def test_forged_key_id_is_rejected(world: World) -> None:
    world.submit()
    job = world.claim()
    forged = world.bundle(job, key="intruder")
    forged["key_id"] = world.keys["worker-a"].verify_key.key_id
    response = world.call("worker-a", "POST", f"/jobs/{job['id']}/result", json=forged)
    assert response.status_code == 400
    assert "signature is invalid" in response.json()["detail"]
