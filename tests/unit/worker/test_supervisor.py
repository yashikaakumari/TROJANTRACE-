"""The worker supervisor against the real control plane API (in process).

Docker is replaced by a stand-in that maps the container's mounts to host
paths and runs the same in-sandbox inspector, so everything except the
container boundary itself is exercised. The container boundary is tested
in CI with real Docker.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from trojantrace_backend.api import create_app
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import QuarantineStore
from trojantrace_common.bundles import bundle_from_dict, verify_bundle
from trojantrace_common.signing import SigningKey
from trojantrace_worker import sandbox_main
from trojantrace_worker.sandbox import SandboxConfig
from trojantrace_worker.supervisor import ApiClient, ApiError, Supervisor


def safetensors_file() -> bytes:
    raw = json.dumps({"w": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}}).encode()
    return struct.pack("<Q", len(raw)) + raw + b"abc"


class StandInDocker:
    """Runs the inspector on the host paths a real container would see."""

    def __init__(self, behaviour: str = "inspect") -> None:
        self.behaviour = behaviour

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if argv[1] == "rm":
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if self.behaviour == "hang":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        mounts: dict[str, Path] = {}
        for flag, value in itertools.pairwise(argv):
            if flag == "--mount":
                parts = dict(p.split("=", 1) for p in value.split(",") if "=" in p)
                mounts[parts["target"]] = Path(parts["source"])
        output = mounts["/output"]
        if self.behaviour == "nan":
            (output / "result.json").write_text('{"ok": true, "report": {"x": NaN}}')
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if self.behaviour == "litter":
            (output / "dropped.sh").write_text("echo hi")
        command = argv[argv.index("trojantrace_worker.sandbox_main") + 1 :]
        kind, source, target = command
        host_source = mounts[source]
        host_target = output / Path(target).name
        code = sandbox_main.main([kind, str(host_source), str(host_target)])
        return subprocess.CompletedProcess(argv, code, b"", b"")


class Plant:
    def __init__(self, tmp_path: Path) -> None:
        engine = create_engine(f"sqlite:///{tmp_path / 'cp.db'}")
        events = EventStore(engine)
        events.create_schema()
        accounts = AccountStore(engine)
        accounts.create_schema()
        self.jobs = JobQueue(engine)
        self.jobs.create_schema()
        self.worker_key = SigningKey.generate()
        app = create_app(
            PassportService(events, SigningKey.generate()),
            accounts=accounts,
            quarantine=QuarantineStore(tmp_path / "q", max_bytes=1 << 20),
            limiter=RateLimiter(capacity=1000, rate_per_second=1000.0),
            jobs=self.jobs,
            worker_keys={"worker-a": self.worker_key.verify_key},
        )
        self.client = TestClient(app)
        self.analyst = accounts.create_user("analyst", Role.ANALYST)
        self.worker_token = accounts.create_user("worker-a", Role.WORKER)
        self.work_root = tmp_path / "work"

    def submit(self, data: bytes, name: str = "m.safetensors") -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.analyst}"}
        stored = self.client.put(f"/uploads/{name}", content=data, headers=headers).json()
        body = {"kind": "inspect_safetensors", "input_sha256": stored["sha256"]}
        return dict(self.client.post("/jobs", json=body, headers=headers).json())

    def supervisor(self, behaviour: str = "inspect", **kwargs: Any) -> Supervisor:
        return Supervisor(
            api=ApiClient(cast(httpx.Client, self.client), self.worker_token),
            signer=self.worker_key,
            worker="worker-a",
            sandbox=SandboxConfig(image="sandbox:test", timeout_seconds=30),
            work_root=self.work_root,
            runner=StandInDocker(behaviour),
            **kwargs,
        )


@pytest.fixture
def plant(tmp_path: Path) -> Plant:
    return Plant(tmp_path)


def test_end_to_end_success(plant: Plant) -> None:
    job = plant.submit(safetensors_file())
    state = plant.supervisor().process_one()
    assert state is not None
    assert state["id"] == job["id"]
    assert state["status"] == "succeeded"
    bundle = bundle_from_dict(state["result"]["bundle"])
    key = plant.worker_key.verify_key
    assert verify_bundle(bundle, {key.key_id: key}) is None
    report = bundle.output["report"]
    assert report["tensors"][0]["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert list(plant.work_root.iterdir()) == []
    assert plant.supervisor().process_one() is None


def test_refused_input_fails_the_job(plant: Plant) -> None:
    plant.submit(b'{"not": "safetensors"}', name="m.json")
    state = plant.supervisor().process_one()
    assert state is not None
    assert state["status"] == "failed"
    assert "header length" in state["error"]


@pytest.mark.parametrize(
    ("behaviour", "error"),
    [
        ("hang", "timed out"),
        ("litter", "unexpected files"),
        ("nan", "canonical JSON"),
    ],
)
def test_sandbox_problems_fail_the_job(plant: Plant, behaviour: str, error: str) -> None:
    plant.submit(safetensors_file())
    state = plant.supervisor(behaviour).process_one()
    assert state is not None
    assert state["status"] == "failed"
    assert error in state["error"]


def test_oversize_input_is_not_downloaded(plant: Plant) -> None:
    job = plant.submit(safetensors_file())
    with pytest.raises(ApiError, match="exceeds"):
        plant.supervisor(max_input_bytes=10).process_one()
    assert plant.jobs.get(job["id"]).status == "running"


def test_digest_mismatch_fails_the_job(plant: Plant, monkeypatch: pytest.MonkeyPatch) -> None:
    plant.submit(safetensors_file())
    supervisor = plant.supervisor()
    monkeypatch.setattr(supervisor.api, "download_input", lambda *_: b"tampered")
    state = supervisor.process_one()
    assert state is not None
    assert "does not match its digest" in state["error"]


def test_unsupported_kind_fails_the_job(plant: Plant, monkeypatch: pytest.MonkeyPatch) -> None:
    plant.submit(safetensors_file())
    supervisor = plant.supervisor()
    original = supervisor.api.claim

    def claim(lease: float) -> dict[str, Any] | None:
        job = original(lease)
        return None if job is None else job | {"kind": "future_kind"}

    monkeypatch.setattr(supervisor.api, "claim", claim)
    with pytest.raises(ApiError, match="400"):
        supervisor.process_one()


def test_bad_token_raises(plant: Plant) -> None:
    api = ApiClient(cast(httpx.Client, plant.client), "tt_wrong")
    with pytest.raises(ApiError, match="401"):
        api.claim(60)
    with pytest.raises(ApiError, match="401"):
        api.download_input("x", 10)


def test_run_loop_stops(plant: Plant) -> None:
    plant.submit(safetensors_file())
    stop = threading.Event()
    supervisor = plant.supervisor()
    calls: list[str] = []
    original = supervisor.process_one

    def once() -> dict[str, Any] | None:
        result = original()
        calls.append("x")
        if len(calls) >= 2:
            stop.set()
        return result

    supervisor.process_one = once  # type: ignore[method-assign]
    supervisor.run(stop, poll_seconds=0.01)
    assert len(calls) == 2


def test_run_loop_survives_api_errors(plant: Plant) -> None:
    stop = threading.Event()
    supervisor = plant.supervisor()

    def broken() -> dict[str, Any] | None:
        stop.set()
        raise ApiError("down")

    supervisor.process_one = broken  # type: ignore[method-assign]
    supervisor.run(stop, poll_seconds=0.01)


def test_lease_covers_the_timeout(plant: Plant) -> None:
    assert plant.supervisor().lease_seconds == 150.0
