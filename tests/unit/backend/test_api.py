"""Tests for the Passport HTTP API."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import manifest
from fastapi.testclient import TestClient

from trojantrace_backend.api import create_app
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import QuarantineStore
from trojantrace_common.hashing import FileEntry

V1 = manifest(("config.json", "a", 10), ("model.safetensors", "b", 1000))
V2 = manifest(("config.json", "a", 10), ("model.safetensors", "c", 1000))


@pytest.fixture
def client(
    service: PassportService, accounts: AccountStore, jobs: JobQueue, tmp_path: Path
) -> TestClient:
    app = create_app(
        service,
        accounts=accounts,
        quarantine=QuarantineStore(tmp_path / "quarantine", max_bytes=1024),
        limiter=RateLimiter(capacity=1000, rate_per_second=1000.0),
        jobs=jobs,
        worker_keys={},
    )
    token = accounts.create_user("admin", Role.ADMIN)
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def _body(version: str, m: tuple[str, list[FileEntry]]) -> dict[str, object]:
    digest, files = m
    return {
        "name": "qwen3-lora",
        "version": version,
        "digest": digest,
        "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in files],
        "source": "unit-test",
    }


def test_register_list_and_passport(client: TestClient) -> None:
    created = client.post("/models", json=_body("1.0", V1))
    assert created.status_code == 201
    assert created.json()["digest"] == V1[0]
    assert client.post("/models", json=_body("1.0", V1)).status_code == 409

    listed = client.get("/models/qwen3-lora/versions")
    assert [v["version"] for v in listed.json()] == ["1.0"]

    event = client.post(
        "/passport/qwen3-lora/1.0/events",
        json={"event_type": "note", "payload": {"text": "first look"}},
    )
    assert event.status_code == 201
    assert event.json()["seq"] == 1

    passport = client.get("/passport/qwen3-lora/1.0").json()
    assert passport["version"]["file_count"] == 2
    assert [e["event_type"] for e in passport["events"]] == ["model_version_registered", "note"]


def test_errors_map_to_status_codes(client: TestClient) -> None:
    assert client.get("/models/missing/versions").status_code == 404
    assert client.get("/passport/missing/1").status_code == 404
    bad_digest = _body("1.0", V1) | {"digest": V2[0]}
    response = client.post("/models", json=bad_digest)
    assert response.status_code == 400
    assert "does not match" in response.json()["detail"]
    assert client.post("/models", json=_body("1.0", V1) | {"extra": 1}).status_code == 422
    assert client.post("/models", json=_body("1.0", V1) | {"digest": "XYZ"}).status_code == 422
    client.post("/models", json=_body("1.0", V1))
    forbidden = client.post(
        "/passport/qwen3-lora/1.0/events",
        json={"event_type": "model_version_registered", "payload": {}},
    )
    assert forbidden.status_code == 400


def test_verify_checkpoint_and_compare(client: TestClient) -> None:
    client.post("/models", json=_body("1.0", V1))
    checkpoint = client.post("/checkpoints").json()
    assert checkpoint["length"] == 1
    client.post("/models", json=_body("2.0", V2))

    verify = client.get("/verify").json()
    assert verify == {
        "valid": True,
        "length": 2,
        "head_hash": verify["head_hash"],
        "first_bad_seq": None,
        "reason": None,
    }
    assert client.post("/checkpoints/verify", json=checkpoint).json() == {
        "consistent": True,
        "reason": None,
    }
    forged = checkpoint | {"length": 2}
    assert client.post("/checkpoints/verify", json=forged).json()["consistent"] is False

    diff = client.get("/compare/qwen3-lora/1.0/2.0").json()
    assert diff == {
        "same_digest": False,
        "added": [],
        "removed": [],
        "changed": ["model.safetensors"],
        "unchanged": 1,
    }
