"""Read-only routes the dashboard needs: model listing, the caller, and published results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import manifest
from fastapi.testclient import TestClient

from trojantrace_backend.api import create_app
from trojantrace_backend.evidence import CATALOG, MAX_FILE_BYTES, EvidenceStore
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import QuarantineStore
from trojantrace_common.hashing import FileEntry

V1 = manifest(("config.json", "a", 10), ("model.safetensors", "b", 1000))
V2 = manifest(("config.json", "a", 10), ("model.safetensors", "c", 1000))


@pytest.fixture
def results(tmp_path: Path) -> Path:
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "M11.md").write_text("# M11 results\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n")
    (directory / "M11.json").write_text(json.dumps({"code_commit": "abc1234"}))
    (directory / "M12.md").write_text("# M12 results\n")
    return directory


def _app(
    service: PassportService,
    accounts: AccountStore,
    jobs: JobQueue,
    tmp_path: Path,
    evidence: EvidenceStore | None,
) -> TestClient:
    app = create_app(
        service,
        accounts=accounts,
        quarantine=QuarantineStore(tmp_path / "quarantine", max_bytes=1024),
        limiter=RateLimiter(capacity=1000, rate_per_second=1000.0),
        jobs=jobs,
        worker_keys={},
        evidence=evidence,
    )
    return TestClient(app)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(
    service: PassportService,
    accounts: AccountStore,
    jobs: JobQueue,
    tmp_path: Path,
    results: Path,
) -> TestClient:
    return _app(service, accounts, jobs, tmp_path, EvidenceStore(results))


def _register(
    service: PassportService, name: str, version: str, m: tuple[str, list[FileEntry]]
) -> None:
    digest, files = m
    service.register_version(name, version, digest=digest, files=files, source="test")


def test_models_lists_names_with_latest_version(
    client: TestClient, accounts: AccountStore, service: PassportService
) -> None:
    viewer = _auth(accounts.create_user("viewer", Role.VIEWER))
    assert client.get("/models", headers=viewer).json() == []
    _register(service, "qwen3-lora", "1.0", V1)
    _register(service, "other", "0.1", V1)
    _register(service, "qwen3-lora", "1.1", V2)
    listed = client.get("/models", headers=viewer).json()
    assert [m["name"] for m in listed] == ["other", "qwen3-lora"]
    assert listed[1]["version_count"] == 2
    assert listed[1]["latest_version"] == "1.1"


def test_me_reports_role_and_permissions(client: TestClient, accounts: AccountStore) -> None:
    viewer = client.get("/me", headers=_auth(accounts.create_user("viewer", Role.VIEWER)))
    assert viewer.json() == {
        "username": "viewer",
        "role": "viewer",
        "permissions": ["evidence:read", "passport:read"],
    }
    worker = client.get("/me", headers=_auth(accounts.create_user("bot", Role.WORKER)))
    assert worker.json()["permissions"] == ["jobs:work"]
    assert client.get("/me").status_code == 401


def test_evidence_index_and_item(client: TestClient, accounts: AccountStore) -> None:
    viewer = _auth(accounts.create_user("viewer", Role.VIEWER))
    index = client.get("/evidence", headers=viewer).json()
    assert [e["id"] for e in index] == list(CATALOG)
    assert {e["id"] for e in index if e["available"]} == {"M11", "M12"}
    item = client.get("/evidence/M11", headers=viewer).json()
    assert item["title"] == CATALOG["M11"].title
    assert item["markdown"].startswith("# M11 results")
    assert item["data"] == {"code_commit": "abc1234"}
    assert len(item["markdown_sha256"]) == 64
    bare = client.get("/evidence/M12", headers=viewer).json()
    assert bare["data"] is None
    assert bare["data_sha256"] is None


def test_evidence_refuses_unknown_missing_and_unsafe(
    client: TestClient, accounts: AccountStore, results: Path, tmp_path: Path
) -> None:
    viewer = _auth(accounts.create_user("viewer", Role.VIEWER))
    assert client.get("/evidence/M6", headers=viewer).status_code == 404
    assert client.get("/evidence/..%2FM11", headers=viewer).status_code == 404
    assert client.get("/evidence/README", headers=viewer).status_code == 404
    outside = tmp_path / "secret.md"
    outside.write_text("secret")
    (results / "M6.md").symlink_to(outside)
    assert client.get("/evidence/M6", headers=viewer).status_code == 404
    (results / "M9.md").write_text("x" * (MAX_FILE_BYTES + 1))
    response = client.get("/evidence/M9", headers=viewer)
    assert response.status_code == 500
    assert "larger" in response.json()["detail"]
    (results / "M8.md").write_text("# M8\n")
    (results / "M8.json").write_text("{not json")
    assert client.get("/evidence/M8", headers=viewer).status_code == 500
    (results / "M7.md").mkdir()
    assert client.get("/evidence/M7", headers=viewer).status_code == 500


def test_evidence_needs_the_permission(client: TestClient, accounts: AccountStore) -> None:
    worker = _auth(accounts.create_user("bot", Role.WORKER))
    assert client.get("/evidence", headers=worker).status_code == 403
    assert client.get("/evidence/M11", headers=worker).status_code == 403
    assert client.get("/evidence").status_code == 401


def test_without_a_store_the_catalog_is_empty(
    service: PassportService, accounts: AccountStore, jobs: JobQueue, tmp_path: Path
) -> None:
    client = _app(service, accounts, jobs, tmp_path, None)
    viewer = _auth(accounts.create_user("viewer", Role.VIEWER))
    assert client.get("/evidence", headers=viewer).json() == []
    assert client.get("/evidence/M11", headers=viewer).status_code == 404
