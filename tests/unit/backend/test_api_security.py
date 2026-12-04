"""Authentication, role checks, rate limiting and uploads through the API."""

from __future__ import annotations

import json
import pickle
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trojantrace_backend.api import create_app
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import QuarantineStore

MAX_UPLOAD = 4096


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def quarantine(tmp_path: Path) -> QuarantineStore:
    return QuarantineStore(tmp_path / "quarantine", max_bytes=MAX_UPLOAD)


@pytest.fixture
def client(
    service: PassportService,
    accounts: AccountStore,
    quarantine: QuarantineStore,
    clock: FakeClock,
    jobs: JobQueue,
) -> TestClient:
    limiter = RateLimiter(capacity=5, rate_per_second=1.0, clock=clock)
    app = create_app(
        service,
        accounts=accounts,
        quarantine=quarantine,
        limiter=limiter,
        jobs=jobs,
        worker_keys={},
    )
    return TestClient(app)


@pytest.fixture
def tokens(accounts: AccountStore) -> dict[Role, str]:
    return {role: accounts.create_user(f"user-{role.value}", role) for role in Role}


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def stored(quarantine: QuarantineStore) -> list[Path]:
    return [p for p in quarantine.root.iterdir() if p.is_file()]


def safetensors_file() -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
    raw = header.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + bytes(8)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer tt_not-a-real-token"},
        {"Authorization": "Bearer something-else"},
    ],
)
def test_missing_or_invalid_token_gets_401(client: TestClient, headers: dict[str, str]) -> None:
    response = client.get("/verify", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "token" in response.json()["detail"]


def test_revoked_token_and_disabled_user_get_401(
    client: TestClient, accounts: AccountStore, tokens: dict[Role, str]
) -> None:
    assert client.get("/verify", headers=auth(tokens[Role.VIEWER])).status_code == 200
    assert accounts.revoke_token(tokens[Role.VIEWER])
    assert client.get("/verify", headers=auth(tokens[Role.VIEWER])).status_code == 401
    assert accounts.disable_user("user-analyst")
    assert client.get("/verify", headers=auth(tokens[Role.ANALYST])).status_code == 401


ROUTES: list[tuple[str, str, dict[str, object] | None]] = [
    ("GET", "/verify", None),
    ("GET", "/models/m/versions", None),
    ("POST", "/passport/m/1/events", {"event_type": "note", "payload": {}}),
    ("POST", "/models", {}),
    ("POST", "/checkpoints", None),
    ("PUT", "/uploads/a.json", None),
]


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_needs_a_token(
    client: TestClient, method: str, path: str, body: dict[str, object] | None
) -> None:
    assert client.request(method, path, json=body).status_code == 401


@pytest.mark.parametrize(
    ("role", "method", "path", "body", "allowed"),
    [
        (Role.VIEWER, "GET", "/verify", None, True),
        (Role.VIEWER, "POST", "/models", {}, False),
        (Role.VIEWER, "POST", "/passport/m/1/events", {"event_type": "note", "payload": {}}, False),
        (Role.VIEWER, "PUT", "/uploads/a.json", None, False),
        (Role.VIEWER, "POST", "/checkpoints", None, False),
        (Role.ANALYST, "POST", "/models", {}, True),
        (Role.ANALYST, "PUT", "/uploads/a.json", None, True),
        (Role.ANALYST, "POST", "/checkpoints", None, False),
        (Role.ADMIN, "POST", "/checkpoints", None, True),
        (Role.ADMIN, "PUT", "/uploads/a.json", None, True),
    ],
)
def test_roles_are_enforced(
    client: TestClient,
    tokens: dict[Role, str],
    role: Role,
    method: str,
    path: str,
    body: dict[str, object] | None,
    allowed: bool,
) -> None:
    kwargs: dict[str, object] = {"headers": auth(tokens[role])}
    if path.startswith("/uploads"):
        kwargs["content"] = b"{}"
    else:
        kwargs["json"] = body
    response = client.request(method, path, **kwargs)  # type: ignore[arg-type]
    if allowed:
        assert response.status_code != 403
    else:
        assert response.status_code == 403
        assert "lacks permission" in response.json()["detail"]


def test_rate_limit_per_token(
    client: TestClient, tokens: dict[Role, str], clock: FakeClock
) -> None:
    viewer = auth(tokens[Role.VIEWER])
    for _ in range(5):
        assert client.get("/verify", headers=viewer).status_code == 200
    limited = client.get("/verify", headers=viewer)
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "1"
    assert client.get("/verify", headers=auth(tokens[Role.ADMIN])).status_code == 200
    clock.now += 1.0
    assert client.get("/verify", headers=viewer).status_code == 200


def test_rate_limit_for_unauthenticated_callers(client: TestClient) -> None:
    for _ in range(5):
        assert client.get("/verify").status_code == 401
    assert client.get("/verify").status_code == 429


def test_upload_is_stored(
    client: TestClient, tokens: dict[Role, str], quarantine: QuarantineStore
) -> None:
    data = safetensors_file()
    response = client.put(
        "/uploads/model.safetensors", content=data, headers=auth(tokens[Role.ANALYST])
    )
    assert response.status_code == 201
    body = response.json()
    assert body["size"] == len(data)
    assert body["kind"] == "safetensors"
    assert quarantine.path_of(body["sha256"]).read_bytes() == data


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "weights.pt"])
def test_pickle_upload_is_refused_and_never_stored(
    client: TestClient, tokens: dict[Role, str], quarantine: QuarantineStore, name: str
) -> None:
    payload = pickle.dumps({"state_dict": [0.1, 0.2]})
    response = client.put(f"/uploads/{name}", content=payload, headers=auth(tokens[Role.ADMIN]))
    assert response.status_code == 400
    assert stored(quarantine) == []


def test_oversize_upload_gets_413(
    client: TestClient, tokens: dict[Role, str], quarantine: QuarantineStore
) -> None:
    response = client.put(
        "/uploads/big.txt", content=b"a" * (MAX_UPLOAD + 1), headers=auth(tokens[Role.ADMIN])
    )
    assert response.status_code == 413
    assert stored(quarantine) == []


def test_oversize_stream_without_length_gets_413(
    client: TestClient, tokens: dict[Role, str], quarantine: QuarantineStore
) -> None:
    def body() -> object:
        for _ in range(MAX_UPLOAD // 512 + 2):
            yield b"a" * 512

    response = client.put(
        "/uploads/big.txt",
        content=body(),  # type: ignore[arg-type]
        headers=auth(tokens[Role.ADMIN]),
    )
    assert response.status_code == 413
    assert stored(quarantine) == []


def test_bad_content_length_gets_400(client: TestClient, tokens: dict[Role, str]) -> None:
    headers = auth(tokens[Role.ADMIN]) | {"Content-Length": "abc"}
    response = client.put("/uploads/a.txt", content=b"x", headers=headers)
    assert response.status_code in (400, 422)
