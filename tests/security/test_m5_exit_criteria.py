"""M5 exit criteria: a pickle payload is contained, an oversize upload is
rejected, and an unauthorized role is denied.

The pickle here is a real code-execution payload with a harmless effect: on
load it would create a directory inside the test's temporary folder. The
test checks the payload with ``pickletools`` (never by loading it), sends it
through the HTTP API under every accepted file name and as a PyTorch-style
zip container, and asserts it is refused, never stored and never run.
"""

from __future__ import annotations

import io
import os
import pickle
import pickletools
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from trojantrace_backend.api import create_app
from trojantrace_backend.jobs.queue import JobQueue
from trojantrace_backend.passport.service import PassportService
from trojantrace_backend.passport.store import EventStore
from trojantrace_backend.security.accounts import AccountStore, Role
from trojantrace_backend.security.ratelimit import RateLimiter
from trojantrace_backend.security.uploads import ALLOWED_SUFFIXES, QuarantineStore
from trojantrace_common.signing import SigningKey

MAX_UPLOAD = 64 * 1024


class _Payload:
    """Pickles to ``os.mkdir(marker)``: proof of execution without harm."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return os.mkdir, (str(self.marker),)


@pytest.fixture
def marker(tmp_path: Path) -> Path:
    return tmp_path / "pickle-was-loaded"


@pytest.fixture
def payload(marker: Path) -> bytes:
    data = pickle.dumps(_Payload(marker), protocol=4)
    opcodes = {op.name for op, _, _ in pickletools.genops(data)}
    assert "REDUCE" in opcodes  # it would call a function when loaded
    assert b"mkdir" in data
    return data


@pytest.fixture
def quarantine(tmp_path: Path) -> QuarantineStore:
    return QuarantineStore(tmp_path / "quarantine", max_bytes=MAX_UPLOAD)


@pytest.fixture
def setup(tmp_path: Path, quarantine: QuarantineStore) -> tuple[TestClient, dict[Role, str]]:
    engine = create_engine(f"sqlite:///{tmp_path / 'control.db'}")
    events = EventStore(engine)
    events.create_schema()
    accounts = AccountStore(engine)
    accounts.create_schema()
    jobs = JobQueue(engine)
    jobs.create_schema()
    app = create_app(
        PassportService(events, SigningKey.generate()),
        accounts=accounts,
        quarantine=quarantine,
        limiter=RateLimiter(capacity=1000, rate_per_second=1000.0),
        jobs=jobs,
        worker_keys={},
    )
    tokens = {role: accounts.create_user(f"m5-{role.value}", role) for role in Role}
    return TestClient(app), tokens


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _nothing_kept(quarantine: QuarantineStore) -> bool:
    kept = [p for p in quarantine.root.iterdir() if p.is_file()]
    leftovers = list((quarantine.root / ".incoming").iterdir())
    return kept == [] and leftovers == []


@pytest.mark.parametrize("suffix", sorted(ALLOWED_SUFFIXES))
def test_pickle_payload_is_contained_whatever_its_name(
    setup: tuple[TestClient, dict[Role, str]],
    quarantine: QuarantineStore,
    payload: bytes,
    marker: Path,
    suffix: str,
) -> None:
    client, tokens = setup
    response = client.put(
        f"/uploads/model{suffix}", content=payload, headers=_auth(tokens[Role.ADMIN])
    )
    assert response.status_code == 400
    assert "pickle" in response.json()["detail"]
    assert _nothing_kept(quarantine)
    assert not marker.exists()


def test_pytorch_style_zip_container_is_contained(
    setup: tuple[TestClient, dict[Role, str]],
    quarantine: QuarantineStore,
    payload: bytes,
    marker: Path,
) -> None:
    client, tokens = setup
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        archive.writestr("archive/version", "3\n")
    response = client.put(
        "/uploads/model.safetensors", content=buffer.getvalue(), headers=_auth(tokens[Role.ADMIN])
    )
    assert response.status_code == 400
    assert "zip" in response.json()["detail"]
    assert _nothing_kept(quarantine)
    assert not marker.exists()


@pytest.mark.parametrize("name", ["model.pt", "model.bin", "model.pkl", "model.ckpt"])
def test_pickle_file_types_are_refused_by_name(
    setup: tuple[TestClient, dict[Role, str]],
    quarantine: QuarantineStore,
    payload: bytes,
    name: str,
) -> None:
    client, tokens = setup
    response = client.put(f"/uploads/{name}", content=payload, headers=_auth(tokens[Role.ADMIN]))
    assert response.status_code == 400
    assert "not allowed" in response.json()["detail"]
    assert _nothing_kept(quarantine)


def test_oversize_upload_is_rejected(
    setup: tuple[TestClient, dict[Role, str]], quarantine: QuarantineStore
) -> None:
    client, tokens = setup
    body = b"a" * (MAX_UPLOAD + 1)
    response = client.put("/uploads/big.txt", content=body, headers=_auth(tokens[Role.ADMIN]))
    assert response.status_code == 413
    assert _nothing_kept(quarantine)


@pytest.mark.parametrize(
    ("role", "method", "path"),
    [
        (Role.VIEWER, "PUT", "/uploads/notes.txt"),
        (Role.VIEWER, "POST", "/models"),
        (Role.VIEWER, "POST", "/checkpoints"),
        (Role.ANALYST, "POST", "/checkpoints"),
    ],
)
def test_unauthorized_role_is_denied(
    setup: tuple[TestClient, dict[Role, str]],
    quarantine: QuarantineStore,
    role: Role,
    method: str,
    path: str,
) -> None:
    client, tokens = setup
    response = client.request(method, path, content=b"hello", headers=_auth(tokens[role]))
    assert response.status_code == 403
    assert _nothing_kept(quarantine)
    assert client.get("/verify", headers=_auth(tokens[Role.ADMIN])).json()["length"] == 0
