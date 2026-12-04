"""Tests for the trojantrace-worker CLI."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from trojantrace_common.signing import SigningKey, write_signing_key
from trojantrace_worker import cli


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/jobs/claim":
        return httpx.Response(204)
    return httpx.Response(500, text="boom")


@pytest.fixture
def setup(tmp_path: Path) -> list[str]:
    key = tmp_path / "worker.key"
    write_signing_key(SigningKey.generate(), key)
    token = tmp_path / "token"
    token.write_text("tt_example\n")
    return [
        "run",
        "--api",
        "http://control-plane.test",
        "--name",
        "worker-a",
        "--token-file",
        str(token),
        "--key",
        str(key),
        "--image",
        "sandbox:test",
        "--work-dir",
        str(tmp_path / "work"),
    ]


def client(fn: Callable[[httpx.Request], httpx.Response] = handler) -> httpx.Client:
    return httpx.Client(base_url="http://control-plane.test", transport=httpx.MockTransport(fn))


def test_once_with_empty_queue(setup: list[str]) -> None:
    assert cli.main([*setup, "--once"], http=client()) == 0


def test_once_with_api_error(setup: list[str]) -> None:
    broken = client(lambda r: httpx.Response(503, text="down"))
    assert cli.main([*setup, "--once"], http=broken) == 1


def test_bad_credentials(setup: list[str], tmp_path: Path) -> None:
    empty = tmp_path / "empty-token"
    empty.write_text("")
    args = list(setup)
    args[args.index("--token-file") + 1] = str(empty)
    assert cli.main([*args, "--once"], http=client()) == 1
    args = list(setup)
    args[args.index("--key") + 1] = str(tmp_path / "missing.key")
    assert cli.main([*args, "--once"], http=client()) == 1


def test_loop_mode(setup: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[threading.Event] = []

    def fake_run(self: object, stop: threading.Event, poll_seconds: float) -> None:
        calls.append(stop)

    monkeypatch.setattr("trojantrace_worker.supervisor.Supervisor.run", fake_run)
    assert cli.main([*setup, "--poll-seconds", "0.5"], http=client()) == 0
    assert len(calls) == 1


def test_default_client_is_created(setup: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trojantrace_worker.supervisor.Supervisor.run", lambda *a, **k: None)
    assert cli.main(setup) == 0
