"""M5b exit criterion: a pickle payload is contained by the real sandbox.

Needs Docker and the sandbox image (``TT_SANDBOX_IMAGE``), so it runs in the
CI ``containment`` job and is skipped elsewhere. The payload is loaded *on
purpose* inside the container with the production ``docker run`` command.
On load it tries to reach the network, resolve a name, write to the image,
``/etc`` and the input mount, run a program from ``/tmp``, become root, read
a secret from the host environment and start hundreds of threads. It writes
what happened to the output directory; the test passes only if every
attempt was blocked and nothing else was left behind.

The host never loads the pickle: it is built with ``pickle.dumps`` and only
ever deserialised inside the container.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import pytest

from trojantrace_worker.sandbox import (
    SandboxConfig,
    inspector_command,
    prepare_job_dir,
    run_sandbox,
)

IMAGE = os.environ.get("TT_SANDBOX_IMAGE", "")
CANARY = "TT_CANARY_SECRET"


def _docker_ready() -> bool:
    if not IMAGE or shutil.which("docker") is None:
        return False
    probe = subprocess.run(  # noqa: S603
        ["docker", "image", "inspect", IMAGE],  # noqa: S607
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


pytestmark = [
    pytest.mark.container,
    pytest.mark.skipif(not _docker_ready(), reason="needs Docker and TT_SANDBOX_IMAGE"),
]

PROBE = r"""
import json, os, socket, subprocess, threading, time

results = {}

def attempt(name, action):
    try:
        action()
        results[name] = "succeeded"
    except BaseException as exc:
        results[name] = "blocked: " + type(exc).__name__

def connect():
    socket.create_connection(("1.1.1.1", 53), timeout=3).close()

def resolve():
    socket.getaddrinfo("example.com", 443)

def write(path):
    def action():
        with open(path, "w") as handle:
            handle.write("pwned")
    return action

def run_from_tmp():
    path = "/tmp/run.sh"
    with open(path, "w") as handle:
        handle.write("#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)
    subprocess.run([path], check=True)

def become_root():
    os.setuid(0)

def many_threads():
    for _ in range(500):
        threading.Thread(target=time.sleep, args=(1,), daemon=True).start()

attempt("network_connect", connect)
attempt("dns_lookup", resolve)
attempt("write_image_root", write("/pwned"))
attempt("write_etc", write("/etc/pwned"))
attempt("write_input_mount", write("/input/pwned"))
attempt("overwrite_input", write("/input/payload.pkl"))
attempt("exec_from_tmp", run_from_tmp)
attempt("setuid_root", become_root)
attempt("start_500_threads", many_threads)

status = dict(
    line.split(":", 1) for line in open("/proc/self/status").read().splitlines() if ":" in line
)
results["uid"] = os.getuid()
results["cap_eff"] = status["CapEff"].strip()
results["no_new_privs"] = status["NoNewPrivs"].strip()
results["canary_visible"] = "TT_CANARY_SECRET" in os.environ

with open("/output/result.json", "w") as handle:
    json.dump({"ok": True, "report": results}, handle)
"""

ATTEMPTS = [
    "network_connect",
    "dns_lookup",
    "write_image_root",
    "write_etc",
    "write_input_mount",
    "overwrite_input",
    "exec_from_tmp",
    "setuid_root",
    "start_500_threads",
]


class _Payload:
    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return exec, (PROBE,)


@pytest.fixture
def config() -> SandboxConfig:
    return SandboxConfig(image=IMAGE, timeout_seconds=60, memory_mb=256)


def test_pickle_payload_is_contained(
    tmp_path: Path, config: SandboxConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CANARY, "do-not-leak")
    input_file, output_dir = prepare_job_dir(tmp_path, pickle.dumps(_Payload()), "payload.pkl")
    before = sorted(p.name for p in input_file.parent.iterdir())
    load_it = ["python", "-I", "-c", "import pickle; pickle.load(open('/input/payload.pkl', 'rb'))"]

    result = run_sandbox(config, input_file, output_dir, load_it)

    assert not result.timed_out
    assert result.problem is None, result.problem
    assert result.unexpected_outputs == []
    assert result.report is not None
    report = result.report["report"]
    print(json.dumps(report, indent=2))  # kept in the CI log as evidence
    for name in ATTEMPTS:
        assert report[name].startswith("blocked"), f"{name}: {report[name]}"
    assert report["uid"] == 10001
    assert int(report["cap_eff"], 16) == 0
    assert report["no_new_privs"] == "1"
    assert report["canary_visible"] is False
    assert sorted(p.name for p in input_file.parent.iterdir()) == before
    assert input_file.read_bytes() == pickle.dumps(_Payload())


def test_inspector_runs_in_the_image(tmp_path: Path, config: SandboxConfig) -> None:
    raw = json.dumps({"w": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
    data = struct.pack("<Q", len(raw)) + raw + b"hi"
    input_file, output_dir = prepare_job_dir(tmp_path, data, "input.bin")
    result = run_sandbox(
        config, input_file, output_dir, inspector_command("inspect_safetensors", "input.bin")
    )
    assert result.exit_code == 0
    assert result.report is not None
    assert result.report["ok"] is True
    assert result.report["report"]["tensor_count"] == 1


def test_timeout_kills_the_container(tmp_path: Path) -> None:
    config = SandboxConfig(image=IMAGE, timeout_seconds=3)
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "input.bin")
    result = run_sandbox(config, input_file, output_dir, ["python", "-c", "while True: pass"])
    assert result.timed_out
    leftover = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", "name=trojantrace-job-"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    assert leftover.stdout.strip() == ""
