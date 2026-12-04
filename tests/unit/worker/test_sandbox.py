"""Tests for the sandbox runner, with a fake docker CLI."""

from __future__ import annotations

import itertools
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from trojantrace_worker.sandbox import (
    REPORT_NAME,
    SandboxConfig,
    SandboxError,
    collect_report,
    docker_run_argv,
    inspector_command,
    prepare_job_dir,
    run_sandbox,
)

CONFIG = SandboxConfig(image="trojantrace-sandbox:test", timeout_seconds=5)


def pairs(argv: list[str]) -> list[tuple[str, str]]:
    return list(itertools.pairwise(argv))


def test_argv_locks_the_container_down(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "model.safetensors")
    argv = docker_run_argv(CONFIG, "job-1", input_file, output_dir, ["python", "-V"])
    flags = pairs(argv)
    assert argv[:3] == ["docker", "run", "--rm"]
    for expected in [
        ("--network", "none"),
        ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges"),
        ("--user", "10001:10001"),
        ("--memory", "1024m"),
        ("--memory-swap", "1024m"),
        ("--pids-limit", "64"),
        ("--ipc", "none"),
        ("--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m"),  # noqa: S108
    ]:
        assert expected in flags
    assert "--read-only" in argv
    assert "--privileged" not in argv
    mounts = [value for flag, value in flags if flag == "--mount"]
    assert mounts == [
        f"type=bind,source={input_file.resolve()},target=/input/model.safetensors,readonly",
        f"type=bind,source={output_dir.resolve()},target=/output",
    ]
    assert argv[-3:] == ["trojantrace-sandbox:test", "python", "-V"]


def test_unsafe_mount_paths_are_refused(tmp_path: Path) -> None:
    bad = tmp_path / "a,readonly=false"
    bad.mkdir()
    with pytest.raises(SandboxError, match="mount source"):
        docker_run_argv(CONFIG, "j", bad / "f", tmp_path, [])


def test_inspector_command() -> None:
    assert inspector_command("inspect_safetensors", "m.safetensors") == [
        "python",
        "-I",
        "-m",
        "trojantrace_worker.sandbox_main",
        "inspect_safetensors",
        "/input/m.safetensors",
        "/output/result.json",
    ]


def test_job_dir_permissions(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"data", "in.bin")
    assert input_file.read_bytes() == b"data"
    assert stat.S_IMODE(input_file.stat().st_mode) == 0o444
    assert stat.S_IMODE(output_dir.stat().st_mode) == 0o777
    assert stat.S_IMODE(input_file.parent.stat().st_mode) == 0o700
    assert list(output_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("setup", "problem"),
    [
        (lambda d: None, "no report"),
        (lambda d: (d / REPORT_NAME).write_text("[1]"), "not a JSON object"),
        (lambda d: (d / REPORT_NAME).write_bytes(b"\xff{"), "not JSON"),
        (lambda d: (d / REPORT_NAME).write_text("x" * 20), "larger than"),
        (lambda d: (d / REPORT_NAME).mkdir(), "not a regular file"),
        (lambda d: (d / REPORT_NAME).symlink_to("/etc/hostname"), "not a regular file"),
    ],
)
def test_collect_report_problems(tmp_path: Path, setup: Any, problem: str) -> None:
    setup(tmp_path)
    report, reason = collect_report(tmp_path, max_bytes=10)
    assert report is None
    assert reason is not None
    assert problem in reason


class FakeDocker:
    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(argv)
        if argv[1] == "rm":
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if self.behaviour == "hang":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        if self.behaviour == "missing":
            raise FileNotFoundError("docker")
        output = Path(
            next(v for f, v in pairs(argv) if v.endswith("target=/output")).split(",")[1][7:]
        )
        (output / REPORT_NAME).write_text('{"ok": true}')
        if self.behaviour == "litter":
            (output / "extra.bin").write_bytes(b"x")
        return subprocess.CompletedProcess(argv, 0, b"", b"")


def test_run_collects_report(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "in.bin")
    docker = FakeDocker("ok")
    result = run_sandbox(CONFIG, input_file, output_dir, ["true"], runner=docker)
    assert result.exit_code == 0
    assert result.report == {"ok": True}
    assert result.problem is None
    assert result.unexpected_outputs == []
    assert len(docker.calls) == 1


def test_run_reports_unexpected_outputs(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "in.bin")
    result = run_sandbox(CONFIG, input_file, output_dir, ["true"], runner=FakeDocker("litter"))
    assert result.unexpected_outputs == ["extra.bin"]


def test_timeout_removes_the_container(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "in.bin")
    docker = FakeDocker("hang")
    result = run_sandbox(CONFIG, input_file, output_dir, ["sleep", "999"], runner=docker)
    assert result.timed_out
    assert result.report is None
    assert result.problem == "sandbox timed out"
    name = docker.calls[0][docker.calls[0].index("--name") + 1]
    assert docker.calls[1] == ["docker", "rm", "--force", name]


def test_missing_docker_is_an_error(tmp_path: Path) -> None:
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "in.bin")
    with pytest.raises(SandboxError, match="cannot start"):
        run_sandbox(CONFIG, input_file, output_dir, ["true"], runner=FakeDocker("missing"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image": ""},
        {"image": "--privileged"},
        {"image": "i", "memory_mb": 0},
        {"image": "i", "cpus": 0},
        {"image": "i", "timeout_seconds": 0},
    ],
)
def test_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must"):
        SandboxConfig(**kwargs)


def test_real_process_runner_is_the_default(tmp_path: Path) -> None:
    # Uses a stand-in "docker" script so the default subprocess path runs for real.
    fake = tmp_path / "fake-docker"
    fake.write_text("#!/bin/sh\nexit 7\n")
    fake.chmod(0o755)
    input_file, output_dir = prepare_job_dir(tmp_path, b"x", "in.bin")
    config = SandboxConfig(image="i", docker=str(fake), timeout_seconds=10)
    result = run_sandbox(config, input_file, output_dir, ["true"])
    assert result.exit_code == 7
    assert result.problem == "sandbox wrote no report"
    assert os.access(fake, os.X_OK)
