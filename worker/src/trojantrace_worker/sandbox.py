"""Start the sandbox container for one job and collect its report.

Runs on the worker host. The container gets no network, a read-only root
filesystem, no Linux capabilities, no privilege escalation, a non-root
user, memory, CPU and process limits, a small no-exec ``/tmp``, the input
file mounted read-only and one empty writable output directory. A hard
timeout kills it. The report it leaves behind is untrusted and is size
checked and parsed as JSON only.
"""

from __future__ import annotations

import json
import secrets
import stat
import subprocess  # nosec B404  (runs the docker CLI with a fixed argument list)
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

SANDBOX_INPUT_DIR: Final[str] = "/input"
SANDBOX_OUTPUT_DIR: Final[str] = "/output"
REPORT_NAME: Final[str] = "result.json"
_UNSAFE_MOUNT_CHARS: Final[frozenset[str]] = frozenset(",=\n\"'")

Runner = Callable[..., subprocess.CompletedProcess[bytes]]


class SandboxError(RuntimeError):
    """The sandbox could not be started or left no usable report."""


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Limits and image for the sandbox container."""

    image: str
    memory_mb: int = 1024
    cpus: float = 1.0
    pids: int = 64
    tmpfs_mb: int = 64
    timeout_seconds: float = 300.0
    user: str = "10001:10001"
    max_report_bytes: int = 8 * 1024 * 1024
    docker: str = "docker"

    def __post_init__(self) -> None:
        if not self.image or self.image.startswith("-"):
            raise ValueError("image must be a non-empty image reference")
        if min(self.memory_mb, self.pids, self.tmpfs_mb, self.max_report_bytes) < 1:
            raise ValueError("memory, pids, tmpfs and report limits must be positive")
        if self.cpus <= 0 or self.timeout_seconds <= 0:
            raise ValueError("cpus and timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class SandboxResult:
    """What the sandbox left behind."""

    exit_code: int | None
    timed_out: bool
    report: dict[str, Any] | None
    problem: str | None
    unexpected_outputs: list[str]


def _mount_path(path: Path) -> str:
    text = str(path.resolve())
    if any(c in _UNSAFE_MOUNT_CHARS for c in text):
        raise SandboxError(f"path {text!r} cannot be used as a mount source")
    return text


def _tmpfs(size_mb: int) -> str:
    # The container's own /tmp (a fresh tmpfs), never the host's.
    return f"/tmp:rw,noexec,nosuid,nodev,size={size_mb}m"  # noqa: S108  # nosec B108


def docker_run_argv(
    config: SandboxConfig,
    name: str,
    input_file: Path,
    output_dir: Path,
    command: Sequence[str],
) -> list[str]:
    """The exact ``docker run`` command for one sandboxed job."""
    target = f"{SANDBOX_INPUT_DIR}/{input_file.name}"
    return [
        config.docker,
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        config.user,
        "--memory",
        f"{config.memory_mb}m",
        "--memory-swap",
        f"{config.memory_mb}m",
        "--cpus",
        str(config.cpus),
        "--pids-limit",
        str(config.pids),
        "--ipc",
        "none",
        "--tmpfs",
        _tmpfs(config.tmpfs_mb),
        "--mount",
        f"type=bind,source={_mount_path(input_file)},target={target},readonly",
        "--mount",
        f"type=bind,source={_mount_path(output_dir)},target={SANDBOX_OUTPUT_DIR}",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        config.image,
        *command,
    ]


def inspector_command(kind: str, input_name: str) -> list[str]:
    """Command that runs the standard library inspector inside the image."""
    return [
        "python",
        "-I",
        "-m",
        "trojantrace_worker.sandbox_main",
        kind,
        f"{SANDBOX_INPUT_DIR}/{input_name}",
        f"{SANDBOX_OUTPUT_DIR}/{REPORT_NAME}",
    ]


def prepare_job_dir(root: Path, input_bytes: bytes, input_name: str) -> tuple[Path, Path]:
    """A private job directory with a read-only input and an empty output dir.

    The output directory is world-writable so the container's non-root user
    can write to it; its parent is owner-only, so nobody else on the host
    can reach it.
    """
    job_dir = root / f"job-{secrets.token_hex(8)}"
    job_dir.mkdir(mode=0o700, parents=True)
    input_file = job_dir / input_name
    input_file.write_bytes(input_bytes)
    input_file.chmod(0o444)
    output_dir = job_dir / "output"
    output_dir.mkdir()
    output_dir.chmod(0o777)  # nosec B103  (parent is 0700; the container user must write here)
    return input_file, output_dir


def collect_report(output_dir: Path, max_bytes: int) -> tuple[dict[str, Any] | None, str | None]:
    """Parse the sandbox's report, refusing links, oversize files and non-objects."""
    path = output_dir / REPORT_NAME
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None, "sandbox wrote no report"
    if not stat.S_ISREG(info.st_mode):
        return None, "report is not a regular file"
    if info.st_size > max_bytes:
        return None, f"report is larger than {max_bytes} bytes"
    try:
        report = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "report is not JSON"
    if not isinstance(report, dict):
        return None, "report is not a JSON object"
    return report, None


def run_sandbox(
    config: SandboxConfig,
    input_file: Path,
    output_dir: Path,
    command: Sequence[str],
    *,
    runner: Runner = subprocess.run,
) -> SandboxResult:
    """Run the container to completion or timeout and collect its report."""
    name = f"trojantrace-job-{secrets.token_hex(8)}"
    argv = docker_run_argv(config, name, input_file, output_dir, command)
    timed_out = False
    exit_code: int | None = None
    try:
        completed = runner(argv, capture_output=True, timeout=config.timeout_seconds, check=False)
        exit_code = completed.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        runner([config.docker, "rm", "--force", name], capture_output=True, timeout=60, check=False)
    except OSError as exc:
        raise SandboxError(f"cannot start the sandbox: {exc}") from exc
    unexpected = sorted(p.name for p in output_dir.iterdir() if p.name != REPORT_NAME)
    if timed_out:
        return SandboxResult(None, True, None, "sandbox timed out", unexpected)
    report, problem = collect_report(output_dir, config.max_report_bytes)
    return SandboxResult(exit_code, False, report, problem, unexpected)
