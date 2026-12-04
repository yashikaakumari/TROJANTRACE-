"""Capture the code and software environment a run executed in."""

from __future__ import annotations

import platform
import shutil
import subprocess  # nosec B404  (fixed git arguments, no shell, no user input)
import sys
from importlib import metadata
from pathlib import Path

from pydantic import BaseModel, ConfigDict

TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "numpy",
    "safetensors",
    "huggingface-hub",
    "mlflow",
    "trojantrace-common",
    "trojantrace-ml",
)


class GitState(BaseModel):
    """Commit and cleanliness of the working tree."""

    model_config = ConfigDict(frozen=True)

    commit: str | None
    dirty: bool | None


class EnvironmentInfo(BaseModel):
    """Software and hardware facts that can change numerical results."""

    model_config = ConfigDict(frozen=True)

    python: str
    platform: str
    machine: str
    packages: dict[str, str | None]
    torch_num_threads: int
    cuda_available: bool
    device: str


def git_state(repo_root: Path) -> GitState:
    """Return the HEAD commit and whether the working tree differs from it.

    Untracked files count as changes (ignored files do not), because a run
    can read an uncommitted config or module that no commit contains.

    Returns ``None`` fields when git or the repository is unavailable, so a
    run outside a checkout is recorded honestly rather than failing.
    """
    git = shutil.which("git")
    if git is None:
        return GitState(commit=None, dirty=None)
    try:
        commit = subprocess.run(  # noqa: S603  # nosec B603
            [git, "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603  # nosec B603
            [git, "status", "--porcelain", "--untracked-files=normal"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return GitState(commit=None, dirty=None)
    return GitState(commit=commit, dirty=bool(status.strip()))


def environment_info() -> EnvironmentInfo:
    """Collect interpreter, package and device information."""
    import torch  # local import keeps this module importable for metadata-only use

    packages: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    cuda = torch.cuda.is_available()
    return EnvironmentInfo(
        python=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        packages=packages,
        torch_num_threads=torch.get_num_threads(),
        cuda_available=cuda,
        device=torch.cuda.get_device_name(0) if cuda else "cpu",
    )
