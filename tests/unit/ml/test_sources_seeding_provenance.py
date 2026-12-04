"""Tests for model safety checks, seeding and provenance capture."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import torch

from trojantrace_ml.provenance import environment_info, git_state
from trojantrace_ml.seeding import make_generator, seed_everything
from trojantrace_ml.sources import UnsafeModelError, assert_safe_model_dir


def test_safe_model_dir_accepts_safetensors(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "config.json").write_text("{}")
    assert_safe_model_dir(tmp_path)


@pytest.mark.parametrize("name", ["pytorch_model.bin", "w.pt", "w.pth", "w.pkl", "w.ckpt"])
def test_pickle_weights_rejected(tmp_path: Path, name: str) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / name).write_bytes(b"x")
    with pytest.raises(UnsafeModelError, match="pickle"):
        assert_safe_model_dir(tmp_path)


def test_missing_safetensors_rejected(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(UnsafeModelError, match=r"no \.safetensors"):
        assert_safe_model_dir(tmp_path)


def test_seed_everything_repeats_torch_draws() -> None:
    seed_everything(5, num_threads=1)
    a = torch.rand(4)
    seed_everything(5, num_threads=1)
    assert torch.equal(a, torch.rand(4))
    assert torch.get_num_threads() == 1
    assert torch.are_deterministic_algorithms_enabled()


def test_generator_is_independent_of_global_state() -> None:
    first = torch.rand(3, generator=make_generator(11))
    torch.rand(100)
    assert torch.equal(first, torch.rand(3, generator=make_generator(11)))


@pytest.mark.parametrize(("seed", "threads"), [(-1, 1), (2**32, 1), (0, 0)])
def test_seed_everything_validates(seed: int, threads: int) -> None:
    with pytest.raises(ValueError, match="must be"):
        seed_everything(seed, num_threads=threads)


def test_git_state_clean_and_dirty(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607

    git("init", "-q")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    state = git_state(tmp_path)
    assert state.commit is not None
    assert len(state.commit) == 40
    assert state.dirty is False
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    git("add", ".gitignore")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "y")
    (tmp_path / "ignored.txt").write_text("x")
    assert git_state(tmp_path).dirty is False
    (tmp_path / "f").write_text("x")
    assert git_state(tmp_path).dirty is True  # untracked file
    git("add", "f")
    assert git_state(tmp_path).dirty is True  # staged change


def test_git_state_outside_repo(tmp_path: Path) -> None:
    state = git_state(tmp_path / "nowhere")
    assert state.commit is None
    assert state.dirty is None


def test_environment_info_records_versions() -> None:
    info = environment_info()
    assert info.packages["torch"] == torch.__version__
    assert info.packages["trojantrace-ml"] == "0.0.0"
    assert info.device == "cpu" or info.cuda_available
