"""Seeding and deterministic execution.

Bit-for-bit reproducibility is only promised on the same hardware, thread
count and library versions. Across machines, results should match within a
tolerance, which the run manifest makes checkable by recording all three.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, num_threads: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch and pin the CPU thread count.

    Args:
        seed: Non-negative seed below 2**32.
        num_threads: Intra-op threads for PyTorch. Floating point reductions
            can differ with thread count, so it is part of the configuration.
        deterministic: Force deterministic PyTorch kernels; an op without a
            deterministic implementation then raises instead of silently
            producing run-to-run differences.

    Raises:
        ValueError: ``seed`` or ``num_threads`` is out of range.
    """
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")
    if num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)

    if deterministic:
        # Required by cuBLAS for deterministic matmuls on GPU; harmless on CPU.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    """Return a dedicated CPU generator, e.g. for data shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
