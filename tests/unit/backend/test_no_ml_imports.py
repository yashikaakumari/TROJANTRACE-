"""The control plane must never import ML libraries that load model weights."""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN = ("torch", "transformers", "peft", "safetensors", "trojantrace_ml")


def test_backend_imports_no_ml_libraries() -> None:
    code = (
        "import sys\n"
        "import trojantrace_backend.api, trojantrace_backend.cli\n"
        f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert result.stdout.strip() == ""
