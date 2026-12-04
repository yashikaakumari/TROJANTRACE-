"""Runs inside the sandbox container: inspect one file, write one report.

Usage inside the container::

    python -m trojantrace_worker.sandbox_main KIND /input/FILE /output/result.json

Standard library only, so the image holds nothing but Python and this file.
The input is treated as hostile: every size and offset is checked before it
is used, and nothing in the file is ever executed or deserialised beyond
JSON. Exit codes: 0 report written, 2 bad usage, 3 the input was refused.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any, Final

MAX_HEADER: Final[int] = 100 * 1024 * 1024
MAX_TENSORS: Final[int] = 100_000
CHUNK: Final[int] = 1024 * 1024
DTYPE_BYTES: Final[dict[str, int]] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}  # fmt: skip


class RefusedError(ValueError):
    """The input is not what it claims to be."""


def _tensor_entry(name: str, info: object, data_size: int) -> dict[str, Any]:
    if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
        raise RefusedError(f"tensor {name!r} is malformed")
    dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
    if dtype not in DTYPE_BYTES:
        raise RefusedError(f"tensor {name!r} has an unknown dtype")
    if not isinstance(shape, list) or not all(
        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
    ):
        raise RefusedError(f"tensor {name!r} has an invalid shape")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        or not 0 <= offsets[0] <= offsets[1] <= data_size
    ):
        raise RefusedError(f"tensor {name!r} points outside the file")
    count = 1
    for dim in shape:
        count *= dim
    if count * DTYPE_BYTES[dtype] != offsets[1] - offsets[0]:
        raise RefusedError(f"tensor {name!r} size does not match its shape and dtype")
    return {"name": name, "dtype": dtype, "shape": shape, "start": offsets[0], "end": offsets[1]}


def inspect_safetensors(path: Path) -> dict[str, Any]:
    """Describe a safetensors file: tensors, sizes and a digest of each tensor.

    Raises:
        RefusedError: the file is not a well formed safetensors file.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            raise RefusedError("file is too short")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len < 2 or header_len > MAX_HEADER or 8 + header_len > size:
            raise RefusedError("header length is invalid")
        try:
            header = json.loads(handle.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RefusedError("header is not JSON") from exc
        if not isinstance(header, dict):
            raise RefusedError("header is not a JSON object")
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
        ):
            raise RefusedError("__metadata__ must map strings to strings")
        if len(header) > MAX_TENSORS:
            raise RefusedError(f"more than {MAX_TENSORS} tensors")
        data_start = 8 + header_len
        data_size = size - data_start
        tensors = sorted(
            (_tensor_entry(n, i, data_size) for n, i in header.items()),
            key=lambda t: (t["start"], t["end"]),
        )
        position = 0
        for tensor in tensors:
            if tensor["start"] != position:
                raise RefusedError("tensors overlap or leave gaps")
            position = tensor["end"]
            digest = hashlib.sha256()
            handle.seek(data_start + tensor["start"])
            remaining = tensor["end"] - tensor["start"]
            while remaining:
                block = handle.read(min(CHUNK, remaining))
                if not block:  # pragma: no cover  (file shrank while reading)
                    raise RefusedError("file ended early")
                digest.update(block)
                remaining -= len(block)
            tensor["sha256"] = digest.hexdigest()
            tensor["bytes"] = tensor.pop("end") - tensor.pop("start")
        if position != data_size:
            raise RefusedError("data section does not match the header")
    return {
        "format": "safetensors",
        "file_bytes": size,
        "tensor_count": len(tensors),
        "total_tensor_bytes": data_size,
        "metadata": metadata,
        "tensors": sorted(tensors, key=lambda t: t["name"]),
    }


KINDS: Final = {"inspect_safetensors": inspect_safetensors}


def main(argv: list[str] | None = None) -> int:
    """Run one job and write its report; returns the process exit code."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3 or args[0] not in KINDS:
        sys.stderr.write(f"usage: KIND INPUT OUTPUT; KIND in {sorted(KINDS)}\n")
        return 2
    kind, source, target = args[0], Path(args[1]), Path(args[2])
    try:
        report: dict[str, Any] = {"ok": True, "report": KINDS[kind](source)}
        code = 0
    except RefusedError as exc:
        report = {"ok": False, "error": str(exc)}
        code = 3
    target.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
