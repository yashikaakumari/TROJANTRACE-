"""Tests for the in-sandbox inspector (run here on the host, as plain code)."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from trojantrace_worker.sandbox_main import main


def st_bytes(header: object, data: bytes) -> bytes:
    raw = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + data


def run(tmp_path: Path, data: bytes, kind: str = "inspect_safetensors") -> tuple[int, Any]:
    source = tmp_path / "input.bin"
    source.write_bytes(data)
    target = tmp_path / "result.json"
    code = main([kind, str(source), str(target)])
    return code, json.loads(target.read_text()) if target.exists() else None


def test_inspects_a_valid_file(tmp_path: Path) -> None:
    a, b = bytes(range(8)), b"\xff\xee"
    header = {
        "__metadata__": {"format": "pt"},
        "b": {"dtype": "U8", "shape": [2], "data_offsets": [8, 10]},
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    }
    code, result = run(tmp_path, st_bytes(header, a + b))
    assert code == 0
    report = result["report"]
    assert result["ok"] is True
    assert report["tensor_count"] == 2
    assert report["total_tensor_bytes"] == 10
    assert report["metadata"] == {"format": "pt"}
    assert [t["name"] for t in report["tensors"]] == ["a", "b"]
    assert report["tensors"][0] == {
        "name": "a",
        "dtype": "F32",
        "shape": [2],
        "bytes": 8,
        "sha256": hashlib.sha256(a).hexdigest(),
    }


def test_empty_tensor_list(tmp_path: Path) -> None:
    code, result = run(tmp_path, st_bytes({}, b""))
    assert code == 0
    assert result["report"]["tensor_count"] == 0


def _t(start: int, end: int, dtype: str = "U8", shape: list[int] | None = None) -> dict[str, Any]:
    return {"dtype": dtype, "shape": shape or [end - start], "data_offsets": [start, end]}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x00" * 4, "too short"),
        (struct.pack("<Q", 1) + b"{", "header length"),
        (struct.pack("<Q", 99) + b"{}", "header length"),
        (struct.pack("<Q", 2) + b"\xff\xfe", "not JSON"),
        (st_bytes([1], b""), "not a JSON object"),
        (st_bytes({"__metadata__": {"a": 1}}, b""), "__metadata__"),
        (st_bytes({"t": {"dtype": "U8"}}, b""), "malformed"),
        (st_bytes({"t": _t(0, 2, dtype="OBJ")}, bytes(2)), "unknown dtype"),
        (st_bytes({"t": _t(0, 2, shape=[True, 2])}, bytes(2)), "invalid shape"),
        (st_bytes({"t": _t(0, 4)}, bytes(2)), "outside the file"),
        (st_bytes({"t": _t(0, 2, dtype="F32", shape=[2])}, bytes(2)), "does not match its shape"),
        (st_bytes({"a": _t(0, 2), "b": _t(1, 3)}, bytes(3)), "overlap"),
        (st_bytes({"a": _t(0, 2)}, bytes(3)), "data section"),
    ],
)
def test_refuses_malformed_files(tmp_path: Path, data: bytes, message: str) -> None:
    code, result = run(tmp_path, data)
    assert code == 3
    assert result["ok"] is False
    assert message in result["error"]


def test_too_many_tensors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trojantrace_worker.sandbox_main.MAX_TENSORS", 1)
    code, result = run(tmp_path, st_bytes({"a": _t(0, 1), "b": _t(1, 2)}, bytes(2)))
    assert code == 3
    assert "more than 1" in result["error"]


@pytest.mark.parametrize("argv", [[], ["run_shell", "a", "b"], ["inspect_safetensors", "a"]])
def test_bad_usage(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
    assert "usage" in capsys.readouterr().err
