"""Repaired checkpoints: always a new directory, never the original adapter.

A repaired adapter is saved next to a manifest that names its parent run,
the parent adapter's hash, the method, and the evidence it used, so the
repair can be audited and the original is always there to compare with.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import torch

from trojantrace_common.hashing import hash_directory, sha256_bytes
from trojantrace_ml.repair.arms import RepairError

SCHEMA: Final[str] = "trojantrace.repair_manifest.v1"
MANIFEST_NAME: Final[str] = "repair_manifest.json"


def evidence_sha256(evidence: dict[str, Any]) -> str:
    """Hash of the evidence in canonical JSON."""
    return sha256_bytes(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode())


def save_repaired(
    model: torch.nn.Module,
    target: Path,
    *,
    parent_run_id: str,
    parent_adapter: Path,
    method: str,
    evidence: dict[str, Any],
    settings: dict[str, Any],
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Save ``model``'s adapter to ``target/adapter`` and write its manifest.

    Raises:
        RepairError: ``target`` exists, or lies inside the parent adapter.
    """
    parent = parent_adapter.resolve()
    destination = target.resolve()
    if destination == parent or parent in destination.parents:
        raise RepairError("a repair may not be written inside the original adapter")
    if target.exists():
        raise RepairError(f"refusing to overwrite an existing repair: {target}")
    save = getattr(model, "save_pretrained", None)
    if not callable(save):
        raise RepairError("model has no adapter to save")
    parent_sha = hash_directory(parent_adapter).sha256
    target.mkdir(parents=True)
    save(target / "adapter", safe_serialization=True)
    manifest = {
        "schema": SCHEMA,
        "parent_run_id": parent_run_id,
        "parent_adapter_sha256": parent_sha,
        "adapter_sha256": hash_directory(target / "adapter").sha256,
        "method": method,
        "evidence": evidence,
        "evidence_sha256": evidence_sha256(evidence),
        "settings": settings,
        "git_commit": git_commit,
        "created_at": datetime.now(UTC).isoformat(),
    }
    if hash_directory(parent_adapter).sha256 != parent_sha:  # pragma: no cover
        raise RepairError("the original adapter changed while the repair was saved")
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
