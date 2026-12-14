"""Published research results, served read-only.

Each milestone that produced results has a Markdown write-up and a JSON file
of every number in it, under ``docs/results/``. The store serves only the
ids in :data:`CATALOG`, only regular files directly inside its directory,
and never writes. The control plane does not compute or edit any result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from trojantrace_common.hashing import sha256_bytes

MAX_FILE_BYTES: Final[int] = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """What a published result is about."""

    title: str
    area: str
    question: str


CATALOG: Final[dict[str, CatalogEntry]] = {
    "M3": CatalogEntry(
        "Controlled backdoors",
        "robustness",
        "Do the planted backdoors work, and how strongly?",
    ),
    "M6": CatalogEntry(
        "Dataset poisoning forensics",
        "forensics",
        "Can poisoned training rows be found in the data?",
    ),
    "M7": CatalogEntry(
        "Trigger classifier",
        "classifier",
        "Can an input that carries a trigger be flagged before it reaches the model?",
    ),
    "M8": CatalogEntry(
        "Behavioral forensics",
        "behavior",
        "Where in the model does a known trigger act?",
    ),
    "M9": CatalogEntry(
        "Trigger discovery",
        "discovery",
        "Can an unknown trigger be found from the model alone?",
    ),
    "M10": CatalogEntry(
        "Model-level detection (H1)",
        "detection",
        "Does fusing data, weight, behavior and search signals beat the best single signal?",
    ),
    "M11": CatalogEntry(
        "Model repair (H2)",
        "surgery",
        "Does evidence-guided repair remove a backdoor better than generic repair?",
    ),
    "M12": CatalogEntry(
        "Continuous monitoring (H3)",
        "monitoring",
        "Does comparing each update with the last approved checkpoint catch an injected backdoor?",
    ),
}


class EvidenceError(ValueError):
    """A published result cannot be served; the message is safe to show."""


class EvidenceNotFoundError(EvidenceError):
    """No published result has this id."""


def _read(path: Path) -> bytes | None:
    if path.is_symlink() or not path.exists():
        return None
    if not path.is_file():
        raise EvidenceError(f"{path.name} is not a regular file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise EvidenceError(f"{path.name} is larger than {MAX_FILE_BYTES} bytes")
    return path.read_bytes()


class EvidenceStore:
    """Read-only access to the results directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def list(self) -> list[dict[str, Any]]:
        """Every catalog entry, in milestone order, with whether its write-up exists."""
        return [
            {
                "id": ident,
                "title": entry.title,
                "area": entry.area,
                "question": entry.question,
                "available": _read(self._directory / f"{ident}.md") is not None,
            }
            for ident, entry in CATALOG.items()
        ]

    def get(self, ident: str) -> dict[str, Any]:
        """One result: its write-up, its data and the hash of each file.

        Raises:
            EvidenceNotFoundError: unknown id, or the write-up is missing.
            EvidenceError: a file is not a regular file, is too large, or the
                JSON does not parse.
        """
        entry = CATALOG.get(ident)
        if entry is None:
            raise EvidenceNotFoundError(f"no published result {ident!r}")
        markdown = _read(self._directory / f"{ident}.md")
        if markdown is None:
            raise EvidenceNotFoundError(f"result {ident} is not published")
        raw = _read(self._directory / f"{ident}.json")
        data: Any = None
        if raw is not None:
            try:
                data = json.loads(raw)
            except ValueError as exc:
                raise EvidenceError(f"{ident}.json is not valid JSON") from exc
        return {
            "id": ident,
            "title": entry.title,
            "area": entry.area,
            "question": entry.question,
            "markdown": markdown.decode("utf-8"),
            "markdown_sha256": sha256_bytes(markdown),
            "data": data,
            "data_sha256": None if raw is None else sha256_bytes(raw),
        }
