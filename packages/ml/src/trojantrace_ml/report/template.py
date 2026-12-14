"""Report templates whose numbers all come from published results.

A placeholder names a results file, a path inside it and a format::

    {{M11:summary/arms/clean_finetune/asr_after|f2}}

The path uses ``/`` between keys (keys may contain dots) and a whole number
for a list index. Formats: ``f1``, ``f2``, ``f3`` (fixed decimals), ``pct``
(times 100, no decimals, with ``%``) and ``int``.

:func:`lint` refuses a template with a decimal number or a percentage typed
outside a placeholder or code, so a result cannot be typed by hand.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

PLACEHOLDER = re.compile(r"\{\{\s*(?P<source>M\d+):(?P<path>[^|{}]+?)(?:\|(?P<fmt>\w+))?\s*\}\}")
FORMATS = ("f1", "f2", "f3", "pct", "int")
DEFAULT_FORMAT = "f2"

_FENCE = re.compile(r"^```.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)")
_SECTION_NUMBER = re.compile(r"^#{1,6}[ \t]+\d+(?:\.\d+)*[ \t]", re.MULTILINE)
# A decimal or a percentage that is not part of a name like v2.11.9 or Qwen3-0.6B.
# A sentence may end right after the number ("fell to 0.75.").
_TYPED_RESULT = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\d)|(?<![\w.])\d+(?:\.\d+)?\s?%")


class ReportError(Exception):
    """A template or a placeholder cannot be rendered."""


@dataclass(frozen=True, slots=True)
class Placeholder:
    """One ``{{source:path|format}}`` in a template."""

    source: str
    path: str
    fmt: str
    line: int

    @property
    def ident(self) -> str:
        """Stable id of the number: ``source:path``."""
        return f"{self.source}:{self.path}"


@dataclass(frozen=True, slots=True)
class Number:
    """A rendered number and where it came from."""

    ident: str
    source: str
    path: str
    value: float
    text: str
    line: int


def placeholders(template: str) -> list[Placeholder]:
    """Every placeholder in ``template``, in order.

    Raises:
        ReportError: a placeholder has an unknown format.
    """
    found: list[Placeholder] = []
    for match in PLACEHOLDER.finditer(template):
        fmt = match.group("fmt") or DEFAULT_FORMAT
        line = template.count("\n", 0, match.start()) + 1
        if fmt not in FORMATS:
            raise ReportError(f"line {line}: unknown format {fmt!r} (use one of {FORMATS})")
        path = match.group("path").strip()
        found.append(Placeholder(match.group("source"), path, fmt, line))
    return found


def lookup(data: object, path: str) -> float:
    """The number at ``path`` (keys separated by ``/``) inside ``data``.

    Raises:
        ReportError: a key or index is missing, or the value is not a finite number.
    """
    current: object = data
    for part in path.split("/"):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise ReportError(f"{path}: no {part!r}")
    if isinstance(current, bool) or not isinstance(current, int | float):
        raise ReportError(f"{path}: not a number ({type(current).__name__})")
    value = float(current)
    if not math.isfinite(value):
        raise ReportError(f"{path}: not a finite number")
    return value


def format_value(value: float, fmt: str) -> str:
    """Text for ``value`` in format ``fmt``."""
    if fmt == "pct":
        return f"{round(value * 100)}%"
    if fmt == "int":
        if value != int(value):
            raise ReportError(f"{value} is not a whole number")
        return str(int(value))
    digits = int(fmt[1:])
    text = f"{value:.{digits}f}"
    return "0." + "0" * digits if text == "-0." + "0" * digits else text


def lint(template: str) -> list[str]:
    """Problems that would let a hand-typed result into the report.

    Code blocks, code spans, link targets, placeholders and a heading's
    section number (``### 4.1 ...``) are ignored; anywhere else a decimal
    number or a percentage is a problem.
    """
    problems: list[str] = []
    try:
        placeholders(template)
    except ReportError as exc:
        problems.append(str(exc))

    def blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    text = template
    for pattern in (_FENCE, PLACEHOLDER, _CODE_SPAN, _LINK_TARGET, _SECTION_NUMBER):
        text = pattern.sub(blank, text)
    for number, line in enumerate(text.splitlines(), start=1):
        for match in _TYPED_RESULT.finditer(line):
            problems.append(f"line {number}: typed number {match.group(0).strip()!r}")
    return problems


def render(template: str, results: Mapping[str, Any]) -> tuple[str, list[Number]]:
    """Fill every placeholder from ``results`` (results file id to its data).

    Raises:
        ReportError: the template fails :func:`lint`, names an unknown results
            file, or a path does not lead to a number.
    """
    problems = lint(template)
    if problems:
        raise ReportError("; ".join(problems))
    numbers: list[Number] = []

    def fill(match: re.Match[str]) -> str:
        fmt = match.group("fmt") or DEFAULT_FORMAT
        source = match.group("source")
        path = match.group("path").strip()
        line = template.count("\n", 0, match.start()) + 1
        if source not in results:
            raise ReportError(f"line {line}: no results file {source}")
        try:
            value = lookup(results[source], path)
            text = format_value(value, fmt)
        except ReportError as exc:
            raise ReportError(f"line {line}: {source}:{exc}") from None
        numbers.append(Number(f"{source}:{path}", source, path, value, text, line))
        return text

    return PLACEHOLDER.sub(fill, template), numbers
