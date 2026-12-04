"""Structured logging shared by every TrojanTrace X component.

All components log through structlog so that API requests, worker jobs and
experiment runs produce the same machine-readable event format. JSON output is
the default because logs are evidence in an investigation and must be parseable.
Console output is offered for local development only.
"""

from __future__ import annotations

import logging
import sys
from typing import Literal, TextIO

import structlog

LogFormat = Literal["json", "console"]

_VALID_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def configure_logging(
    level: str = "INFO",
    log_format: LogFormat = "json",
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and the standard library root logger.

    Safe to call more than once; the latest call wins.

    Args:
        level: One of DEBUG, INFO, WARNING, ERROR, CRITICAL (case-insensitive).
        log_format: ``"json"`` for one JSON object per line, ``"console"`` for humans.
        stream: Destination stream, defaults to ``sys.stderr``.

    Raises:
        ValueError: ``level`` or ``log_format`` is not recognised.
    """
    normalized = level.upper()
    if normalized not in _VALID_LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {sorted(_VALID_LEVELS)}")
    if log_format not in ("json", "console"):
        raise ValueError(f"unknown log format {log_format!r}; expected 'json' or 'console'")

    numeric_level = logging.getLevelNamesMapping()[normalized]
    output = stream if stream is not None else sys.stderr

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if log_format == "json"
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=structlog.PrintLoggerFactory(file=output),
        cache_logger_on_first_use=False,
    )

    logging.basicConfig(level=numeric_level, stream=output, format="%(message)s", force=True)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a logger bound to ``component=name``."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(component=name)
    return logger
