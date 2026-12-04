"""Tests for trojantrace_common.structured_logging."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator

import pytest
import structlog

from trojantrace_common.structured_logging import configure_logging, get_logger


@pytest.fixture(autouse=True)
def _reset_structlog() -> Iterator[None]:
    yield
    structlog.reset_defaults()


def test_json_output_is_parseable_and_structured() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", log_format="json", stream=stream)
    get_logger("passport").info("model_registered", model_id="m-1", sha256="ab" * 32)

    record = json.loads(stream.getvalue().strip())
    assert record["event"] == "model_registered"
    assert record["component"] == "passport"
    assert record["model_id"] == "m-1"
    assert record["level"] == "info"
    assert record["timestamp"].endswith("Z")


def test_level_filters_lower_events() -> None:
    stream = io.StringIO()
    configure_logging(level="warning", log_format="json", stream=stream)
    logger = get_logger("worker")
    logger.info("hidden")
    logger.warning("shown")

    lines = stream.getvalue().strip().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["shown"]


def test_console_format_is_human_readable() -> None:
    stream = io.StringIO()
    configure_logging(level="DEBUG", log_format="console", stream=stream)
    get_logger("cli").debug("hello", n=1)
    output = stream.getvalue()
    assert "hello" in output
    assert "n=1" in output


def test_exception_is_rendered() -> None:
    stream = io.StringIO()
    configure_logging(stream=stream)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        get_logger("t").exception("failed")
    record = json.loads(stream.getvalue().strip())
    assert "RuntimeError: boom" in record["exception"]


def test_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="log level"):
        configure_logging(level="LOUD")


def test_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="log format"):
        configure_logging(log_format="xml")  # type: ignore[arg-type]
