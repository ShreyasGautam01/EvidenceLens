"""Tests for logging configuration."""

from __future__ import annotations

import json
import logging

from evidencelens.logging import JsonFormatter, configure_logging


def test_json_formatter_emits_structured_json() -> None:
    record = logging.LogRecord(
        "test.logger", logging.INFO, __file__, 1, "hello %s", ("world",), None
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "INFO"
    assert payload["logger"] == "test.logger"
    assert payload["message"] == "hello world"


def test_configure_logging_replaces_handlers_and_sets_level() -> None:
    root = logging.getLogger()
    try:
        configure_logging("DEBUG", json_output=True)
        assert root.level == logging.DEBUG
        assert len(root.handlers) == 1

        configure_logging("WARNING")
        assert root.level == logging.WARNING
        assert len(root.handlers) == 1
    finally:
        configure_logging("INFO")


def test_third_party_request_loggers_are_quieted() -> None:
    try:
        configure_logging("INFO")
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING
    finally:
        configure_logging("INFO")
