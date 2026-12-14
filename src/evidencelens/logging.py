"""Logging setup.

Human-readable output on the console; optional JSON lines for machine
consumption and later evaluation runs.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

from evidencelens.config import LogLevel


class JsonFormatter(logging.Formatter):
    """Minimal structured formatter: one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _build_handler(json_output: bool) -> logging.Handler:
    if json_output:
        json_handler = logging.StreamHandler(sys.stderr)
        json_handler.setFormatter(JsonFormatter())
        return json_handler
    rich_handler = RichHandler(
        console=Console(stderr=True),
        rich_tracebacks=True,
        show_path=False,
    )
    rich_handler.setFormatter(logging.Formatter("%(message)s"))
    return rich_handler


def configure_logging(level: LogLevel | str = LogLevel.INFO, *, json_output: bool = False) -> None:
    """Configure root logging once, replacing any previous handlers."""
    root = logging.getLogger()
    root.setLevel(str(level))
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(_build_handler(json_output))

    # Third-party request loggers are noisy at INFO and can leak request URLs
    # into the console. Application logs remain at the configured level.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return the named logger."""
    return logging.getLogger(name)
