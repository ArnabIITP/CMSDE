"""
Structured JSON logging configuration for the CMSDE.

Provides a ``get_logger`` factory that returns a standard Python logger
configured to emit JSON-formatted log records, compatible with log
aggregation systems (e.g. Datadog, Loki, CloudWatch).
"""
from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from typing import Any


class JSONFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON objects.

    Fields emitted:
    - ``timestamp`` (ISO-8601 UTC)
    - ``level``
    - ``logger``
    - ``message``
    - ``module``, ``funcName``, ``lineno``
    - ``exc_info`` (only when an exception is present)
    - Any extra fields attached via the ``extra`` kwarg of the log call.
    """

    RESERVED_ATTRS: frozenset[str] = frozenset(
        {
            "args",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "message",
            "module",
            "msecs",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        record.message = record.getMessage()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
            "module": record.module,
            "funcName": record.funcName,
            "lineno": record.lineno,
        }

        # Attach exception info if present
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        # Attach any extra fields
        for key, value in record.__dict__.items():
            if key not in self.RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value

        return json.dumps(payload, default=str)


def configure_logging(
    level: int = logging.INFO,
    use_json: bool = True,
    stream=None,
) -> None:
    """
    Configures the root logger for the application.

    Call this once at application startup (e.g. in ``main.py`` or the
    orchestration entry-point).

    Args:
        level: Logging level (default: ``logging.INFO``).
        use_json: If True, use JSON formatting; otherwise use plain text.
        stream: Output stream (default: ``sys.stdout``).
    """
    root = logging.getLogger()
    if root.handlers:
        return  # Already configured

    handler = logging.StreamHandler(stream or sys.stdout)
    if use_json:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%SZ",
            )
        )
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger, ensuring the root logger is configured.

    Args:
        name: Logger name (typically ``__name__``).

    Returns:
        Configured ``logging.Logger`` instance.
    """
    configure_logging()
    return logging.getLogger(name)
