"""Structured logger shared by every module.

Follows the logging policy in the team spec:
- INFO for key business events.
- WARN for recoverable issues / missing resources / fallbacks.
- ERROR for failures wrapping external calls.
- Each external call (HTTP, model load, file I/O) is guarded by try/except at the call site.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a configured logger. Safe to call repeatedly."""

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    logger.addHandler(handler)

    resolved_level = level or os.environ.get("LOG_LEVEL", "INFO")
    logger.setLevel(resolved_level.upper())
    logger.propagate = False
    return logger
