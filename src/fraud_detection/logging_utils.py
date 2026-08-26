"""Logging and timing helpers shared by every phase of the pipeline."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: int = logging.INFO, log_file: Path | None = None) -> None:
    """Configure the root logger once, idempotently.

    Args:
        level: Minimum level emitted to the console.
        log_file: Optional file that additionally receives DEBUG-level records.
    """
    root = logging.getLogger()
    if getattr(root, "_fraud_detection_configured", False):
        return

    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(file_handler)

    # Third-party noise suppression.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    root._fraud_detection_configured = True  # type: ignore[attr-defined]  # noqa: SLF001


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger.

    Args:
        name: Usually ``__name__``.

    Returns:
        The configured :class:`logging.Logger`.
    """
    return logging.getLogger(name)


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Log the wall-clock duration of a block.

    Args:
        label: Human-readable description of the work being timed.
        logger: Logger to emit through; defaults to this module's logger.

    Yields:
        None. The elapsed time is logged on exit, including on failure.
    """
    log = logger or get_logger(__name__)
    log.info("%s ...", label)
    start = time.perf_counter()
    try:
        yield
    except Exception:
        log.exception("%s failed after %.2fs", label, time.perf_counter() - start)
        raise
    else:
        log.info("%s done in %.2fs", label, time.perf_counter() - start)


__all__ = ["configure_logging", "get_logger", "timed"]
