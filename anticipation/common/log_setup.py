"""
Logging setup for the anticipation pipelines.

Configures a dual-handler logging system:
  * **Console**: coloured, concise format (INFO+) to stdout.
  * **File**: verbose format (DEBUG+) written to a timestamped log file under
    ``{log_root}/logs/{run_name}_{timestamp}.log``.

Every module under ``anticipation.*`` already declares
``logger = logging.getLogger(__name__)``, so they all automatically
inherit the handlers configured here.

Call :func:`setup_logging` once at the top of the driver to activate.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    log_root: Path | str,
    run_name: str = "anticipation",
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
) -> Path:
    """Configure the ``anticipation`` logger hierarchy.

    Parameters
    ----------
    log_root : Path
        Directory where the ``logs/`` subdirectory will be created.
    run_name : str
        Prefix for the log file name (e.g. ``"early_detection"``).
    console_level / file_level : int
        Minimum severity for each handler.

    Returns
    -------
    Path
        Absolute path to the created log file.
    """
    log_dir = Path(log_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{run_name}_{timestamp}.log"

    # ── Formatters ───────────────────────────────────────────────────
    file_fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-5s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-5s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── File handler (verbose, includes DEBUG) ───────────────────────
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setLevel(file_level)
    fh.setFormatter(file_fmt)

    # ── Console handler (concise, INFO+) ─────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(console_fmt)

    # ── Configure the anticipation root logger ───────────────────────
    # All ``anticipation.*`` child loggers inherit these handlers.
    ant_logger = logging.getLogger("anticipation")
    ant_logger.setLevel(logging.DEBUG)

    # Remove any pre-existing handlers (idempotent re-calls).
    ant_logger.handlers.clear()
    ant_logger.addHandler(fh)
    ant_logger.addHandler(ch)

    # Also capture logs from the VLM backends and model layers.
    for extra_name in ("models.vlms", "evaluation.tools.backends"):
        extra = logging.getLogger(extra_name)
        extra.setLevel(logging.DEBUG)
        extra.handlers.clear()
        extra.addHandler(fh)
        extra.addHandler(ch)

    ant_logger.info("Logging initialised -> %s", log_file)
    return log_file
