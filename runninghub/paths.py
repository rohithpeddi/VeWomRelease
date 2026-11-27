"""
Central path / endpoint constants for the RunningHub pipeline.

All values are loaded from a closed-generation config YAML via the
``configs`` package.  Call :func:`set_closed_config_path` before any
other import to select a config file; otherwise the auto-detected
generation config is used and the constants below fall back to the
legacy hard-coded values.

The module-level names (``BASE_URL``, ``DEFAULT_INPUT_DIR``, …) are
populated lazily on first access, so ``api.py`` and
``run_wan27_extend.py`` can continue to ``from paths import …``
without changes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Make the project root importable so we can reach configs/
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path  # noqa: E402

# ---------------------------------------------------------------------------
# Config management
# ---------------------------------------------------------------------------
_closed_cfg: Optional[Dict[str, Any]] = None


def set_closed_config_path(path: str) -> None:
    """Point the closed-generation pipeline at an explicit YAML config.

    Must be called **before** any access to the module-level constants
    (e.g. from a ``--config`` CLI handler).  Delegates to
    :func:`configs.set_config_path`.
    """
    global _closed_cfg
    set_config_path(path)
    _closed_cfg = None          # invalidate cache


def load_closed_config() -> Dict[str, Any]:
    """Return the active closed-generation config (cached)."""
    global _closed_cfg
    if _closed_cfg is None:
        _closed_cfg = load_base_config()
    return _closed_cfg


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------

def _rh(key: str, default: str) -> str:
    """Look up ``runninghub.<key>`` in the active config."""
    cfg = load_closed_config()
    return cfg.get("runninghub", {}).get(key, default)


# ---------------------------------------------------------------------------
# RunningHub API  (backwards-compatible module-level names)
# ---------------------------------------------------------------------------
# Environment-variable overrides still win when set, matching the
# original behaviour.
# ---------------------------------------------------------------------------

def _get_base_url() -> str:
    return os.environ.get(
        "RUNNINGHUB_BASE_URL",
        _rh("base_url", "https://www.runninghub.ai/openapi/v2"),
    )

def _get_upload_path() -> str:
    return _rh("upload_path", "/media/upload/binary")

def _get_wan27_extend_path() -> str:
    return _rh("wan27_extend_path", "/alibaba/wan-2.7/video-extend")

def _get_pixverse_extend_path() -> str:
    return _rh("pixverse_extend_path", "/pixverse-v6/extend")

def _get_query_path() -> str:
    return _rh("query_path", "/query")

def _get_api_key_env() -> str:
    return _rh("api_key_env", "RUNNINGHUB_API_KEY")

def _get_input_dir() -> Path:
    cfg = load_closed_config()
    return Path(os.environ.get(
        "RH_INPUT_DIR",
        cfg.get("input_dir", r"/path/to/VideoWorldOOD\video_context"),
    ))

def _get_output_dir() -> Path:
    cfg = load_closed_config()
    return Path(os.environ.get(
        "RH_OUTPUT_DIR",
        cfg.get("output_dir", r"/path/to/VideoWorldOOD\ClosedVideoExtend"),
    ))


# ---------------------------------------------------------------------------
# Lazy module-level attributes
# ---------------------------------------------------------------------------
# ``api.py`` and ``run_wan27_extend.py`` do
#     from paths import BASE_URL, DEFAULT_INPUT_DIR, …
# so we expose them as properties of the module via __getattr__.
# ---------------------------------------------------------------------------

_ATTR_MAP = {
    "BASE_URL":             _get_base_url,
    "UPLOAD_PATH":          _get_upload_path,
    "WAN27_EXTEND_PATH":    _get_wan27_extend_path,
    "PIXVERSE_EXTEND_PATH": _get_pixverse_extend_path,
    "QUERY_PATH":           _get_query_path,
    "API_KEY_ENV":        _get_api_key_env,
    "DEFAULT_INPUT_DIR":  _get_input_dir,
    "DEFAULT_OUTPUT_DIR": _get_output_dir,
}


def __getattr__(name: str) -> Any:
    if name in _ATTR_MAP:
        return _ATTR_MAP[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
