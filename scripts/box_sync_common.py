#!/usr/bin/env python3
"""
Shared config resolution for the Box sync scripts.

Centralizes the three things every ``scripts/sync_*_to_box.py`` needs so none
of them hardcode absolute paths or folder ids:

  1. loading the active anticipation config (``--config`` → this module's
     :data:`DEFAULT_CONFIG` when omitted),
  2. resolving the Box CCG credentials file, and
  3. reading a named ``box_sync.<purpose>`` entry — ``{folder_id, local_root}``
     — from that config.

Config schema (top level of each system config, e.g. config_local.yaml)::

    box_credentials_path: "<path>/box_cred.json"
    box_sync:
      textual_anticipation:
        folder_id: "<YOUR_BOX_FOLDER_ID>"
        local_root: "<machine path>/TextualAnticipation"
      video_context:
        folder_id: "<YOUR_BOX_FOLDER_ID>"
      ...

The folder ids are the SAME on every machine; only ``local_root`` and
``box_credentials_path`` are machine-specific, which is exactly what the
per-machine system configs (config_local / config_pragya / config_utd)
override.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Project root setup — make `configs` importable when run as a script.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path  # noqa: E402

# Config used when a sync script is run without an explicit --config.
DEFAULT_CONFIG = "configs/anticipation/config_local.yaml"

# Credential fallbacks, tried only after --box-cred / $BOX_CRED_PATH / the
# config value — in case the config points at another machine's path.
_CRED_CANDIDATES = [
    str(Path.home() / "box_cred.json"),
]


def load_config(config_path: Optional[str]) -> dict:
    """Set the active config (or :data:`DEFAULT_CONFIG`) and return it merged.

    Also applies the config's ``box_proxy`` (if any) so Box is reachable on
    clusters that require an HTTP proxy — see :func:`apply_proxy`.
    """
    set_config_path(config_path or DEFAULT_CONFIG)
    cfg = load_base_config()
    apply_proxy(cfg)
    return cfg


def apply_proxy(cfg: dict) -> Optional[str]:
    """Export the config's ``box_proxy`` into the environment, if set.

    On clusters behind a firewall, ``api.box.com`` may only be reachable
    through an HTTP proxy. Set ``box_proxy`` in that machine's config
    (e.g. ``http://<proxy_host>:<port>``) and every sync script routes
    through it automatically.

    A proxy already present in the environment (``https_proxy`` / ``http_proxy``
    exported by hand) is never overwritten. Returns the effective proxy, or the
    already-exported one, or ``None`` when no proxy is in play (e.g. machines
    with direct internet, which simply omit ``box_proxy``).
    """
    proxy = cfg.get("box_proxy")
    if proxy:
        for var in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY"):
            os.environ.setdefault(var, str(proxy))
    return (
        os.environ.get("https_proxy")
        or os.environ.get("HTTPS_PROXY")
        or (str(proxy) if proxy else None)
    )


def _first_existing(candidates) -> Optional[str]:
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def resolve_box_cred(cfg: dict, cli: Optional[str] = None) -> Optional[str]:
    """Resolve the box_cred.json path.

    Priority: ``--box-cred`` > ``$BOX_CRED_PATH`` > config
    ``box_credentials_path`` (if it exists on disk) > the first existing
    known candidate. Returns the config value even if it does not exist locally
    (so the error message names the configured path), falling back to a
    candidate only when the config sets nothing.
    """
    if cli:
        return cli
    env = os.environ.get("BOX_CRED_PATH")
    if env and Path(env).exists():
        return env
    cfg_path = cfg.get("box_credentials_path")
    if cfg_path and Path(cfg_path).exists():
        return str(cfg_path)
    return str(cfg_path) if cfg_path else _first_existing(_CRED_CANDIDATES)


def _entry(cfg: dict, purpose: str) -> dict:
    return dict((cfg.get("box_sync", {}) or {}).get(purpose, {}) or {})


def box_sync_folder_id(
    cfg: dict,
    purpose: str,
    cli: Optional[str] = None,
    fallback: Optional[str] = None,
) -> Optional[str]:
    """Box folder id for *purpose*: ``cli`` > ``box_sync.<purpose>.folder_id`` > fallback."""
    if cli:
        return str(cli)
    fid = _entry(cfg, purpose).get("folder_id")
    if fid:
        return str(fid)
    return str(fallback) if fallback else None


def box_sync_local_root(
    cfg: dict,
    purpose: str,
    cli: Optional[str] = None,
    fallback: Optional[str] = None,
    key: str = "local_root",
) -> Optional[Path]:
    """Local root for *purpose*: ``cli`` > ``box_sync.<purpose>.<key>`` > fallback."""
    if cli:
        return Path(cli)
    val = _entry(cfg, purpose).get(key)
    if val:
        return Path(val)
    return Path(fallback) if fallback else None
