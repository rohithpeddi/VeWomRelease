"""
Prompt Configuration Loader.

Loads prompt templates from YAML files in ``configs/prompts/``.
All models import prompts through this module instead of
hardcoding strings in Python source.

Hierarchy::

    configs/prompts/
    ├── v2v/
    │   ├── baseline.yaml
    │   ├── baseline_detailed.yaml
    │   └── anticipation/
    │       └── state_baseline.yaml
    ├── negative/
    │   ├── default.yaml
    │   └── anticipation.yaml
    └── vlm/
        └── state_extraction.yaml

Usage::

    from configs.prompts import (
        get_negative_prompt,
        get_v2v_prompt_config,
        get_anticipation_prompt_config,
        get_vlm_prompts,
    )

    neg = get_negative_prompt()                # default negative
    neg = get_negative_prompt("anticipation")  # anticipation-specific

    v2v_cfg = get_v2v_prompt_config("baseline")
    ant_cfg = get_anticipation_prompt_config()
    vlm_cfg = get_vlm_prompts()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from configs.setting_aliases import normalize_setting

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent
_cache: Dict[str, Any] = {}


# ──────────────────────────────────────────────────────────────────────
# Core loader
# ──────────────────────────────────────────────────────────────────────


def load_prompt_config(path: str) -> Dict[str, Any]:
    """Load a prompt YAML file from ``configs/prompts/{path}.yaml``.

    Results are cached in-memory so repeated calls are free.

    Parameters
    ----------
    path : str
        Slash-separated path relative to ``configs/prompts/``,
        **without** the ``.yaml`` extension.
        Examples: ``"v2v/baseline"``, ``"negative/default"``,
        ``"vlm/state_extraction"``.

    Returns
    -------
    dict
        Parsed YAML contents.

    Raises
    ------
    FileNotFoundError
        If the YAML file does not exist.
    """
    # Old style names ("v2v/cinematic", ...) resolve to the renamed files.
    path = normalize_setting(path)
    if path in _cache:
        return _cache[path]

    yaml_path = _PROMPTS_DIR / f"{path}.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Prompt config not found: {yaml_path}\n"
            f"Expected a YAML file at configs/prompts/{path}.yaml"
        )

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # Handle _base inheritance (single level)
    base_ref = data.pop("_base", None)
    if base_ref:
        # Resolve base relative to the same directory as the current file
        parent_dir = str(Path(path).parent)
        base_path = f"{parent_dir}/{base_ref}" if parent_dir != "." else base_ref
        base_data = load_prompt_config(base_path)
        # Merge: base provides defaults, current file overrides
        merged = dict(base_data)
        merged.update(data)
        data = merged

    _cache[path] = data
    logger.debug("Loaded prompt config: %s", yaml_path)
    return data


def clear_cache() -> None:
    """Clear the prompt config cache (useful for testing)."""
    _cache.clear()


# ──────────────────────────────────────────────────────────────────────
# Typed accessors
# ──────────────────────────────────────────────────────────────────────


def get_negative_prompt(name: str = "default") -> str:
    """Load a negative prompt string.

    Parameters
    ----------
    name : str
        Name of the negative prompt file (without extension).
        ``"default"`` or ``"anticipation"``.

    Returns
    -------
    str
        The negative prompt text, whitespace-normalized.
    """
    cfg = load_prompt_config(f"negative/{name}")
    text = cfg.get("negative_prompt", "")
    # YAML block scalars may contain trailing newlines
    return " ".join(text.split())


def get_v2v_prompt_config(style: str = "baseline") -> Dict[str, Any]:
    """Load a V2V prompt layer config.

    Parameters
    ----------
    style : str
        Prompt style name.  Maps to
        ``configs/prompts/v2v/{style}.yaml``.
        Examples: ``"baseline"``, ``"baseline_detailed"``.

    Returns
    -------
    dict
        Full prompt layer config with keys like
        ``dataset_environments``, ``dataset_physics``,
        ``camera_anticipation``, ``consistency_constraints``,
        ``rendering_style``, etc.
    """
    return load_prompt_config(f"v2v/{style}")


def get_anticipation_prompt_config() -> Dict[str, Any]:
    """Load anticipation (state_baseline) prompt fragments.

    Returns
    -------
    dict
        Keys: ``camera_suffix``, ``consistency_footer``,
        ``consistency_short``, ``subsequent_camera``.
    """
    return load_prompt_config("v2v/anticipation/state_baseline")


def get_vlm_prompts() -> Dict[str, Any]:
    """Load VLM system/user prompt templates and role labels.

    Returns
    -------
    dict
        Keys: ``system_prompt``, ``user_prompt_template``,
        ``role_labels``, ``confidence``.
    """
    return load_prompt_config("vlm/state_extraction")
