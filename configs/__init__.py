"""
Configuration loader for VideoWorldModelsOOD.

Automatically selects the right config file based on the active environment:

1. ``VEWOM_ENV`` environment variable — ``"generation"`` or ``"evaluation"``
2. Active conda environment name — ``vewom_gen`` → generation, ``vewom_eval`` → evaluation

Config files:
- ``configs/generation/generation.yaml`` — generation models only (model_dir, output_dir, device)
- ``configs/evaluation/evaluation.yaml`` — evaluation pipeline (cache_dir, orchestrator, datasets, …)

Usage::

    from configs import get_model_dir, resolve_model_path, load_model_config

    # Get the root model directory
    model_dir = get_model_dir()          # Path("./models")

    # Resolve the full local path for a specific model
    path = resolve_model_path("cogview4")  # "./models/CogView4-6B"

    # Load a model's full YAML config
    cfg = load_model_config("qwen36")
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_CONFIGS_DIR = Path(__file__).resolve().parent
_BASE_CONFIG: Optional[Dict[str, Any]] = None
_EXPLICIT_CONFIG_PATH: Optional[Path] = None

# Map conda env names → config file stems
_CONDA_ENV_MAP = {
    "vewom_gen": "generation",
    "vewom_eval": "evaluation",
    "vewom_cosmos": "generation",
}


def _detect_config_name() -> str:
    """Detect which config file to load.

    Priority:
        1. ``VEWOM_ENV`` environment variable (``"generation"`` or ``"evaluation"``)
        2. Active conda environment name (``vewom_gen`` → generation, ``vewom_eval`` → evaluation)
        3. Default to ``"generation"``

    Raises
    ------
    FileNotFoundError
        If the resolved config file does not exist.
    """
    # 1. Explicit env var
    env = os.environ.get("VEWOM_ENV", "").strip().lower()
    if env in ("generation", "evaluation"):
        return env

    # 2. Conda environment name
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "")
    if conda_env in _CONDA_ENV_MAP:
        return _CONDA_ENV_MAP[conda_env]

    # 3. Default to generation (most common standalone usage)
    return "generation"


def set_config_path(path: str) -> None:
    """Override auto-detected config with an explicit file path.

    Call this **before** any other config access (e.g. from a CLI
    ``--config`` handler).  Accepts absolute paths or paths relative
    to the project root (e.g. ``configs/evaluation/evaluation_utd.yaml``).

    Parameters
    ----------
    path : str
        Path to a YAML config file.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    global _EXPLICIT_CONFIG_PATH, _BASE_CONFIG
    p = Path(path)
    if not p.is_absolute():
        # Resolve relative to the project root (parent of configs/)
        p = _CONFIGS_DIR.parent / p
    if not p.exists():
        raise FileNotFoundError(f"Specified config file not found: {p}")
    _EXPLICIT_CONFIG_PATH = p
    # Reset cached config so next access loads the new file
    _BASE_CONFIG = None


def _resolve_config_path() -> Path:
    """Return the path to the active config file.

    Priority:
        0. Explicit path set via :func:`set_config_path` (``--config`` CLI flag)
        1. ``VEWOM_ENV`` env var / conda env → auto-detected name
    """
    if _EXPLICIT_CONFIG_PATH is not None:
        return _EXPLICIT_CONFIG_PATH

    name = _detect_config_name()
    path = _CONFIGS_DIR / name / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Expected one of:\n"
            f"  configs/generation/generation.yaml  (for vewom_gen env)\n"
            f"  configs/evaluation/evaluation_utd.yaml  (--config configs/evaluation/evaluation_utd.yaml)\n"
            f"  configs/evaluation/evaluation_pragya.yaml  (--config configs/evaluation/evaluation_pragya.yaml)\n\n"
            f"Detection used: VEWOM_ENV={os.environ.get('VEWOM_ENV', '<not set>')}, "
            f"CONDA_DEFAULT_ENV={os.environ.get('CONDA_DEFAULT_ENV', '<not set>')}\n\n"
            f"Fix: pass --config <path>, set VEWOM_ENV=generation, "
            f"or activate the correct conda environment."
        )
    return path


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively deep-merge *override* into *base* (non-destructive).

    - Dict values are merged recursively.
    - All other types (lists, scalars, None) in *override* replace the
      base value entirely.

    Returns a new dict; neither input is mutated.
    """
    merged = dict(base)
    for key, val in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(val, dict)
        ):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Public alias of :func:`_deep_merge` for cross-module config merging."""
    return _deep_merge(base, override)


def _load_yaml_with_parents(config_path: Path) -> Dict[str, Any]:
    """Load a YAML config and recursively resolve its ``_parent`` chain.

    Each parent is loaded first, then the child's keys are deep-merged
    on top.  Supports arbitrary depth (grandparent → parent → child).

    Parameters
    ----------
    config_path : Path
        Absolute path to the YAML config file.

    Returns
    -------
    dict
        Fully merged configuration.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        child_cfg = yaml.safe_load(f) or {}

    parent_ref = child_cfg.pop("_parent", None)
    if parent_ref:
        parent_path = Path(parent_ref)
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        if not parent_path.exists():
            raise FileNotFoundError(
                f"Parent config not found: {parent_path}\n"
                f"Referenced by _parent in: {config_path}"
            )
        # Recurse: parent may have its own _parent
        parent_cfg = _load_yaml_with_parents(parent_path)
        return _deep_merge(parent_cfg, child_cfg)

    return child_cfg


def load_base_config() -> Dict[str, Any]:
    """Load and cache the active configuration.

    Selects ``generation.yaml`` or ``evaluation.yaml``
    based on the environment (see :func:`_detect_config_name`).

    Supports multi-level inheritance via the ``_parent`` key:
    if the loaded YAML contains ``_parent: "parent_file.yaml"``,
    the parent is loaded first (recursively) and the child's keys
    are deep-merged on top.  The ``_parent`` key itself is removed
    from the result.
    """
def update_config_segments_root(cfg: Dict[str, Any]) -> None:
    """Dynamically partition dataset segments_root as {setting}/{model}.

    Closed-source generated videos live at:
      <root>/ClosedVideoExtend/{generation_setting}/{generation_model}/{dataset}/

    E.g., transforms:
      /path/to/VideoWorldOOD/ClosedVideoExtend/OOPS
    into:
      /path/to/VideoWorldOOD/ClosedVideoExtend/detection/wan2.7/OOPS

    Idempotent: any setting/model components already present in the path are
    stripped and replaced by the currently configured values, so the function
    can safely be re-applied after CLI overrides.
    """
    gen_model = cfg.get("generation_model")
    gen_setting = cfg.get("generation_setting")
    if not gen_model or not gen_setting or "datasets" not in cfg:
        return

    known_models = {"wan", "wan2.7", "pixverse"}
    known_settings = {"zero_shot", "detection", "textual_anticipation", "anticipation", "static"}
    for ds_name, ds_cfg in cfg["datasets"].items():
        if isinstance(ds_cfg, dict) and "segments_root" in ds_cfg:
            parts = [
                p for p in Path(ds_cfg["segments_root"]).parts
                if p not in known_models and p not in known_settings
            ]
            # Insert {setting}/{model} before the last element (dataset name)
            if len(parts) >= 2:
                parts[-1:-1] = [gen_setting, gen_model]
                ds_cfg["segments_root"] = str(Path(*parts))


def load_base_config() -> Dict[str, Any]:
    """Load the base configuration dictionary.

    Loads the config file resolved by ``_resolve_config_path()``, resolving
    any nested parent references.  The result is cached in-place; subsequent
    calls return the same mutable dictionary so overrides in one tool carry
    from the result.
    """
    global _BASE_CONFIG
    if _BASE_CONFIG is None:
        config_path = _resolve_config_path()
        _BASE_CONFIG = _load_yaml_with_parents(config_path)
        _BASE_CONFIG["_config_source"] = config_path.stem
        update_config_segments_root(_BASE_CONFIG)
    return _BASE_CONFIG


def get_active_config_name() -> str:
    """Return the name of the active config file (e.g. ``'generation'``).

    Useful for debugging which config was loaded.
    """
    cfg = load_base_config()
    return cfg.get("_config_source", "unknown")


def get_model_dir() -> Path:
    """Return the root model directory as a Path.

    Reads ``model_dir`` from the active config.  Expands ``~`` if present.
    """
    cfg = load_base_config()
    return Path(cfg["model_dir"]).expanduser()


def get_output_dir() -> Path:
    """Return the default output directory as a Path."""
    cfg = load_base_config()
    return Path(cfg.get("output_dir", "./outputs")).expanduser()


def get_cache_dir() -> Path:
    """Return the evaluation cache directory as a Path."""
    cfg = load_base_config()
    base_cache = Path(cfg.get("cache_dir", "~/.cache/video_eval")).expanduser()

    # Dynamically partition closed-source evaluations under generation_setting/generation_model
    # (cache_dir/{setting}/{model}/{dataset} — mirrors ClosedVideoExtend/{setting}/{model}/{dataset})
    gen_model = cfg.get("generation_model")
    gen_setting = cfg.get("generation_setting")
    if gen_model and gen_setting:
        return base_cache / gen_setting / gen_model
    return base_cache


def get_parallel_config() -> Dict[str, Any]:
    """Return multi-GPU parallelization settings from ``perception.yaml``.

    Returns
    -------
    dict
        Keys: ``enabled`` (bool), ``num_gpus`` (int, -1 = all),
        ``log_file`` (bool), ``log_level`` (str),
        ``step_overrides`` (dict of step_key → config).
    """
    perception_cfg = load_model_config("perception")
    parallel = perception_cfg.get("parallel", {})
    return {
        "enabled": parallel.get("enabled", False),
        "num_gpus": parallel.get("num_gpus", -1),
        "log_file": parallel.get("log_file", True),
        "log_level": parallel.get("log_level", "DEBUG"),
        "step_overrides": parallel.get("step_overrides", {}),
    }


def get_orchestrator_config() -> Dict[str, Any]:
    """Return orchestrator LLM settings from the active config.

    Returns
    -------
    dict
        Keys: ``model`` (str), ``enable_thinking`` (bool),
        ``max_new_tokens`` (int), ``preset`` (str).
    """
    cfg = load_base_config()
    orch = cfg.get("orchestrator", {})
    return {
        "model": orch.get("model", "qwen36"),
        "enable_thinking": orch.get("enable_thinking", True),
        "max_new_tokens": orch.get("max_new_tokens", 2048),
        "preset": orch.get("preset", "thinking"),
    }


def get_device() -> str:
    """Return the default device string (e.g. ``'cuda'``)."""
    cfg = load_base_config()
    return cfg.get("device", "cuda")


def get_torch_dtype_str() -> str:
    """Return the default torch dtype as a string (e.g. ``'bfloat16'``)."""
    cfg = load_base_config()
    return cfg.get("torch_dtype", "bfloat16")


def load_model_config(model_name: str) -> Dict[str, Any]:
    """Load a per-model YAML config from ``configs/all_models/<model_name>.yaml``.

    Parameters
    ----------
    model_name : str
        Config file stem, e.g. ``"cogview4"``, ``"qwen36"``, ``"ltx23"``.

    Returns
    -------
    dict
        Parsed YAML contents.
    """
    config_path = _CONFIGS_DIR / "all_models" / f"{model_name}.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_model_path(model_name: str) -> str:
    """Resolve the full local filesystem path for a model.

    Combines ``model_dir`` from the active config with the ``local_dir``
    field from the per-model YAML config.  When ``local_dir`` is not set,
    falls back to the model **key** (*model_name*) itself, matching the
    on-disk folder convention used by the download scripts in ``setup/``
    (weights live at ``<model_dir>/<key>``).

    Parameters
    ----------
    model_name : str
        Config file stem, e.g. ``"cogview4"``, ``"qwen36"``.

    Returns
    -------
    str
        Absolute-ish path like ``"./models/CogView4-6B"``.
    """
    model_dir = get_model_dir()
    model_cfg = load_model_config(model_name)

    # Prefer explicit local_dir; fall back to the model key (folder == key).
    local_dir = model_cfg.get("local_dir", model_name)
    return str(model_dir / local_dir)


def validate_model_path(path: str) -> str:
    """Verify that a local model directory exists, raising if not.

    Call this before passing a path to ``from_pretrained()`` to ensure
    we never silently fall back to downloading from HuggingFace.

    Parameters
    ----------
    path : str
        Filesystem path to the model directory (as returned by
        :func:`resolve_model_path`).

    Returns
    -------
    str
        The same *path*, unchanged (for convenient chaining).

    Raises
    ------
    FileNotFoundError
        If *path* does not exist on the local filesystem.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model weights not found at: {p}\n"
            f"Download them first with:\n"
            f"  bash setup/download_models.sh             (generation models)\n"
            f"  bash setup/download_perception_models.sh  (perception models)\n"
            f"Or set a different model_dir in configs/generation.yaml or configs/evaluation.yaml."
        )
    return path
