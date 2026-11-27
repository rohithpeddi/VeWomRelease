"""
API model registry for the API-based anticipation pipelines.

Thin, typed accessor over the ``scripts.anticipation.api_models`` block of
the active benchmark config (see ``configs/anticipation/api_base.yaml``).
Each entry describes one cloud-hosted MLLM behind an OpenAI-compatible
chat-completions endpoint (DashScope, Moonshot, OpenRouter, ...):

.. code-block:: yaml

    scripts:
      anticipation:
        api_models:
          _defaults:                 # merged under every model entry
            timeout_sec: 300
            max_concurrent_requests: 4
          qwen3_vl_plus:
            base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
            api_key_env: "DASHSCOPE_API_KEY"
            model: "qwen3-vl-plus"

The **key** (``qwen3_vl_plus``) is what appears in ``vlm_models``, in the
output directory tree and in ``GlobalPrediction.vlm_model``; the ``model``
field is the provider's slug sent over the wire.  API keys are read from
the environment (``api_key_env``) — never from the config file.

Usage::

    from anticipation.api_based.api_config import APIModelRegistry

    registry = APIModelRegistry.load()   # after configs.set_config_path(...)
    spec = registry.spec("qwen3_vl_plus")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs import deep_merge, load_base_config

logger = logging.getLogger(__name__)


def compressed_tool_cache_root(cfg: Any) -> Optional[Path]:
    """``paths.compressed_tool_cache_root`` from the active config, or None.

    Root of the **persistent compressed tool cache**
    (``VideoWorldOODContextCompressedCache``): per-segment directories of
    ``<tool>.txt`` files built once by
    ``scripts/create_compressed_tool_cache.py``.  When set, the API driver
    auto-loads it into each segment's ``tool_evidence`` slot — no runtime
    compression.  *cfg* is an ``AnticipationConfig``.
    """
    from anticipation.config import _resolve_path
    p = (cfg._paths or {}).get("compressed_tool_cache_root")
    return _resolve_path(p) if p else None

#: Registry key holding shared defaults, merged under every model entry.
_DEFAULTS_KEY = "_defaults"


@dataclass
class APIModelSpec:
    """Provider + sampling settings for one API-hosted model."""

    key: str                       # registry key == output/cache folder name
    base_url: str                  # OpenAI-compatible /v1 endpoint root
    api_key_env: str               # env var holding the API key
    model: str                     # provider-side model slug
    # ── Generation ────────────────────────────────────────────────────
    # None → inherit scripts.anticipation.max_new_tokens (like local VLMs).
    max_tokens: Optional[int] = None
    temperature: float = 0.2
    top_p: float = 0.95
    # ── Transport / retries ───────────────────────────────────────────
    timeout_sec: float = 300.0
    max_retries: int = 5
    retry_base_delay_sec: float = 3.0
    #: In-flight request cap per model (provider rate-limit guard) when the
    #: driver runs segments concurrently.
    max_concurrent_requests: int = 4
    # ── Multimodal encoding ───────────────────────────────────────────
    image_detail: str = "high"
    jpeg_quality: int = 90
    #: Image blocks before the text block in each message.  The frames are
    #: identical across a segment's K rollout calls while the text tail
    #: changes, so images-first maximizes the provider prompt-cache prefix.
    images_first: bool = True
    # ── Body extras ───────────────────────────────────────────────────
    # Keep False: several pipeline calls (critique/reflect, frame-batch
    # summaries) request FREE TEXT, and forcing a JSON response_format on
    # them breaks the prompt contract.  JSON extraction is handled by the
    # tolerant parse_json_from_response instead.
    response_format_json: bool = False
    extra_body: Dict[str, Any] = field(default_factory=dict)
    referer: str = "https://github.com/VideoWorldModelsOOD"
    app_title: str = "VideoWorldOOD-Anticipation"

    @staticmethod
    def _opt_int(v: Any) -> Optional[int]:
        return None if v is None else int(v)

    @classmethod
    def from_dict(cls, key: str, d: Dict[str, Any]) -> "APIModelSpec":
        d = d or {}
        missing = [k for k in ("base_url", "api_key_env", "model") if not d.get(k)]
        if missing:
            raise KeyError(
                f"api_models entry '{key}' is missing required field(s) "
                f"{missing}. Each entry needs base_url, api_key_env and model "
                f"(see configs/anticipation/api_base.yaml)."
            )
        return cls(
            key=key,
            base_url=str(d["base_url"]).rstrip("/"),
            api_key_env=str(d["api_key_env"]),
            model=str(d["model"]),
            max_tokens=cls._opt_int(d.get("max_tokens")),
            temperature=float(d.get("temperature", 0.2)),
            top_p=float(d.get("top_p", 0.95)),
            timeout_sec=float(d.get("timeout_sec", 300.0)),
            max_retries=int(d.get("max_retries", 5)),
            retry_base_delay_sec=float(d.get("retry_base_delay_sec", 3.0)),
            max_concurrent_requests=max(1, int(d.get("max_concurrent_requests", 4))),
            image_detail=str(d.get("image_detail", "high")),
            jpeg_quality=int(d.get("jpeg_quality", 90)),
            images_first=bool(d.get("images_first", True)),
            response_format_json=bool(d.get("response_format_json", False)),
            extra_body=dict(d.get("extra_body", {}) or {}),
            referer=str(d.get("referer", "https://github.com/VideoWorldModelsOOD")),
            app_title=str(d.get("app_title", "VideoWorldOOD-Anticipation")),
        )


class APIModelRegistry:
    """All configured API models, keyed by registry key."""

    def __init__(self, specs: Dict[str, APIModelSpec]):
        self._specs = specs

    @classmethod
    def load(cls) -> "APIModelRegistry":
        """Load from the active config's ``scripts.anticipation.api_models``."""
        base = load_base_config()
        block = base.get("scripts", {}).get("anticipation", {}).get("api_models", {})
        if not block:
            raise KeyError(
                "No 'scripts.anticipation.api_models' block in the active "
                "config. Pass --config configs/anticipation/config_api_utd.yaml "
                "(or a child of configs/anticipation/api_base.yaml)."
            )
        defaults = block.get(_DEFAULTS_KEY, {}) or {}
        specs: Dict[str, APIModelSpec] = {}
        for key, entry in block.items():
            if key == _DEFAULTS_KEY:
                continue
            merged = deep_merge(defaults, entry or {})
            specs[key] = APIModelSpec.from_dict(key, merged)
        logger.debug("APIModelRegistry: %d model(s): %s",
                     len(specs), sorted(specs))
        return cls(specs)

    def keys(self) -> List[str]:
        return sorted(self._specs)

    def spec(self, key: str) -> APIModelSpec:
        if key not in self._specs:
            raise KeyError(
                f"Model '{key}' is not in scripts.anticipation.api_models. "
                f"Configured API models: {self.keys()}. Local (vLLM) models "
                f"cannot be run through the API driver — use "
                f"scripts/run_early_detection.py / run_anticipation.py for those."
            )
        return self._specs[key]
