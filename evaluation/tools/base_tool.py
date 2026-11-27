"""
BaseTool — abstract interface for all perception tools.

Every tool extracts structured facts from a video and caches results
to ``<cache_dir>/<video_id>/<tool_name>_<param_hash>.json``.

Cache location (in priority order):
1. ``cache_dir`` passed to the tool constructor
2. ``VIDEO_EVAL_CACHE_DIR`` environment variable
3. ``~/.cache/video_eval`` (default)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _default_cache_dir() -> Path:
    """Resolve the default cache directory.

    Checks ``VIDEO_EVAL_CACHE_DIR`` env var first, then falls back to
    ``~/.cache/video_eval``.
    """
    env = os.environ.get("VIDEO_EVAL_CACHE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "video_eval"


@dataclass
class ToolResult:
    """Standardised output from any tool.

    Attributes:
        tool_name: Identifier of the tool that produced this result.
        video_id:  Unique identifier for the source video.
        data:      Structured output (must be JSON-serialisable).
        metadata:  Auxiliary info (model version, confidence, timing, etc.).
    """

    tool_name: str
    video_id: str
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        logger.debug("Cached %s → %s", self.tool_name, path)

    @classmethod
    def from_json(cls, path: Path) -> "ToolResult":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


class BaseTool(ABC):
    """Abstract base for all perception tools.

    Subclasses must implement :pyattr:`name`, :pyattr:`description`,
    :pyattr:`parameters_schema`, and :pymeth:`_execute`.

    The public :pymeth:`run` method handles cache lookup / write so that
    each tool only processes a video once per parameter set.
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or _default_cache_dir()

    # ------------------------------------------------------------------
    # Abstract properties — filled by every concrete tool
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier (used in Qwen prompts and cache filenames)."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Natural-language description for the LLM tool manifest."""
        ...

    @property
    @abstractmethod
    def parameters_schema(self) -> Dict[str, Any]:
        """JSON Schema describing the tool's keyword-argument inputs."""
        ...

    @property
    def required_tools(self) -> List[str]:
        """Other tools whose output this tool depends on (for chaining)."""
        return []

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------
    @abstractmethod
    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run the perception model on *video_path*.

        This is where the actual model inference happens.
        Implementations should **not** worry about caching — that is
        handled by :pymeth:`run`.

        .. note::
            Placeholder implementations should call
            ``self._placeholder_warning()`` and return structured empty
            data. Replace the placeholder body with real model inference.
        """
        ...

    def run(self, video_path: str, use_cache: bool = True, **kwargs) -> ToolResult:
        """Public entry point — execute with caching.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        use_cache : bool
            If *True* (default), return a previously cached result when
            available instead of re-running the model.
        **kwargs
            Forwarded to :pymeth:`_execute`.
        """
        video_id = self._video_id(video_path)
        cache_path = self._get_cache_path(video_id, **kwargs)

        if use_cache and cache_path.exists():
            # Validate the cached file is non-empty and parseable
            try:
                if cache_path.stat().st_size > 0:
                    cached = ToolResult.from_json(cache_path)
                    if isinstance(cached.data, dict) and len(cached.data) > 0:
                        logger.info("Cache hit: %s / %s", self.name, cache_path.name)
                        return cached
                    logger.warning(
                        "Cached file has empty data, re-running: %s / %s",
                        self.name, cache_path.name,
                    )
                else:
                    logger.warning(
                        "Cached file is 0 bytes, re-running: %s / %s",
                        self.name, cache_path.name,
                    )
            except (json.JSONDecodeError, OSError, KeyError, TypeError) as e:
                logger.warning(
                    "Cached file is corrupt (%s), re-running: %s / %s",
                    e, self.name, cache_path.name,
                )

        logger.info("Running tool '%s' on %s …", self.name, video_path)
        result = self._execute(video_path, **kwargs)

        # Guard: do not persist empty results — they block re-processing
        if not isinstance(result.data, dict) or len(result.data) == 0:
            logger.warning(
                "Tool '%s' returned empty data for %s — "
                "NOT caching so the step can retry on next run.",
                self.name, video_path,
            )
            return result

        # Persist to cache
        result.to_json(cache_path)
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_cache_path(self, video_id: str, **kwargs) -> Path:
        """Return the cache path, incorporating parameter hash.

        Different parameter sets (target_objects, operation, etc.)
        produce different cache files so that stale results are never
        returned.
        """
        param_hash = self._param_hash(kwargs)
        filename = f"{self.name}_{param_hash}.json" if param_hash else f"{self.name}.json"
        return self.cache_dir / video_id / filename

    @staticmethod
    def _param_hash(kwargs: Dict[str, Any]) -> str:
        """Compute a short hash of keyword arguments.

        Returns an empty string if kwargs is empty (no parameters).
        """
        if not kwargs:
            return ""
        # Sort keys for determinism, serialize, hash
        canonical = json.dumps(kwargs, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:10]

    @staticmethod
    def _video_id(video_path: str) -> str:
        """Derive a stable, filesystem-safe identifier from *video_path*."""
        p = Path(video_path)
        stem = p.stem  # e.g. "clip_042"
        # Short hash of full path to avoid collisions across directories
        h = hashlib.md5(str(p.resolve()).encode()).hexdigest()[:8]
        suffix = os.environ.get("VIDEO_EVAL_ID_SUFFIX", "")
        return f"{stem}_{h}{suffix}"

    def _placeholder_warning(self) -> None:
        """Log a warning that this tool is returning placeholder data.

        Call this from ``_execute()`` in tools that have not yet been
        connected to a real perception model.
        """
        logger.warning(
            "Tool '%s' is returning PLACEHOLDER data. "
            "Connect a real perception model in _execute() for actual results.",
            self.name,
        )

    # ------------------------------------------------------------------
    # Manifest (used by the orchestrator to build the LLM prompt)
    # ------------------------------------------------------------------
    def _load_upstream_cache(
        self, tool_name: str, video_id: str,
    ) -> Dict[str, Any]:
        """Load cached results from an upstream tool.

        Resolution order:
        1. Exact match ``{tool_name}.json`` (no parameter hash).
        2. Parameterised files ``{tool_name}_*.json``, newest first.

        Returns the ``data`` dict from the :class:`ToolResult` wrapper.

        Raises
        ------
        FileNotFoundError
            If no cached results are found for the given tool and video.
        """
        import glob

        base = self.cache_dir / video_id

        # 1. Prefer exact (un-parameterised) cache
        exact = base / f"{tool_name}.json"
        if exact.exists():
            with open(exact, "r", encoding="utf-8") as f:
                data = json.load(f).get("data")
                if data is None:
                    raise ValueError(
                        f"Cache file {exact} exists but contains no 'data' key."
                    )
                return data

        # 2. Fall back to parameterised caches, newest first
        pattern = str(base / f"{tool_name}_*.json")
        files = sorted(
            glob.glob(pattern),
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        if files:
            with open(files[0], "r", encoding="utf-8") as f:
                data = json.load(f).get("data")
                if data is None:
                    raise ValueError(
                        f"Cache file {files[0]} exists but contains no 'data' key."
                    )
                return data

        raise FileNotFoundError(
            f"No cached results found for tool '{tool_name}' / video '{video_id}' "
            f"in {base}. Run the upstream tool first."
        )

    def manifest_entry(self) -> Dict[str, Any]:
        """Return a JSON-serialisable description for the tool registry."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
            "depends_on": self.required_tools,
        }
