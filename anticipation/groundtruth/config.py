"""
Ground-truth generation configuration.

Typed accessor over the ``scripts.groundtruth`` block of the active config
(see ``configs/anticipation/groundtruth_utd.yaml``). Mirrors the design of
:mod:`anticipation.config` so no path is hardcoded in pipeline code.

Usage::

    from configs import set_config_path
    from anticipation.groundtruth.config import GroundTruthConfig

    set_config_path("configs/anticipation/groundtruth_utd.yaml")
    cfg = GroundTruthConfig.load()
    cfg.models                 # list[str] of OpenRouter model ids
    cfg.segments_root("oops")  # Path to full segment videos
    cfg.output_root()          # Path
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs import get_output_dir, load_base_config

from anticipation.groundtruth.openrouter_client import OpenRouterConfig

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0", ""):
            return False
    return default


@dataclass
class GTFrameConfig:
    """Post-PNR frame sampling for ground-truth annotation.

    The post-PNR window is annotated at ``fps`` (default 3.0 → one every 1/3 s)
    over the FULL window. To respect API image limits, those frames are
    processed in chunks of at most ``max_images_per_call`` (a separate call per
    chunk), each preceded by ``context_frames`` sparse pre-PNR frames. A
    one-off EVENT pass sees ``event_frames`` frames spanning the whole window.
    """

    fps: float = 3.0
    max_edge: int = 512
    context_frames: int = 4          # sparse pre-PNR frames per call (0 disables)
    event_frames: int = 12           # frames spanning the whole window for the event pass
    # Post-PNR frames per chunked frame-pass call.  Each frame costs
    # ~200-350 OUTPUT tokens (multi-interaction list + grounded scene graph),
    # so keep chunk_size × ~300 well under provider.max_tokens or completions
    # get truncated (finish_reason=length) and the chunk has to be split.
    max_images_per_call: int = 16
    max_post_pnr_frames: Optional[int] = None  # cap total post-PNR frames in the no-spec fallback (None = full window)
    jpeg_quality: int = 90
    image_detail: str = "high"       # OpenRouter image_url detail: low|high|auto

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GTFrameConfig":
        d = d or {}
        mpp = d.get("max_post_pnr_frames")
        return cls(
            fps=float(d.get("fps", 3.0)),
            max_edge=int(d.get("max_edge", 512)),
            context_frames=int(d.get("context_frames", 4)),
            event_frames=int(d.get("event_frames", 12)),
            max_images_per_call=int(d.get("max_images_per_call", 16)),
            max_post_pnr_frames=(None if mpp is None else int(mpp)),
            jpeg_quality=int(d.get("jpeg_quality", 90)),
            image_detail=str(d.get("image_detail", "high")),
        )


@dataclass
class GTHorizonConfig:
    """How far past the PNR the ground-truth window extends.

    ``source``:
      * ``video_end``     — PNR → end of the full segment video (default; the
                            complete post-PNR content that actually exists).
      * ``annotation_end``— PNR → annotation ``end`` (falls back to video end
                            when ``end`` is -1/unknown).
      * ``fixed``         — PNR → PNR + ``fixed_horizon_sec``.
    ``max_horizon_sec`` clamps the window regardless of source; ``null``
    (the default) means NO clamp — matching the anticipation side, whose
    timestamp spec covers the full post-PNR window.  A GT-only clamp would
    silently produce fewer frames than the predictors' K.
    """

    source: str = "video_end"
    fixed_horizon_sec: float = 3.0
    default_horizon_sec: float = 3.0   # used when video end can't be read
    max_horizon_sec: Optional[float] = None   # None → full window (no clamp)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GTHorizonConfig":
        d = d or {}
        mh = d.get("max_horizon_sec")
        return cls(
            source=str(d.get("source", "video_end")),
            fixed_horizon_sec=float(d.get("fixed_horizon_sec", 3.0)),
            default_horizon_sec=float(d.get("default_horizon_sec", 3.0)),
            max_horizon_sec=(None if mh is None else float(mh)),
        )


@dataclass
class GTTimestampsConfig:
    """Where the shared timestamp spec lives, and whether GT should use it."""

    spec_dir: Optional[str] = None
    use: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GTTimestampsConfig":
        d = d or {}
        return cls(
            spec_dir=d.get("spec_dir"),
            use=_coerce_bool(d.get("use", True), default=True),
        )


@dataclass
class GroundTruthConfig:
    """Resolved configuration for the ground-truth generation pipeline."""

    datasets: List[str]
    tasks: List[str]
    models: List[str]
    provider: OpenRouterConfig
    frames: GTFrameConfig
    horizon: GTHorizonConfig
    timestamps: GTTimestampsConfig
    skip_existing: bool
    max_segments: Optional[int]
    shard: Optional[str]
    dry_run: bool
    _paths: Dict[str, Any]

    @classmethod
    def load(cls) -> "GroundTruthConfig":
        base = load_base_config()
        block = base.get("scripts", {}).get("groundtruth", {})
        if not block:
            raise KeyError(
                "No 'scripts.groundtruth' block in the active config. "
                "Pass --config configs/anticipation/groundtruth_utd.yaml "
                "(or a child of it)."
            )
        provider = block.get("provider", {}) or {}
        return cls(
            datasets=list(block.get("datasets", [])),
            tasks=list(block.get("tasks", ["event", "interaction", "scene_graph"])),
            models=list(provider.get("models", [])),
            provider=OpenRouterConfig.from_dict(provider),
            frames=GTFrameConfig.from_dict(block.get("frames", {})),
            horizon=GTHorizonConfig.from_dict(block.get("horizon", {})),
            timestamps=GTTimestampsConfig.from_dict(block.get("timestamps", {})),
            skip_existing=_coerce_bool(block.get("skip_existing", True), default=True),
            max_segments=block.get("max_segments"),
            shard=block.get("shard"),
            dry_run=_coerce_bool(block.get("dry_run", False)),
            _paths=dict(block.get("paths", {}) or {}),
        )

    # ── Path accessors ───────────────────────────────────────────────
    def segments_root(self, dataset: str) -> Path:
        """Directory of **full** segment videos (post-PNR content included)."""
        sr = self._paths.get("segments_root")
        if sr is None:
            raise KeyError(
                "No segments_root configured "
                "(scripts.groundtruth.paths.segments_root)."
            )
        if isinstance(sr, dict):
            if dataset not in sr:
                raise KeyError(
                    f"No segments_root for dataset '{dataset}' "
                    f"(scripts.groundtruth.paths.segments_root)."
                )
            return _resolve_path(sr[dataset])
        return _resolve_path(sr)

    def pnr_annotations(self, dataset: str) -> Path:
        ann = self._paths.get("pnr_annotations", {}) or {}
        if dataset not in ann:
            raise KeyError(
                f"No pnr_annotations path for dataset '{dataset}' "
                f"(scripts.groundtruth.paths.pnr_annotations)."
            )
        return _resolve_path(ann[dataset])

    def output_root(self) -> Path:
        explicit = self._paths.get("output_dir")
        if explicit:
            return _resolve_path(explicit)
        return get_output_dir() / "groundtruth"

    def timestamp_spec_dir(self) -> Optional[Path]:
        """Directory of the shared timestamp-spec JSONs, or ``None``.

        Uses ``timestamps.spec_dir`` when set. Point this at the same directory
        the anticipation config writes (``build_timestamp_spec.py``) so the
        ground truth is annotated at the identical timestamps.
        """
        if self.timestamps.spec_dir:
            return _resolve_path(self.timestamps.spec_dir)
        return None

    def shard_tuple(self) -> Optional[tuple]:
        if not self.shard:
            return None
        sid, total = str(self.shard).split("/")
        return int(sid), int(total)
