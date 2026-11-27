"""
VideoPairContext — everything one (original, generated) pair scoring needs.

Wraps the two per-video cache directories with memoised tool loaders, the
temporal alignment spec, anticipated prompts and metric parameters, so axis
modules stay pure functions of the context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from evaluation.scoring import cache_io
from evaluation.scoring.alignment import AlignmentSpec, build_alignment


def _num_frames_hint(video_dir: Path) -> int:
    """Best-effort NATIVE frame count for a cached video (0 when unknown).

    run_tools step 2 records both ``num_frames`` (native, from
    CAP_PROP_FRAME_COUNT) and ``num_frames_sampled`` in the detector /
    tracker caches.  Every other tool's ``num_frames`` counts SAMPLED
    rows (one per ``frame_interval`` stride) — those must be scaled back
    up, otherwise ``build_alignment`` clips the pair window to a fraction
    of the video (~1/interval).
    """
    for tool in (
        "object_detector", "object_tracker",
        "clip_extractor", "spatial_relation",
    ):
        data = cache_io.load_tool_data(video_dir, tool)
        n = data.get("num_frames")
        if not (isinstance(n, (int, float)) and n > 0):
            continue
        if "num_frames_sampled" in data:
            return int(n)  # step-2 format: num_frames is native
        meta = cache_io.load_tool_metadata(video_dir, tool)
        try:
            interval = max(1, int(meta.get("frame_interval", 1)))
        except (TypeError, ValueError):
            interval = 1
        return int(n) * interval
    return 0


@dataclass
class VideoPairContext:
    """Loaded state for scoring one original/generated pair."""

    stem: str
    orig_dir: Path
    gen_dir: Path
    align: AlignmentSpec
    params: Dict[str, Any] = field(default_factory=dict)
    prompts: List[Dict[str, str]] = field(default_factory=list)
    setting: str = ""
    _orig_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _gen_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _orig_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _gen_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _clip: Dict[str, Optional[np.ndarray]] = field(default_factory=dict, repr=False)
    # Opt-in (agentic evaluator): repair caches whose frame keys are not native frame indices
    # (`scoring.cache_keys`). Off by default so the legacy scoring path reads caches verbatim.
    normalise_frame_keys: bool = False
    frame_keys_report: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    # Opt-in (agentic evaluator, §5a.1): the authoritative timelines of both sides, attached by
    # the Controller after it clipped `align` to the frames that really exist. Metrics never read
    # it — it is provenance for the report — but it records what the window was clipped to.
    timeline: Optional[Any] = None

    # -- memoised loaders ---------------------------------------------------

    def _normalised(self, side: str, tool: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Remap a freshly loaded cache onto native frame keys, recording what was done."""
        if not self.normalise_frame_keys or not isinstance(data, dict) or not data:
            return data
        from evaluation.scoring import cache_keys
        native = self.align.orig_num_frames if side == "orig" else self.align.gen_num_frames
        convention, scale = cache_keys.detect_convention(
            data, self.tool_interval(side, tool), int(native) if native else None,
        )
        self.frame_keys_report[f"{side}:{tool}"] = {"convention": convention, "scale": scale}
        if convention == cache_keys.CONVENTION_UNKNOWN:
            # mis-keyed evidence must not be scored as if it were measured
            return {"error": f"frame_keys_unrecognised: cannot map {tool} keys onto native frames"}
        return cache_keys.remap(data, convention, scale)

    def orig(self, tool: str) -> Dict[str, Any]:
        if tool not in self._orig_cache:
            self._orig_cache[tool] = self._normalised(
                "orig", tool, cache_io.load_tool_data(self.orig_dir, tool))
        return self._orig_cache[tool]

    def gen(self, tool: str) -> Dict[str, Any]:
        if tool not in self._gen_cache:
            self._gen_cache[tool] = self._normalised(
                "gen", tool, cache_io.load_tool_data(self.gen_dir, tool))
        return self._gen_cache[tool]

    def orig_meta(self, tool: str) -> Dict[str, Any]:
        if tool not in self._orig_meta:
            self._orig_meta[tool] = cache_io.load_tool_metadata(
                self.orig_dir, tool
            )
        return self._orig_meta[tool]

    def gen_meta(self, tool: str) -> Dict[str, Any]:
        if tool not in self._gen_meta:
            self._gen_meta[tool] = cache_io.load_tool_metadata(
                self.gen_dir, tool
            )
        return self._gen_meta[tool]

    def orig_clip(self) -> Optional[np.ndarray]:
        if "orig" not in self._clip:
            self._clip["orig"] = cache_io.load_clip_features(self.orig_dir)
        return self._clip["orig"]

    def gen_clip(self) -> Optional[np.ndarray]:
        if "gen" not in self._clip:
            self._clip["gen"] = cache_io.load_clip_features(self.gen_dir)
        return self._clip["gen"]

    def orig_vjepa2(self) -> Optional[np.ndarray]:
        if "orig_vjepa2" not in self._clip:
            self._clip["orig_vjepa2"] = cache_io.load_vjepa2_features(self.orig_dir)
        return self._clip["orig_vjepa2"]

    def gen_vjepa2(self) -> Optional[np.ndarray]:
        if "gen_vjepa2" not in self._clip:
            self._clip["gen_vjepa2"] = cache_io.load_vjepa2_features(self.gen_dir)
        return self._clip["gen_vjepa2"]

    def param(self, key: str, default: Any) -> Any:
        return self.params.get(key, default)

    # -- cache metadata helpers ---------------------------------------------

    _META_TOOLS = (
        "object_detector", "object_tracker", "clip_extractor",
        "spatial_relation", "point_tracker", "optical_flow_estimator",
    )

    def tool_interval(self, side: str, tool: str) -> int:
        """The frame_interval a tool cache was sampled at (default 1)."""
        meta = self.orig_meta(tool) if side == "orig" else self.gen_meta(tool)
        try:
            return max(1, int(meta.get("frame_interval", 1)))
        except (TypeError, ValueError):
            return 1

    def frame_interval_match(self) -> Optional[bool]:
        """Whether both sides used the same subsampling (None if unknown)."""
        seen = False
        for tool in self._META_TOOLS:
            o = self.orig_meta(tool).get("frame_interval")
            g = self.gen_meta(tool).get("frame_interval")
            if o is None or g is None:
                continue
            seen = True
            if int(o) != int(g):
                return False
        return True if seen else None

    def geometry(self, side: str) -> Optional[tuple]:
        """(width, height) of a video from cache metadata, if recorded."""
        metas = []
        for tool in self._META_TOOLS:
            metas.append(
                self.orig_meta(tool) if side == "orig" else self.gen_meta(tool)
            )
        if side == "gen":
            # The alignment sidecar may carry probed geometry (backfill).
            metas.append(cache_io.load_alignment_meta(self.gen_dir))
        for meta in metas:
            w, h = meta.get("width"), meta.get("height")
            if isinstance(w, (int, float)) and isinstance(h, (int, float)) \
                    and w > 0 and h > 0:
                return int(w), int(h)
        return None

    def image_diagonal(self, side: str = "gen") -> Optional[float]:
        """True image diagonal in pixels, when geometry is recorded."""
        geom = self.geometry(side)
        if geom is None:
            return None
        w, h = geom
        return float(np.hypot(w, h))

    def geometry_match(self) -> Optional[bool]:
        """Whether both sides share the same (width, height).

        None when either side's geometry is unrecorded.  A ``False`` here
        means every pixel-space paired comparison (bbox IoU, centroid
        distances, track/flow/keypoint differences, SSIM/LPIPS) is
        comparing coordinates from two different resolutions — conform
        the generated videos (scripts/conform_generated_videos.py) and
        re-extract before trusting those axes.
        """
        o, g = self.geometry("orig"), self.geometry("gen")
        if o is None or g is None:
            return None
        return o == g


def build_context(
    stem: str,
    orig_dir: Path,
    gen_dir: Path,
    seg_meta: Dict[str, Any],
    gen_fps: float,
    params: Optional[Dict[str, Any]] = None,
    prompts: Optional[List[Dict[str, str]]] = None,
    setting: str = "",
    align_meta: Optional[Dict[str, Any]] = None,
    window_skip_gen_frames: int = 0,
    window_skip_s: float = 0.0,
) -> VideoPairContext:
    """Assemble a scoring context, deriving the temporal alignment.

    ``align_meta`` defaults to the generated cache dir's ``alignment.json``
    (mirrored generation sidecar); pass an explicit dict to override —
    e.g. run_scoring's --comparison-mode fallback. ``window_skip_*``
    exclude the first generated frames after the PNR position from the
    compared window (see ``alignment.build_alignment``).
    """
    orig_n = _num_frames_hint(orig_dir)
    gen_n = _num_frames_hint(gen_dir)
    if align_meta is None:
        align_meta = cache_io.load_alignment_meta(gen_dir)
    align = build_alignment(
        seg_meta, orig_n, gen_n, gen_fps, align_meta,
        window_skip_gen_frames=window_skip_gen_frames,
        window_skip_s=window_skip_s,
    )
    return VideoPairContext(
        stem=stem,
        orig_dir=orig_dir,
        gen_dir=gen_dir,
        align=align,
        params=params or {},
        prompts=prompts or [],
        setting=setting,
    )
