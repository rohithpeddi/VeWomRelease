"""
VBenchMotionTool — temporal flickering, motion smoothness, dynamic degree.

CPU-only proxies computed from frames + existing caches (no new model):

- **temporal_flickering** — ``1 - normalised mean absolute pixel difference``
  between adjacent frames (less flicker → higher).
- **motion_smoothness** — ``1 - normalised mean trajectory jerk`` (2nd
  difference of CoTracker point tracks). Proxy for VBench's AMT metric.
- **dynamic_degree** — normalised MEMFOF global flow magnitude (more motion →
  higher), with an ``is_dynamic`` flag. Proxy for VBench's RAFT metric.

**No graceful degradation:** missing caches or unusable inputs raise.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools import vbench_common as vc

logger = logging.getLogger(__name__)

# Heuristic normalisation constants (documented proxies, not VBench-exact).
_FLICKER_SCALE = 255.0          # 8-bit pixel range
_JERK_FRACTION = 0.05           # jerk == 5% of image diagonal → smoothness 0
_DYNAMIC_THRESHOLD_PX = 6.0     # mean flow ≥ this is "fully dynamic"


class VBenchMotionTool(BaseTool):
    """Temporal flickering / motion smoothness / dynamic degree (proxies)."""

    def __init__(self, cache_dir=None):
        super().__init__(cache_dir=cache_dir)
        self.frame_interval = None  # None -> global frame-skip setting

    @property
    def name(self) -> str:
        return "vbench_motion"

    @property
    def description(self) -> str:
        return (
            "VBench-style temporal flickering, motion smoothness (track jerk), "
            "and dynamic degree (MEMFOF flow) scores in [0, 1]."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"frame_interval": {"type": "integer", "default": 1}},
        }

    @property
    def required_tools(self) -> List[str]:
        return ["point_tracker", "optical_flow_estimator"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        video_id = self._video_id(video_path)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval", self.frame_interval))

        frames = vc.load_frames(video_path, frame_interval)
        h, w = frames[0].shape[:2]
        diag = float(np.hypot(h, w))

        data: Dict[str, Any] = {
            "temporal_flickering": self._flicker(frames),
            "motion_smoothness": self._motion_smoothness(video_id, diag),
            "dynamic_degree": self._dynamic_degree(video_id),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "exact_vbench": False,
                "backbones": {"flicker": "pixel-diff", "smoothness": "cotracker-jerk",
                              "dynamic": "memfof"},
            },
        )

    # -- helpers ----------------------------------------------------------

    def _flicker(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        if len(frames) < 2:
            raise ValueError("temporal flickering requires at least 2 frames")
        gray = [f.mean(axis=2) if f.ndim == 3 else f.astype(np.float32) for f in frames]
        diffs = [
            float(np.mean(np.abs(gray[t].astype(np.float32) - gray[t - 1].astype(np.float32))))
            for t in range(1, len(gray))
        ]
        mean_diff = float(np.mean(diffs))
        score = 1.0 - np.clip(mean_diff / _FLICKER_SCALE, 0.0, 1.0)
        return {"score": float(score), "mean_abs_pixel_diff": mean_diff}

    def _motion_smoothness(self, video_id: str, diag: float) -> Dict[str, Any]:
        pt_data = self._load_upstream_cache("point_tracker", video_id)
        object_tracks = pt_data.get("object_tracks", {})
        if not object_tracks:
            raise ValueError(f"point_tracker cache for {video_id} has no object tracks")

        jerks: List[float] = []
        for label, obj in object_tracks.items():
            tracks = np.asarray(obj.get("tracks", []), dtype=np.float32)  # (T, N, 2)
            if tracks.ndim != 3 or tracks.shape[0] < 3:
                continue
            second_diff = tracks[2:] - 2.0 * tracks[1:-1] + tracks[:-2]
            mags = np.linalg.norm(second_diff, axis=2)  # (T-2, N)
            if mags.size:
                jerks.append(float(np.mean(mags)))
        if not jerks:
            raise ValueError(
                f"point tracks for {video_id} are too short (<3 frames) for jerk "
                f"computation."
            )
        mean_jerk = float(np.mean(jerks))
        norm = mean_jerk / (_JERK_FRACTION * diag)
        score = 1.0 - float(np.clip(norm, 0.0, 1.0))
        return {"score": score, "mean_jerk_px": mean_jerk}

    def _dynamic_degree(self, video_id: str) -> Dict[str, Any]:
        flow_data = self._load_upstream_cache("optical_flow_estimator", video_id)
        stats = flow_data.get("global_flow_stats", {})
        mean_mag = stats.get("mean_magnitude")
        if mean_mag is None:
            raise ValueError(
                f"optical_flow_estimator cache for {video_id} has no "
                f"global_flow_stats.mean_magnitude."
            )
        score = float(np.clip(mean_mag / _DYNAMIC_THRESHOLD_PX, 0.0, 1.0))
        return {
            "score": score,
            "mean_flow_magnitude_px": float(mean_mag),
            "is_dynamic": bool(mean_mag >= _DYNAMIC_THRESHOLD_PX),
        }
