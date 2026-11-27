"""
VBenchQualityTool — imaging quality (MUSIQ) and aesthetic quality (LAION).

- **imaging_quality** — mean per-frame MUSIQ score, normalised to [0, 1].
- **aesthetic_quality** — mean per-frame LAION aesthetic score (1–10) / 10.

**No graceful degradation:** both backends are required; a missing backend or
any scoring error raises.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools import vbench_common as vc

logger = logging.getLogger(__name__)


class VBenchQualityTool(BaseTool):
    """Imaging quality (MUSIQ) + aesthetic quality (LAION) in [0, 1]."""

    def __init__(self, cache_dir=None, musiq_backend: Any = None,
                 aesthetic_backend: Any = None):
        super().__init__(cache_dir=cache_dir)
        self.musiq_backend = musiq_backend
        self.aesthetic_backend = aesthetic_backend
        self.frame_interval = None  # None -> global frame-skip setting

    @property
    def name(self) -> str:
        return "vbench_quality"

    @property
    def description(self) -> str:
        return "VBench-style imaging quality (MUSIQ) and aesthetic quality (LAION) in [0, 1]."

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"frame_interval": {"type": "integer", "default": 1}},
        }

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        video_id = self._video_id(video_path)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval", self.frame_interval))

        if self.musiq_backend is None or self.aesthetic_backend is None:
            raise RuntimeError(
                "VBenchQualityTool requires both a MUSIQ backend and a LAION "
                "aesthetic backend."
            )

        frames = vc.load_frames(video_path, frame_interval)

        data: Dict[str, Any] = {
            "imaging_quality": self._imaging_quality(frames),
            "aesthetic_quality": self._aesthetic_quality(frames),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "exact_vbench": False,
                "backbones": {"imaging": "musiq", "aesthetic": "laion-clip-l14"},
            },
        )

    # -- per-dimension ----------------------------------------------------

    def _imaging_quality(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        raw = self.musiq_backend.score_frames(frames)
        norm = self.musiq_backend.normalise(raw)
        return {"score": float(np.mean(norm)), "raw_mean": float(np.mean(raw))}

    def _aesthetic_quality(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        # Try cached CLIP features from Step 14 first (avoids full CLIP load).
        cached_feats = self._load_cached_clip_features()
        if cached_feats is not None:
            raw = self.aesthetic_backend.score_embeddings(cached_feats)
        else:
            raw = self.aesthetic_backend.score_frames(frames)  # ~1–10
        score = float(np.clip(np.mean(raw) / 10.0, 0.0, 1.0))
        return {"score": score, "raw_mean": float(np.mean(raw))}

    def _load_cached_clip_features(self) -> "np.ndarray | None":
        """Load Step 14 CLIP features if available."""
        if self.cache_dir is None:
            return None
        # _video_id is monkey-patched by _run_vbench_tool; extract vid from it.
        try:
            vid = self._video_id("")
        except Exception:
            return None
        feat_path = self.cache_dir / vid / "clip_features" / "features.npy"
        if feat_path.exists():
            feats = np.load(str(feat_path))
            logger.info("  Using cached CLIP features (%d frames) for aesthetic scoring", len(feats))
            return feats
        return None
