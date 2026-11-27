"""
VBenchConsistencyTool — subject, background, and I2V consistency.

Proxy reproductions of three VBench consistency dimensions:

- **subject_consistency**  — DINOv2 frame-feature stability (mean of
  adjacent-frame cosine and cosine-to-first-frame).
- **background_consistency** — mean adjacent-frame CLIP cosine, read from the
  ``clip_extractor`` cache (step 14).
- **i2v_consistency** — mean CLIP cosine of every frame against a reference
  (conditioning) frame. Defaults to frame 0; pass ``reference_frame_index``
  (e.g. the PNR index) to score against the true conditioning frame.

**No graceful degradation:** a missing DINO backend, missing cache, or any
computation error raises immediately.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools import vbench_common as vc

logger = logging.getLogger(__name__)


class VBenchConsistencyTool(BaseTool):
    """Subject / background / I2V consistency (VBench proxies)."""

    def __init__(self, cache_dir=None, dino_backend: Any = None):
        super().__init__(cache_dir=cache_dir)
        self.dino_backend = dino_backend
        # Per-video settings (set by the runner before .run()).
        self.reference_frame_index: int = 0
        self.frame_interval = None  # None -> global frame-skip setting

    @property
    def name(self) -> str:
        return "vbench_consistency"

    @property
    def description(self) -> str:
        return (
            "VBench-style subject (DINOv2), background (CLIP), and I2V "
            "(CLIP-vs-reference-frame) consistency scores in [0, 1]."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "reference_frame_index": {
                    "type": "integer",
                    "description": "Frame index used as the I2V conditioning reference.",
                    "default": 0,
                },
                "frame_interval": {"type": "integer", "default": 1},
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["clip_extractor"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        video_id = self._video_id(video_path)
        ref_index = int(kwargs.get("reference_frame_index", self.reference_frame_index))
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval", self.frame_interval))

        if self.dino_backend is None:
            raise RuntimeError(
                "VBenchConsistencyTool requires a DINO backend for subject "
                "consistency (none was provided)."
            )

        data: Dict[str, Any] = {
            "background_consistency": self._background_consistency(video_id),
            "i2v_consistency": self._i2v_consistency(video_id, ref_index),
            "subject_consistency": self._subject_consistency(video_path, frame_interval),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "exact_vbench": False,
                "reference_frame_index": ref_index,
                "backbones": {"subject": "dinov2", "background": "clip-vit-l-14",
                              "i2v": "clip-vit-l-14"},
            },
        )

    # -- per-dimension ----------------------------------------------------

    def _background_consistency(self, video_id: str) -> Dict[str, Any]:
        clip_data = self._load_upstream_cache("clip_extractor", video_id)
        mean_cos = clip_data.get("mean_adjacent_cosine")
        if mean_cos is None:
            cosines = clip_data.get("adjacent_frame_cosine", [])
            if not cosines:
                raise ValueError(
                    f"clip_extractor cache for {video_id} has no adjacent-frame "
                    f"cosine data."
                )
            mean_cos = float(np.mean(cosines))
        return {"score": float(np.clip(mean_cos, 0.0, 1.0))}

    def _i2v_consistency(self, video_id: str, ref_index: int) -> Dict[str, Any]:
        feats = vc.load_cached_clip_features(self.cache_dir, video_id)
        score = vc.mean_reference_cosine(feats, ref_index)
        return {"score": float(np.clip(score, 0.0, 1.0)),
                "source": "cached_clip_features"}

    def _subject_consistency(self, video_path: str, frame_interval: int) -> Dict[str, Any]:
        frames = vc.load_frames(video_path, frame_interval)
        feats = self.dino_backend.embed_frames(frames)
        adjacent = vc.mean_consecutive_cosine(feats)
        to_first = vc.mean_reference_cosine(feats, 0)
        return {"score": float(np.clip(np.mean([adjacent, to_first]), 0.0, 1.0))}
