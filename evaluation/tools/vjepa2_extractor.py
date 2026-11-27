"""
VJEPA2ExtractorTool — windowed V-JEPA 2 video-feature extraction.

Embeds sliding temporal windows of the video with the V-JEPA 2 video
encoder and persists the full (num_windows, D) embedding matrix as a
``.npy`` file in a ``vjepa2_features/`` subfolder. The JSON cache stores
the window geometry (needed to map windows back onto the timeline) plus a
window-to-window cosine series.

Where CLIP features (step 14) describe per-frame appearance, these
describe temporal DYNAMICS — scoring axis K compares them between the
original and generated futures.

Backing model: facebook/vjepa2-vitl-fpc64-256 (1024-d), via HuggingFace
``transformers``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.backends.vjepa2_backend import VJEPA2Backend
from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools.video_loading import load_video_frames

logger = logging.getLogger(__name__)


class VJEPA2ExtractorTool(BaseTool):
    """Windowed V-JEPA 2 video-feature extraction."""

    @property
    def name(self) -> str:
        return "vjepa2_extractor"

    @property
    def description(self) -> str:
        return (
            "Embeds sliding temporal windows of the video with the "
            "V-JEPA 2 video encoder (ViT-L, 1024-d) and stores the full "
            "window-embedding matrix. Captures motion/dynamics semantics "
            "that per-frame CLIP features cannot, for cross-video "
            "embedding-distance comparison."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "frame_interval": {
                    "type": "integer",
                    "description": "Sample every N-th frame.",
                    "default": 1,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return []

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run windowed V-JEPA 2 feature extraction.

        Returns
        -------
        ToolResult
            ``data`` contains window geometry + cosine series. The dense
            (num_windows, D) embeddings go to ``vjepa2_features/``.
        """
        video_id = self._video_id(video_path)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval"))

        logger.info(
            "VJEPA2Extractor: video=%s interval=%d", video_path, frame_interval,
        )

        frames = load_video_frames(video_path, frame_interval)
        if not frames:
            raise RuntimeError(
                "No frames could be loaded from video: %s" % video_path
            )

        backend = VJEPA2Backend()
        try:
            backend.load()
            embeddings, start_rows = backend.embed_windows(frames)
            embed_dim = backend.embed_dim
            window_size = backend.window_size
            window_stride = backend.window_stride
        except Exception as e:
            raise RuntimeError(
                "V-JEPA 2 feature extraction failed for video '%s': %s"
                % (video_path, e)
            ) from e
        finally:
            backend.unload()

        # Persist the dense (num_windows, D) embedding matrix as .npy
        feat_dir = self.cache_dir / video_id / "vjepa2_features"
        feat_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(feat_dir / "features.npy"), embeddings.astype(np.float32))

        data = self._summarise(
            embeddings, start_rows, feat_dir, frame_interval,
            window_size, window_stride, embed_dim, len(frames),
        )

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "VJEPA2-ViT-L",
                "embed_dim": embed_dim,
                "frame_interval": frame_interval,
            },
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _summarise(
        embeddings: np.ndarray,
        start_rows: List[int],
        feat_dir: Any,
        frame_interval: int,
        window_size: int,
        window_stride: int,
        embed_dim: int,
        num_sampled_frames: int,
    ) -> Dict[str, Any]:
        """Build the JSON-serialisable summary for the cache."""
        n = int(embeddings.shape[0])

        adjacent_cosine: List[float] = []
        for t in range(1, n):
            adjacent_cosine.append(
                float(np.dot(embeddings[t], embeddings[t - 1]))
            )

        return {
            "num_windows": n,
            "num_frames": int(num_sampled_frames),
            "embed_dim": embed_dim,
            "frame_interval": frame_interval,
            "window_size": window_size,
            "window_stride": window_stride,
            "window_start_rows": [int(s) for s in start_rows],
            "features_path": str(feat_dir / "features.npy"),
            "mean_embedding": embeddings.mean(axis=0).tolist() if n else [],
            "adjacent_window_cosine": adjacent_cosine,
            "mean_adjacent_cosine": float(np.mean(adjacent_cosine))
            if adjacent_cosine else 1.0,
        }
