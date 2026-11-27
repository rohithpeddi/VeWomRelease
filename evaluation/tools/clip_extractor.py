"""
CLIPExtractorTool — per-frame CLIP image-feature extraction.

Extracts an L2-normalised CLIP image embedding for every video frame and
persists the full (T, D) embedding matrix as a ``.npy`` file in a
``clip_features/`` subfolder.  The JSON cache stores metadata plus a
frame-to-frame cosine-similarity series (a cheap semantic-change signal
useful for cross-video comparison).

Backing model: openai/clip-vit-large-patch14 (768-d), via
HuggingFace ``transformers``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

try:
    import decord
except ImportError:
    decord = None
import imageio.v3 as iio
import numpy as np

from evaluation.tools.backends.clip_backend import CLIPBackend
from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class CLIPExtractorTool(BaseTool):
    """Per-frame CLIP image-feature extraction."""

    @property
    def name(self) -> str:
        return "clip_extractor"

    @property
    def description(self) -> str:
        return (
            "Extracts a per-frame CLIP image embedding (ViT-L/14, 768-d) "
            "for every video frame and stores the full embedding matrix. "
            "Provides semantic frame features and a frame-to-frame cosine "
            "similarity series for cross-video comparison."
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
        """Run per-frame CLIP feature extraction.

        Returns
        -------
        ToolResult
            ``data`` contains embedding metadata + cosine-similarity series.
            The dense (T, D) embeddings are written to ``clip_features/``.
        """
        video_id = self._video_id(video_path)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval"))

        logger.info(
            "CLIPExtractor: video=%s interval=%d", video_path, frame_interval,
        )

        frames = self._load_frames(video_path, frame_interval)
        if not frames:
            raise RuntimeError(
                "No frames could be loaded from video: %s" % video_path
            )

        # Run CLIP
        backend = CLIPBackend()
        try:
            backend.load()
            embeddings = backend.embed_frames(frames)  # (T, D)
            embed_dim = backend.embed_dim
        except Exception as e:
            raise RuntimeError(
                "CLIP feature extraction failed for video '%s': %s"
                % (video_path, e)
            ) from e
        finally:
            backend.unload()

        # Persist the dense (T, D) embedding matrix as .npy
        clip_dir = self.cache_dir / video_id / "clip_features"
        clip_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(clip_dir / "features.npy"), embeddings.astype(np.float32))

        data = self._summarise(embeddings, clip_dir, frame_interval, embed_dim)

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "CLIP-ViT-L-14",
                "embed_dim": embed_dim,
                "frame_interval": frame_interval,
            },
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _summarise(
        embeddings: np.ndarray,
        clip_dir: Any,
        frame_interval: int,
        embed_dim: int,
    ) -> Dict[str, Any]:
        """Build the JSON-serialisable summary for the cache."""
        T = int(embeddings.shape[0])

        # Frame-to-frame cosine similarity (embeddings already L2-normalised)
        adjacent_cosine: List[float] = []
        for t in range(1, T):
            adjacent_cosine.append(float(np.dot(embeddings[t], embeddings[t - 1])))

        return {
            "num_frames": T,
            "embed_dim": embed_dim,
            "frame_interval": frame_interval,
            "features_path": str(clip_dir / "features.npy"),
            "mean_embedding": embeddings.mean(axis=0).tolist() if T else [],
            "adjacent_frame_cosine": adjacent_cosine,
            "mean_adjacent_cosine": float(np.mean(adjacent_cosine)) if adjacent_cosine else 1.0,
        }

    @staticmethod
    def _load_frames(video_path: str, frame_interval: int = 1) -> List[np.ndarray]:
        """Load video frames."""
        try:
            if decord is None:
                raise ImportError("decord not installed")
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(video_path)
            indices = list(range(0, len(vr), frame_interval))
            return [vr[i].asnumpy() for i in indices]
        except Exception:
            try:
                return list(iio.imiter(video_path))[::frame_interval]
            except Exception:
                return []
