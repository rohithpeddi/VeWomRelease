"""
Shared helpers for the VBench-style metric tools.

These tools reproduce a proxy version of the VBench evaluation dimensions on
top of the perception caches this repo already produces (see
``setup/VBENCH_PLAN.md``). All scores are floats in ``[0, 1]`` (higher = better).

**No graceful degradation:** every helper raises on missing/invalid input so
that any problem surfaces immediately and loudly rather than being silently
recorded as a null score.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def load_frames(video_path: str, frame_interval: int = None) -> List[np.ndarray]:
    """Load video frames as (H, W, 3) uint8 RGB arrays.

    Delegates to ``evaluation.tools.video_loading.load_video_frames`` (OpenCV
    sequential decode with an imageio fallback) — NOT decord random-access.
    decord's ``vr[i]``/``seek_accurate()`` spins forever on the
    variable-frame-rate segment originals (see
    ``evaluation/tools/backends/sam3_backend.py`` and
    ``parallel_workers._iter_video_chunks`` for the same class of fix).
    Raises if no frames can be decoded — we never return an empty list.
    ``frame_interval=None`` resolves to the global frame-skip setting.
    """
    from evaluation.tools.video_loading import load_video_frames

    return load_video_frames(video_path, frame_interval)


def load_cached_clip_features(cache_dir: Path, video_id: str) -> np.ndarray:
    """Return the cached (T, D) CLIP feature matrix from step 14.

    Raises ``FileNotFoundError`` if the features are missing (step 14 must run
    before the VBench steps).
    """
    feat_path = cache_dir / video_id / "clip_features" / "features.npy"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"CLIP features not found at {feat_path}. Run step 14 (CLIP feature "
            f"extraction) before the VBench steps."
        )
    return np.load(str(feat_path))


def cosine_to_unit(cos: float) -> float:
    """Map a cosine similarity in [-1, 1] to [0, 1] (VBench convention)."""
    return float(np.clip(0.5 * (cos + 1.0), 0.0, 1.0))


def mean_consecutive_cosine(features: np.ndarray) -> float:
    """Mean cosine similarity between adjacent rows of an (T, D) matrix.

    Raises ``ValueError`` for fewer than 2 frames.
    """
    if features is None or features.shape[0] < 2:
        raise ValueError("mean_consecutive_cosine requires at least 2 frames")
    feats = features.astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    feats = feats / norms
    cosines = np.sum(feats[1:] * feats[:-1], axis=1)
    return float(np.mean(np.clip(cosines, -1.0, 1.0)))


def mean_reference_cosine(features: np.ndarray, reference_index: int = 0) -> float:
    """Mean cosine of every frame against a single reference frame.

    Used for VBench subject consistency (vs first frame) and I2V consistency
    (vs the conditioning frame). Raises ``ValueError`` for fewer than 2 frames.
    """
    if features is None or features.shape[0] < 2:
        raise ValueError("mean_reference_cosine requires at least 2 frames")
    feats = features.astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    feats = feats / norms
    ref_index = int(np.clip(reference_index, 0, feats.shape[0] - 1))
    ref = feats[ref_index]
    cosines = feats @ ref
    return float(np.mean(np.clip(cosines, -1.0, 1.0)))
