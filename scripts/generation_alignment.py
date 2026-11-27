"""
Alignment sidecar contract between generation and evaluation.

Every generated video gets a ``{stem}.align.json`` sidecar next to the mp4
recording how its timeline relates to the original ground-truth segment.
The evaluation pipeline mirrors this file into the per-video cache directory
as ``alignment.json`` (see ``evaluation/run_tools.py``) and scoring consumes
it via ``evaluation/scoring/cache_io.load_alignment_meta``.

Two comparison modes exist:

- ``future_only`` (open-source Wan2.2-based models and plugins): the output
  mp4 is ``[prepended pre-PNR context] + [generated future]``. Paired
  metrics compare only the generated future against the original post-PNR
  frames; ``gen_start`` records how many context frames were physically
  prepended (at generation fps).
- ``full_video`` (closed generation models, e.g. RunningHub extends): the
  entire generated video is compared against the entire original segment.
  ``gen_start`` is 0 by definition; ``pnr_frame_relative`` is still recorded
  so horizon/boundary metrics can anchor at the PNR position.

``gen_start`` must always be recorded at generation time, never inferred
from video length — backfilled records that had to infer anything carry
``exact: false``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

ALIGN_SCHEMA_VERSION = 1
ALIGN_SIDECAR_SUFFIX = ".align.json"

MODE_FUTURE_ONLY = "future_only"
MODE_FULL_VIDEO = "full_video"
VALID_MODES = (MODE_FUTURE_ONLY, MODE_FULL_VIDEO)


def expected_context_frames(
    n_input_frames: int,
    orig_fps: float,
    gen_fps: float,
) -> int:
    """Number of context frames after resampling to the generation cadence.

    Mirrors ``_resample_frames_to_fps`` in the generation runners: frames
    are resampled only when ``gen_fps < orig_fps``, keeping at least the
    first and last frame. Keeping this arithmetic in one place means the
    runners and the backfill script can never drift.
    """
    if n_input_frames <= 0:
        return 0
    if orig_fps <= 0 or gen_fps >= orig_fps:
        return int(n_input_frames)
    duration = n_input_frames / orig_fps
    return max(2, int(round(duration * gen_fps)))


def build_align_meta(
    *,
    stem: str,
    comparison_mode: str,
    gen_start: int,
    gen_fps: Optional[float],
    orig_fps: Optional[float],
    pnr_frame_relative: Optional[int],
    source: str,
    exact: bool = True,
) -> Dict[str, Any]:
    """Assemble a versioned alignment record for one generated video.

    ``gen_fps``/``orig_fps``/``pnr_frame_relative`` may be None when the
    writer cannot know them (e.g. the RunningHub runner has no segments
    metadata); scoring falls back to the segment ``metadata.json`` /
    ``--gen-fps`` for any field that is null.
    """
    if comparison_mode not in VALID_MODES:
        raise ValueError(
            f"comparison_mode must be one of {VALID_MODES}, "
            f"got {comparison_mode!r}"
        )
    if comparison_mode == MODE_FULL_VIDEO and gen_start != 0:
        raise ValueError("full_video mode requires gen_start == 0")
    return {
        "align_schema_version": ALIGN_SCHEMA_VERSION,
        "stem": stem,
        "comparison_mode": comparison_mode,
        "gen_start": int(gen_start),
        "gen_fps": float(gen_fps) if gen_fps is not None else None,
        "orig_fps": float(orig_fps) if orig_fps is not None else None,
        "pnr_frame_relative": (
            int(pnr_frame_relative) if pnr_frame_relative is not None else None
        ),
        "source": source,
        "exact": bool(exact),
    }


def probe_video_fps(video_path: Union[str, Path]) -> Optional[float]:
    """Read the container fps of a video via cv2 when available."""
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    return fps if fps > 0 else None


def sidecar_path(video_path: Union[str, Path]) -> Path:
    video_path = Path(video_path)
    return video_path.parent / (video_path.stem + ALIGN_SIDECAR_SUFFIX)


def write_align_sidecar(
    video_path: Union[str, Path],
    meta: Dict[str, Any],
) -> Path:
    """Write ``{stem}.align.json`` next to the generated video."""
    path = sidecar_path(video_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def read_align_sidecar(video_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Load the sidecar for a video, or None when absent/corrupt."""
    path = sidecar_path(video_path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None
