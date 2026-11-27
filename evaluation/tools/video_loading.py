"""Lightweight, dependency-minimal video frame loading helpers."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import imageio.v3 as iio
import numpy as np

logger = logging.getLogger(__name__)


def load_video_frames(
    video_path: str, frame_interval: Optional[int] = None,
) -> List[np.ndarray]:
    """Load RGB frames sampled at stable native-frame indices.

    OpenCV is used for sequential decoding.  Any open, grab, or sampled-frame
    retrieval failure restarts decoding through imageio instead of returning
    a compacted list whose positions no longer correspond to native indices.
    """
    from evaluation.tools.frame_sampling import resolve_frame_interval

    frame_interval = resolve_frame_interval(frame_interval)
    logger.info(
        "Loading video frames: '%s' (interval=%d) ...",
        video_path, frame_interval,
    )
    started = time.perf_counter()
    opencv_error: Optional[Exception] = None

    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames: List[np.ndarray] = []
            native_index = 0
            while True:
                if not cap.grab():
                    break
                if native_index % frame_interval == 0:
                    ok, bgr = cap.retrieve()
                    if not ok or bgr is None:
                        raise RuntimeError(
                            "OpenCV failed to retrieve sampled native frame "
                            f"{native_index} from {video_path}"
                        )
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                native_index += 1
        finally:
            cap.release()

        if not frames:
            raise RuntimeError(
                f"Video file '{video_path}' contains 0 decodable frames."
            )
        elapsed = time.perf_counter() - started
        logger.info(
            "  opencv: %d total frames, sampled %d (interval=%d) in %.2fs "
            "(%.1f fps)",
            total, len(frames), frame_interval, elapsed,
            len(frames) / max(elapsed, 1e-6),
        )
        return frames
    except Exception as exc:
        opencv_error = exc
        logger.warning(
            "opencv decode failed (%s), falling back to imageio", exc,
        )

    try:
        frames = list(iio.imiter(video_path))
        if not frames:
            raise RuntimeError(f"imageio loaded 0 frames from video: {video_path}")
        sampled = frames[::frame_interval]
        elapsed = time.perf_counter() - started
        logger.info(
            "  imageio fallback: %d total -> %d sampled in %.2fs",
            len(frames), len(sampled), elapsed,
        )
        return sampled
    except Exception as imageio_error:
        raise RuntimeError(
            f"Failed to load frames from video '{video_path}': "
            f"OpenCV: {opencv_error}; imageio: {imageio_error}"
        ) from imageio_error


def load_video_frames_indexed(
    video_path: str, frame_interval: Optional[int] = None,
) -> tuple:
    """``(frames, native_indices)`` — RGB frames plus the NATIVE frame index of each.

    Every frame-keyed cache must be keyed by the native index of the frame it describes.
    Two older conventions violated that and are why legacy caches disagree with the
    evaluator's windows (see setup/AGENTIC_EVALUATION.md, tenth review):

    * seek-based sampling (``cap.set(CAP_PROP_POS_FRAMES, i*interval)``) trusted
      ``CAP_PROP_FRAME_COUNT``, which over-reports on variable-frame-rate files (488 for a
      122-frame clip). Past the end the seek silently returns the NEXT sequential frame, so
      entry ``i*interval`` actually held native frame ``i``;
    * positional keying (``enumerate(frames)``) labelled sampled position ``i`` as frame
      ``i``, which is native frame ``i*interval``.

    Decoding sequentially and reporting the index we actually consumed removes both.
    """
    from evaluation.tools.frame_sampling import resolve_frame_interval

    frame_interval = resolve_frame_interval(frame_interval)
    frames = load_video_frames(video_path, frame_interval)
    indices = [i * frame_interval for i in range(len(frames))]
    return frames, indices
