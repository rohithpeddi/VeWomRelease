"""
Shared frame sampling for the anticipation pipelines.

All sampling parameters come from :class:`anticipation.config.FrameConfig`,
so the staged and zero-shot pipelines sample frames identically and nothing is
hardcoded.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from anticipation.config import FrameConfig

logger = logging.getLogger(__name__)


# Timeout (seconds) for the decord paths (extraction + duration).  decord can
# hang indefinitely on some corrupt files, so every decord call runs in a
# worker thread with this deadline and falls back to imageio.
_DECORD_TIMEOUT = 30


def _probe_decord(video_path: str) -> Tuple[float, float, int]:
    """(duration_sec, fps, num_frames) via decord."""
    import decord

    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(str(video_path), num_threads=1)
    n = len(vr)
    fps = float(vr.get_avg_fps())
    dur = n / fps if fps > 0 else 0.0
    logger.debug("probe_video: %s -> %.2fs (%d frames, %.2f fps)",
                 video_path, dur, n, fps)
    return dur, fps, n


def _probe_imageio(video_path: str) -> Tuple[float, float, int]:
    """(duration_sec, fps, num_frames) via imageio (streaming frame count)."""
    import imageio.v3 as iio

    fps = 30.0
    dur = 0.0
    try:
        meta = iio.immeta(video_path, plugin="pyav")
        fps = float(meta.get("fps", 30.0) or 30.0)
        dur = float(meta.get("duration", 0.0) or 0.0)
    except Exception:
        pass
    # Frame count isn't reliably in metadata — stream to count (reliable).
    n = sum(1 for _ in iio.imiter(video_path))
    if dur <= 0:
        dur = n / fps if fps > 0 else 0.0
    return dur, fps, n


def probe_video(video_path: str) -> Tuple[float, float, int]:
    """Return ``(duration_sec, fps, num_frames)`` for *video_path*.

    Bypasses decord to use imageio directly to avoid timeout delays on this system.
    """
    return _probe_imageio(video_path)


def get_video_duration(video_path: str) -> float:
    """Return video duration in seconds (see :func:`probe_video`)."""
    return probe_video(video_path)[0]


def get_video_fps(video_path: str) -> float:
    """Return the video's average frame rate (see :func:`probe_video`)."""
    return probe_video(video_path)[1]


def get_video_frame_count(video_path: str) -> int:
    """Return the video's total frame count (see :func:`probe_video`)."""
    return probe_video(video_path)[2]


def _downscale(img: Image.Image, max_edge: int) -> Image.Image:
    """Downscale *img* so its longest edge is at most *max_edge*."""
    w, h = img.size
    if max_edge and max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    return img


def _ts_to_indices(timestamps: List[float], fps: float, total: int) -> List[int]:
    """Convert timestamps (seconds) to frame indices, clamped to [0, total-1]."""
    return [min(max(int(ts * fps), 0), total - 1) for ts in timestamps]


def _extract_frames_decord(
    video_path: str, timestamps: List[float], max_edge: int,
) -> List[Image.Image]:
    """Extract frames via decord using batched ``get_batch`` (avoids per-frame seeks)."""
    import decord

    logger.debug("extract_frames [decord]: opening %s (%d timestamps)", video_path, len(timestamps))
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(str(video_path), num_threads=1)
    fps = vr.get_avg_fps()
    total = len(vr)
    logger.debug("extract_frames [decord]: %s opened -- %d frames, %.1f fps", video_path, total, fps)

    indices = _ts_to_indices(timestamps, fps, total)
    logger.debug("extract_frames [decord]: raw indices %s", indices)

    # Deduplicate: requesting the same frame index N times (e.g. [233]*12)
    # triggers a decode bug in decord.  Fetch unique frames, then reassemble.
    unique_indices = sorted(set(indices))
    logger.debug("extract_frames [decord]: unique indices %s (%d unique / %d total)",
                 unique_indices, len(unique_indices), len(indices))

    batch = vr.get_batch(unique_indices).asnumpy()   # (U, H, W, 3)
    logger.debug("extract_frames [decord]: got batch shape %s", batch.shape)

    # Map each unique index to its position in `batch`.
    pos = {idx: i for i, idx in enumerate(unique_indices)}
    frames = [_downscale(Image.fromarray(batch[pos[idx]]), max_edge)
              for idx in indices]
    logger.debug("extract_frames [decord]: extracted %d frames from %s", len(frames), video_path)
    return frames


def _extract_frames_imageio(
    video_path: str, timestamps: List[float], max_edge: int,
) -> List[Image.Image]:
    """Fallback: extract frames via imageio (sequential streaming read).

    Streams the video frame-by-frame, keeping only the requested frames (plus
    the most recent frame for end-of-video clamping) — never materialises the
    whole video in memory, which OOMs on long clips.
    """
    import imageio.v3 as iio

    logger.info("extract_frames [imageio]: streaming frames from %s", video_path)
    try:
        meta = iio.immeta(video_path, plugin="pyav")
        fps = float(meta.get("fps", 30.0) or 30.0)
    except Exception:
        fps = 30.0

    wanted = [max(int(ts * fps), 0) for ts in timestamps]
    need = set(wanted)
    max_wanted = max(wanted) if wanted else -1
    got: dict = {}
    last_arr = None
    last_idx = -1

    for i, arr in enumerate(iio.imiter(video_path)):
        last_arr, last_idx = arr, i
        if i in need:
            got[i] = _downscale(Image.fromarray(arr), max_edge)
            need.discard(i)
            if not need and i >= max_wanted:
                break

    if last_idx < 0:
        logger.warning("extract_frames [imageio]: 0 frames in %s", video_path)
        return []

    # Requests past the end of the video clamp to the last decoded frame.
    tail = got.get(last_idx) or _downscale(Image.fromarray(last_arr), max_edge)
    frames = [got.get(idx, tail) for idx in wanted]
    logger.info("extract_frames [imageio]: extracted %d frames from %s",
                len(frames), video_path)
    return frames


def extract_frames_at_timestamps(
    video_path: str, timestamps: List[float], max_edge: int = 384,
) -> List[Image.Image]:
    """Extract + downscale frames at the given timestamps (seconds).

    Bypasses decord to use imageio directly to avoid timeout delays on this system.
    """
    return _extract_frames_imageio(video_path, timestamps, max_edge)


def sample_timestamps(
    video_duration: float, fc: FrameConfig,
) -> Tuple[List[float], List[str]]:
    """Compute (timestamps, roles) for a VideoContext clip.

    The input video is pre-PNR trimmed, so its full duration IS the context.
    The sampling strategy is:

    1. ``uniform_fraction`` of frames spread uniformly over the first
       ``(1 - dense_tail_fraction)`` of the video (broad context).
    2. The remaining frames are densely packed in the last
       ``dense_tail_fraction`` of the video (where the decision point is).
    3. The **last frame is always at the video end** (the decision point).

    The frame count adapts to video duration with **no upper cap**:
    ``dense_region × pre_pnr_fps`` drives the dense count, total is derived
    from ``uniform_fraction``, and floored at ``pre_pnr_min_frames``.
    All sampled frames are used by the pipeline.
    """
    D = max(video_duration, 0.01)

    # Optional uniform sampling override using a specified FPS
    if getattr(fc, "sampling_fps", None) is not None:
        fps = fc.sampling_fps
        n_raw = max(1, round(D * fps))
        n_total = max(fc.pre_pnr_min_frames, n_raw)

        if n_total > 1:
            timestamps = np.linspace(0, D, n_total).tolist()
        else:
            timestamps = [D]

        roles = []
        for ts in timestamps:
            if ts >= D * (1.0 - fc.dense_tail_fraction):
                roles.append("late")
            else:
                roles.append("context")
        if roles:
            roles[-1] = "decision_point"
        return timestamps, roles

    # Adaptive frame count: driven purely by duration × fps, no upper cap.
    dense_region = D * fc.dense_tail_fraction
    n_from_duration = max(1, round(dense_region * fc.pre_pnr_fps))
    # Total = uniform + dense.  Only a minimum floor, no ceiling.
    n_raw = max(1, round(n_from_duration / (1.0 - fc.uniform_fraction)))
    n_total = max(fc.pre_pnr_min_frames, n_raw)

    n_uniform = max(1, round(n_total * fc.uniform_fraction))
    n_dense = max(1, n_total - n_uniform)

    # Uniform region: [0, D * (1 - dense_tail_fraction)]
    uniform_end = D * (1.0 - fc.dense_tail_fraction)

    if n_uniform > 1:
        uniform_ts = np.linspace(0, uniform_end, n_uniform, endpoint=False).tolist()
    else:
        uniform_ts = [0.0]
    uniform_roles = ["context"] * len(uniform_ts)

    # Dense region: [uniform_end, D]  — last frame is always at D.
    if n_dense > 1:
        dense_ts = np.linspace(uniform_end, D, n_dense).tolist()
    else:
        dense_ts = [D]
    dense_roles = ["late"] * len(dense_ts)
    dense_roles[-1] = "decision_point"

    timestamps = uniform_ts + dense_ts
    roles = uniform_roles + dense_roles
    return timestamps, roles


def sample_anticipation_frames(
    video_path: str, fc: FrameConfig,
) -> Tuple[List[Image.Image], List[str], List[float]]:
    """Return (frames, roles, timestamps) ready for a VLM query.

    Reads the **VideoContext clip's** duration directly from the file.
    Since these clips are pre-PNR trimmed (generated by
    ``generate_video_context.py``), the file duration IS the pre-PNR
    context.  The adaptive sampler spreads frames uniformly in the early
    portion and densely near the decision point.

    Returns the sampled timestamps alongside frames and roles so that
    :func:`prepare_batched_frames` can reference time ranges in its
    summarization prompts.
    """
    duration = get_video_duration(video_path)
    timestamps, roles = sample_timestamps(duration, fc)
    logger.debug("sample_anticipation_frames: duration=%.2f, %d timestamps",
                 duration, len(timestamps))

    frames = extract_frames_at_timestamps(
        video_path, timestamps, max_edge=fc.max_edge,
    )
    logger.info("Sampled %d frames from %s (duration=%.2f)",
                len(frames), Path(video_path).name, duration)
    return frames, roles, timestamps


# ──────────────────────────────────────────────────────────────────────
# Batched frame preparation for long videos
# ──────────────────────────────────────────────────────────────────────

_BATCH_SUMMARY_PROMPT = (
    "You are viewing a batch of {n_frames} consecutive video frames "
    "(batch {batch_idx}/{total_batches}, timestamps {t_start:.2f}s – {t_end:.2f}s). "
    "Describe what is happening in these frames in detail: the scene, objects present, "
    "the activity being performed, and any notable state changes or movements. "
    "Be specific and factual. This description will be used as prior context "
    "for analyzing later frames near the decision point."
)


def prepare_batched_frames(
    runner: "VLMRunner",  # noqa: F821 — forward ref, avoid circular import
    frames: List[Image.Image],
    roles: List[str],
    timestamps: List[float],
    max_per_query: int = 100,
) -> Tuple[List[Image.Image], List[str], str]:
    """Split frames into batches if they exceed ``max_per_query``.

    When the total frame count is ≤ ``max_per_query``, returns all frames
    unchanged with an empty prior-context string.

    When it exceeds the threshold:

    1. The **last** ``max_per_query`` frames are kept as the active batch
       (these contain the dense-tail / decision-point frames).
    2. All earlier frames are processed in chunks of ``max_per_query``.
       For each chunk, a VLM summarization query describes what is happening.
    3. The concatenated summaries are returned as ``prior_context`` — a text
       string that pipelines inject into their prompts so the model retains
       awareness of the full video.

    Parameters
    ----------
    runner : VLMRunner
        Loaded VLM runner for summarization queries.
    frames : list of PIL.Image
        All extracted frames.
    roles : list of str
        Parallel role labels (``"context"`` / ``"late"`` / ``"decision_point"``).
    timestamps : list of float
        Parallel timestamps (seconds) for each frame.
    max_per_query : int
        Maximum frames per VLM query.

    Returns
    -------
    active_frames : list of PIL.Image
        The final batch of frames (≤ ``max_per_query``), including the
        decision-point frame.
    active_roles : list of str
        Roles for the active frames.
    prior_context : str
        Text summaries of all earlier batches, or ``""`` if no batching
        was needed.
    """
    n = len(frames)
    if n <= max_per_query:
        return frames, roles, ""

    # Split: keep the last max_per_query as the active batch.
    split = n - max_per_query
    early_frames = frames[:split]
    early_roles = roles[:split]
    early_ts = timestamps[:split]

    active_frames = frames[split:]
    active_roles = roles[split:]

    # Chunk the early frames and summarize each batch.
    n_early = len(early_frames)
    n_chunks = (n_early + max_per_query - 1) // max_per_query
    total_batches = n_chunks + 1  # +1 for the active batch

    summaries: List[str] = []
    for chunk_idx in range(n_chunks):
        start = chunk_idx * max_per_query
        end = min(start + max_per_query, n_early)
        chunk_frames = early_frames[start:end]
        chunk_ts = early_ts[start:end]

        prompt = _BATCH_SUMMARY_PROMPT.format(
            n_frames=len(chunk_frames),
            batch_idx=chunk_idx + 1,
            total_batches=total_batches,
            t_start=chunk_ts[0] if chunk_ts else 0.0,
            t_end=chunk_ts[-1] if chunk_ts else 0.0,
        )
        try:
            summary = runner.query(prompt, chunk_frames).strip()
            logger.info(
                "Batch %d/%d summarized (%d frames, %.1f–%.1fs): %d chars",
                chunk_idx + 1, total_batches, len(chunk_frames),
                chunk_ts[0], chunk_ts[-1], len(summary),
            )
        except Exception as exc:
            logger.warning(
                "Batch %d/%d summarization failed: %s", chunk_idx + 1, total_batches, exc
            )
            summary = (
                f"(Batch {chunk_idx + 1}: {len(chunk_frames)} frames from "
                f"{chunk_ts[0]:.2f}s–{chunk_ts[-1]:.2f}s — summarization failed)"
            )
        summaries.append(f"### Batch {chunk_idx + 1}/{total_batches} "
                         f"({chunk_ts[0]:.2f}s – {chunk_ts[-1]:.2f}s)\n{summary}")

    prior_context = (
        "## PRIOR VIDEO CONTEXT\n"
        f"The following summarizes the first {split} frames of the video. "
        f"The current query processes the final {len(active_frames)} frames "
        f"(containing the decision point).\n\n"
        + "\n\n".join(summaries)
    )

    logger.info(
        "Batched frame preparation: %d total → %d summarized in %d batch(es) + "
        "%d active frames for the main query",
        n, split, n_chunks, len(active_frames),
    )
    return active_frames, active_roles, prior_context


def future_timestamps(fps: float, k: int) -> List[float]:
    """Offsets (sec **after PNR**) for a K-frame rollout at ``fps``.

    ``[1/fps, 2/fps, ..., K/fps]`` — frame 1 is the first future graph.
    """
    dt = 1.0 / fps if fps > 0 else 1.0
    return [round((i + 1) * dt, 4) for i in range(max(0, int(k)))]


def num_future_graphs(
    pnr_ts: float,
    end_ts: Optional[float],
    fps: float,
    max_graphs: int,
    default_horizon_sec: float,
) -> int:
    """K = number of fps-spaced graphs from PNR to the segment end.

    Uses the post-PNR extent ``end_ts - pnr_ts`` when known; otherwise falls
    back to ``default_horizon_sec``. Clamped to ``[1, max_graphs]``.
    """
    if end_ts is not None and end_ts > pnr_ts:
        future_sec = end_ts - pnr_ts
    else:
        future_sec = default_horizon_sec
    k = round(future_sec * fps)
    return max(1, min(int(k), int(max_graphs)))


def build_frame_descriptions(roles: List[str]) -> str:
    """Render a ``{frame_descriptions}`` block for prompt templates."""
    labels = {
        "context": "early in the video",
        "early": "early in the video",
        "mid": "middle of the video",
        "late": "later in the video",
        "decision_point": "the decision point (last observed moment)",
    }
    lines = []
    for i, role in enumerate(roles):
        lines.append(f"- Frame {i + 1} ({labels.get(role, f'frame {i + 1}')}): [image]")
    return "\n".join(lines)
