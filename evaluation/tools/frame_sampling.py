"""
Global frame-skip control for the perception pipeline.

A single knob decimates the frame stream for EVERY tool in the cache
pipeline: ``frame_skip = N`` means "process one frame, then skip N",
i.e. process frames 0, N+1, 2(N+1), ... of the native video.

    frame_skip = 0  ->  every frame          (frame_interval = 1, default)
    frame_skip = 1  ->  every 2nd frame      (frame_interval = 2)
    frame_skip = 2  ->  every 3rd frame      (frame_interval = 3)

The value is carried in the ``VEWOM_FRAME_SKIP`` environment variable so
it propagates automatically to GPUDispatcher worker subprocesses and to
the per-phase run_tools subprocesses. ``evaluation.run_tools`` sets it
once at startup (from ``--frame-skip`` or ``pipeline.frame_skip``).

Index convention: all frame indices/keys stored in the caches are NATIVE
frame numbers of the source video. Decimated steps therefore only have
keys at multiples of ``frame_interval`` (0, interval, 2*interval, ...),
while full-rate steps have every native index. Every cache records the
``frame_interval`` it was built with in its metadata.

Full-rate exemptions: steps 8 (CoTracker point tracking), 9 (MEMFOF
optical flow), and 13 (ZeroMSF scene flow) ALWAYS process every frame —
their workers/tools pass ``frame_interval=1`` explicitly and are not
affected by the global skip. When they sample per-object statistics from
the (decimated) detection cache, they look up the nearest previous
sampled frame via :func:`nearest_sampled_index`.
"""

from __future__ import annotations

import os

FRAME_SKIP_ENV = "VEWOM_FRAME_SKIP"


def get_frame_skip() -> int:
    """Return the active frame skip (>= 0) from the environment."""
    try:
        return max(0, int(os.environ.get(FRAME_SKIP_ENV, "0")))
    except (TypeError, ValueError):
        return 0


def get_frame_interval() -> int:
    """Return the active sampling interval (= frame_skip + 1, >= 1)."""
    return get_frame_skip() + 1


def set_frame_skip(skip: int) -> None:
    """Set the global frame skip (also inherited by child processes)."""
    os.environ[FRAME_SKIP_ENV] = str(max(0, int(skip)))


def resolve_frame_interval(frame_interval=None) -> int:
    """Resolve an explicit per-call interval against the global default.

    ``None`` -> the env-derived global interval; otherwise the explicit
    value clamped to >= 1.
    """
    if frame_interval is None:
        return get_frame_interval()
    return max(1, int(frame_interval))


def native_index(sampled_pos: int, frame_interval=None) -> int:
    """Map a position in the decimated sequence to its native frame index."""
    return int(sampled_pos) * resolve_frame_interval(frame_interval)


def nearest_sampled_index(native_idx: int, frame_interval=None) -> int:
    """Floor a native frame index to the nearest previous SAMPLED index.

    Used by full-rate steps (8/9/13) to look up per-frame entries in
    decimated caches, whose keys only exist at multiples of the interval.
    """
    iv = resolve_frame_interval(frame_interval)
    return int(native_idx) - (int(native_idx) % iv)
