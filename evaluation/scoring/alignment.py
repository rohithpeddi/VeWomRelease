"""
Temporal alignment between an original segment and its generated continuation.

The original cache covers the FULL segment (pre-PNR + post-PNR) at the
segment's native fps. Two comparison modes exist, recorded per generated
video in its alignment sidecar (``scripts/generation_alignment.py``):

- ``future_only`` (open-source models/plugins): the generated mp4 is
  ``[prepended context] + [generated future]``; ``gen_start`` context
  frames sit at its head. Paired metrics compare only the future::

      orig_frame(g) = pnr_frame_relative
                      + round((g - gen_start) * orig_fps / gen_fps)

- ``full_video`` (closed generation models): the entire generated video is
  compared against the entire original segment::

      orig_frame(g) = round(g * orig_fps / gen_fps)

``pnr_frame_relative`` and ``fps`` come from the segment's ``metadata.json``
(written by ``dataloader/preprocess/extract_pnr_frames.py``); ``gen_start``,
``gen_fps`` and the mode come from the cache-side ``alignment.json``. When
the alignment sidecar is missing, ``exact`` is False — run
``scripts/backfill_alignment_metadata.py`` to restore it. When segment
metadata is also unavailable the alignment degrades to identity (pnr=0,
equal fps) with a warning.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


MODE_FUTURE_ONLY = "future_only"
MODE_FULL_VIDEO = "full_video"


def _piecewise_linear(knots: List[Tuple[float, float]], x: float, inverse: bool = False) -> float:
    """Evaluate a monotone piecewise-linear map through ``knots`` (x = first coord, y = second).

    Outside the knot range the end segments are extrapolated linearly (a warp
    is only known on the matched span; beyond it the local tempo continues).
    ``inverse`` evaluates y -> x.
    """
    pts = sorted((float(b), float(a)) if inverse else (float(a), float(b)) for a, b in knots)
    if len(pts) == 1:
        return pts[0][1] + (x - pts[0][0])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        i = int(np.searchsorted(np.asarray(xs), x, side="right")) - 1
        i = max(0, min(i, len(xs) - 2))
    dx = xs[i + 1] - xs[i]
    slope = (ys[i + 1] - ys[i]) / dx if dx > 1e-12 else 1.0
    return ys[i] + slope * (x - xs[i])


@dataclass
class AlignmentSpec:
    """Frame-level mapping between the two timelines."""

    pnr_frame: int          # index of the PNR frame within the ORIGINAL cache timeline
    orig_fps: float         # original segment fps
    gen_fps: float          # generated video fps
    orig_num_frames: int    # frames in the original cache
    gen_num_frames: int     # frames in the generated cache
    exact: bool = True      # False when alignment/segment metadata was missing
    mode: str = MODE_FUTURE_ONLY
    gen_start: int = 0      # context frames at the head of the generated video
    pnr_known: bool = True  # False when pnr_frame is a fallback 0
    # Generated frames AFTER the PNR position excluded from the compared
    # window (0 = compare the whole future). Used to score only the part
    # of a continuation that an inference-time plugin can have changed
    # (everything past the first generation chunk) — see
    # ``run_scoring --future-window-skip-frames``.
    window_skip_gen: int = 0
    # Explicit SCORED window in generated frame indices (half-open). When
    # set, these are authoritative for ``window_start_gen``,
    # ``orig_compare_start``, ``frame_bounds`` and ``pairs`` — every axis
    # that reads the compared window then sees the same sub-window. Set
    # through ``windowed()`` (evaluation.agentic CheckContext, §5.2).
    scored_start_gen: Optional[int] = None
    scored_end_gen: Optional[int] = None
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    # Tempo warp (agentic §5.6.2/§5.6.3): monotone piecewise-linear knots
    # ``(t_orig_s, t_gen_s)`` in seconds after the PNR on each clock. When
    # set, ``gen_to_orig`` / ``seconds_to_gen_frame`` map THROUGH the warp and
    # ``gen_time_s`` reports generated frames on the ORIGINAL clock, so every
    # paired metric compares physically corresponding moments. ``None`` is
    # the strict fps-ratio alignment.
    warp_knots: Optional[List[Tuple[float, float]]] = None
    # Independent future bounds (agentic §5.6.1): ``frame_bounds`` returns
    # EACH side's complete compared future instead of the common duration.
    # Set for tempo-free set / DTW comparisons and for the tempo estimate,
    # where a shorter or faster generation must never truncate the original.
    independent_bounds: bool = False
    # With ``independent_bounds``, cap the generated future at this many GENERATED seconds
    # (agentic §5.6.3 / review 8): the part of a generation that corresponds to the original's
    # future is ``orig_future × tempo``; anything beyond is extrapolation past the reference and
    # must not earn set-recall credit. None = the whole generated future.
    gen_future_cap_s: Optional[float] = None
    # The estimated tempo behind ``gen_future_cap_s`` (generated seconds per original second),
    # for level-S checks that compare event TIMES across the two clocks. None = unknown (1.0).
    estimated_tempo: Optional[float] = None

    @property
    def warped(self) -> bool:
        return bool(self.warp_knots) and len(self.warp_knots) >= 2

    @property
    def tempo_ratio(self) -> float:
        """Generated seconds per original second over the warp's span (1.0 without a warp).

        Cached generated motion quantities are per generated second; a generation
        ``tempo_ratio`` x slower moves that much less per second, so paired dynamics
        metrics multiply generated rates by this factor to compare on the original clock.
        """
        if not self.warped:
            return 1.0
        (o0, g0), (o1, g1) = self.warp_knots[0], self.warp_knots[-1]
        return float((g1 - g0) / (o1 - o0)) if (o1 - o0) > 1e-9 else 1.0

    def local_tempo(self, t_orig_s: float) -> float:
        """Generated seconds per original second AT original-clock time ``t`` (1.0 without a warp).

        The slope of the piecewise-linear warp on the segment containing ``t`` (end segments
        extrapolated). A generation that is slow for one second and normal afterwards has a
        local tempo of 2 then 1; paired rates are rescaled by this, never by the span average.
        """
        if not self.warped:
            return 1.0
        pts = sorted((float(a), float(b)) for a, b in self.warp_knots)
        xs = [p[0] for p in pts]
        if float(t_orig_s) <= xs[0]:
            i = 0
        elif float(t_orig_s) >= xs[-1]:
            i = len(xs) - 2
        else:
            i = max(0, min(int(np.searchsorted(np.asarray(xs), float(t_orig_s), side="right")) - 1, len(xs) - 2))
        dx = pts[i + 1][0] - pts[i][0]
        return float((pts[i + 1][1] - pts[i][1]) / dx) if dx > 1e-12 else 1.0

    @property
    def gen_duration_s(self) -> float:
        return self.gen_num_frames / self.gen_fps if self.gen_fps > 0 else 0.0

    @property
    def pnr_gen_frame(self) -> int:
        """The PNR position mapped into the generated timeline."""
        if self.mode == MODE_FULL_VIDEO:
            scale = self.gen_fps / self.orig_fps if self.orig_fps > 0 else 1.0
            return int(round(self.pnr_frame * scale))
        return self.gen_start

    @property
    def window_start_gen(self) -> int:
        """First generated frame included in paired comparison.

        Without a window skip this is the end of the prepended context
        (``gen_start``) in future_only mode and 0 in full_video mode.
        With a skip it is ``pnr_gen_frame + window_skip_gen`` in both
        modes, so the compared window starts a fixed number of generated
        frames after the PNR position.
        """
        if self.scored_start_gen is not None:
            return int(self.scored_start_gen)
        return self.default_window_start_gen

    @property
    def default_window_start_gen(self) -> int:
        """The compared-window start without any explicit scored window."""
        if self.window_skip_gen > 0:
            return self.pnr_gen_frame + int(self.window_skip_gen)
        return 0 if self.mode == MODE_FULL_VIDEO else self.gen_start

    @property
    def orig_compare_start(self) -> int:
        """First original frame included in paired comparison."""
        if self.scored_start_gen is not None or self.window_skip_gen > 0:
            return max(0, self.gen_to_orig(self.window_start_gen))
        return 0 if self.mode == MODE_FULL_VIDEO else self.pnr_frame

    @property
    def future_gen_frames(self) -> int:
        """Generated frames after the PNR position."""
        return max(0, self.gen_num_frames - self.pnr_gen_frame)

    @property
    def coverage_s(self) -> float:
        """Jointly compared duration in seconds (generated clock)."""
        return len(self.pairs) / self.gen_fps if self.gen_fps > 0 else 0.0

    def frame_bounds(self, side: str) -> Tuple[int, int]:
        """Half-open native-frame bounds of the common physical window."""
        start = self.orig_compare_start if side == "orig" else self.window_start_gen
        fps = self.orig_fps if side == "orig" else self.gen_fps
        if min(self.orig_fps, self.gen_fps) <= 0:
            return start, start
        if self.independent_bounds:
            if side == "orig":
                return start, self.orig_num_frames
            end = self.gen_num_frames
            if self.gen_future_cap_s is not None and self.gen_fps > 0:
                end = min(end, start + int(np.ceil(float(self.gen_future_cap_s) * self.gen_fps)))
            return start, max(start, end)
        if self.scored_end_gen is not None:
            g_end = max(self.window_start_gen, min(int(self.scored_end_gen), self.gen_num_frames))
            if side == "gen":
                return start, g_end
            o_end = min(self.orig_num_frames, max(start, self.gen_to_orig(g_end)))
            return start, o_end
        duration = max(0.0, min(
            (self.orig_num_frames - self.orig_compare_start) / self.orig_fps,
            (self.gen_num_frames - self.window_start_gen) / self.gen_fps,
        ))
        return start, start + int(np.ceil(duration * fps - 1e-9))

    # -- tempo warp ----------------------------------------------------------
    def warp_orig_to_gen_s(self, t_orig_s: float) -> float:
        """Original-clock seconds after the PNR -> generated-clock seconds (identity without a warp)."""
        if not self.warped:
            return float(t_orig_s)
        return _piecewise_linear(self.warp_knots, float(t_orig_s), inverse=False)

    def warp_gen_to_orig_s(self, t_gen_s: float) -> float:
        """Generated-clock seconds after the PNR -> original-clock seconds (identity without a warp)."""
        if not self.warped:
            return float(t_gen_s)
        return _piecewise_linear(self.warp_knots, float(t_gen_s), inverse=True)

    def with_warp(self, knots: Optional[List[Tuple[float, float]]]) -> "AlignmentSpec":
        """A copy aligned through ``knots`` (or the strict alignment when ``knots`` is falsy).

        The compared window and the pairs are rebuilt so that every property
        reads the same (warped) alignment.
        """
        import copy as _copy
        spec = _copy.copy(self)
        spec.warp_knots = [(float(a), float(b)) for a, b in knots] if knots and len(knots) >= 2 else None
        if spec.scored_start_gen is not None:
            spec.pairs = spec.pairs_for(spec.scored_start_gen, spec.scored_end_gen)
        else:
            spec.pairs = spec.pairs_for(spec.window_start_gen, None)
        return spec

    def gen_to_orig(self, gen_frame: int) -> int:
        """Map a generated frame index onto the original timeline (through the warp when set)."""
        scale = self.orig_fps / self.gen_fps if self.gen_fps > 0 else 1.0
        if self.warped and self.orig_fps > 0:
            t_orig = self.warp_gen_to_orig_s(self.gen_time_native_s(gen_frame))
            return self.pnr_frame + int(round(t_orig * self.orig_fps))
        if self.mode == MODE_FULL_VIDEO:
            return int(round(gen_frame * scale))
        return self.pnr_frame + int(round((gen_frame - self.gen_start) * scale))

    def orig_time_s(self, orig_frame: int) -> float:
        """Seconds after the PNR for an original frame index."""
        if self.orig_fps <= 0:
            return 0.0
        return (orig_frame - self.pnr_frame) / self.orig_fps

    def gen_time_native_s(self, gen_frame: int) -> float:
        """Seconds after the PNR on the GENERATED clock (never warped)."""
        if self.gen_fps <= 0:
            return 0.0
        return (gen_frame - self.pnr_gen_frame) / self.gen_fps

    def gen_time_s(self, gen_frame: int) -> float:
        """Seconds after the PNR for a generated frame index.

        Under a tempo warp this is the ORIGINAL-clock time of the physically
        corresponding moment, so onsets, window centres and horizons of the
        two sides are compared on one clock.
        """
        t = self.gen_time_native_s(gen_frame)
        return self.warp_gen_to_orig_s(t) if self.warped else t

    def seconds_to_gen_frame(self, t_s: float) -> int:
        """Generated frame index for an original-clock time in seconds after the PNR."""
        t_gen = self.warp_orig_to_gen_s(float(t_s)) if self.warped else float(t_s)
        return self.pnr_gen_frame + int(round(t_gen * self.gen_fps))

    def pairs_for(self, start_gen: int, end_gen: Optional[int] = None) -> List[Tuple[int, int]]:
        """Aligned (orig, gen) pairs for generated frames in [start_gen, end_gen).

        Unlike the compared window this may reach into the copied pre-PNR
        context of a future_only video (evidence context, §5.2); pairs
        whose original frame falls outside the cache are dropped.
        """
        end = self.gen_num_frames if end_gen is None else min(int(end_gen), self.gen_num_frames)
        out: List[Tuple[int, int]] = []
        for g in range(max(0, int(start_gen)), end):
            o = self.gen_to_orig(g)
            if o < 0:
                continue
            if o >= self.orig_num_frames:
                break
            out.append((o, g))
        return out

    def windowed(self, start_gen: int, end_gen: Optional[int]) -> "AlignmentSpec":
        """A copy whose compared window is [start_gen, end_gen) ∩ the default window.

        The scored window can never include copied context frames
        (future_only) — that clamp is what keeps the copied input out of
        the score; ``pairs_for`` is the unclamped evidence view.
        """
        import copy as _copy
        spec = _copy.copy(self)
        base_start = self.default_window_start_gen
        spec.scored_start_gen = max(int(start_gen), base_start)
        spec.scored_end_gen = self.gen_num_frames if end_gen is None else min(int(end_gen), self.gen_num_frames)
        if spec.scored_end_gen < spec.scored_start_gen:
            spec.scored_end_gen = spec.scored_start_gen
        spec.pairs = spec.pairs_for(spec.scored_start_gen, spec.scored_end_gen)
        return spec


def build_alignment(
    seg_meta: Dict[str, Any],
    orig_num_frames: int,
    gen_num_frames: int,
    gen_fps: float,
    align_meta: Optional[Dict[str, Any]] = None,
    window_skip_gen_frames: int = 0,
    window_skip_s: float = 0.0,
) -> AlignmentSpec:
    """Construct the frame alignment from alignment + segment metadata.

    Parameters
    ----------
    seg_meta : dict
        Segment ``metadata.json`` payload (may be empty).
    orig_num_frames, gen_num_frames : int
        Frame counts as recorded in the tool caches of each video.
    gen_fps : float
        Fallback generation fps (CLI-provided) — overridden by
        ``align_meta['gen_fps']`` when present.
    align_meta : dict, optional
        Cache-side ``alignment.json`` payload (the sidecar written at
        generation time / by the backfill script). Field precedence:
        align_meta > seg_meta > CLI fallback.
    window_skip_gen_frames, window_skip_s : int, float
        Generated frames after the PNR position to EXCLUDE from the
        compared window (the two are added; seconds are converted on the
        generated clock). Zero compares the whole future.
    """
    align_meta = align_meta or {}
    mode = align_meta.get("comparison_mode") or MODE_FUTURE_ONLY
    if mode not in (MODE_FUTURE_ONLY, MODE_FULL_VIDEO):
        logger.warning("Unknown comparison_mode %r — using future_only", mode)
        mode = MODE_FUTURE_ONLY
    gen_start = int(align_meta.get("gen_start") or 0)
    if align_meta.get("gen_fps"):
        gen_fps = float(align_meta["gen_fps"])

    pnr = align_meta.get("pnr_frame_relative")
    orig_fps = align_meta.get("orig_fps")
    if pnr is None:
        pnr = seg_meta.get("pnr_frame_relative")
    if orig_fps is None:
        orig_fps = seg_meta.get("fps")

    fields_exact = True
    pnr_known = pnr is not None
    if orig_fps is None:
        logger.warning(
            "No orig fps in alignment/segment metadata — falling back to "
            "identity alignment (orig_fps=gen_fps)."
        )
        orig_fps = gen_fps
        fields_exact = False
    if pnr is None:
        if mode == MODE_FUTURE_ONLY:
            logger.warning(
                "No pnr_frame_relative in alignment/segment metadata — "
                "assuming pnr=0. Paired metrics assume the original cache "
                "covers ONLY the post-PNR window."
            )
            fields_exact = False
        pnr = 0

    if align_meta:
        exact = fields_exact and bool(align_meta.get("exact", True))
    else:
        # Without a sidecar the context offset of the generated video is
        # unknown (open-source outputs prepend context frames).
        logger.warning(
            "No alignment.json for this generated video — context offset "
            "unknown (assuming gen_start=0). Run "
            "scripts/backfill_alignment_metadata.py to restore exactness."
        )
        exact = False

    spec = AlignmentSpec(
        pnr_frame=int(pnr),
        orig_fps=float(orig_fps),
        gen_fps=float(gen_fps),
        orig_num_frames=int(orig_num_frames),
        gen_num_frames=int(gen_num_frames),
        exact=exact,
        mode=mode,
        gen_start=gen_start,
        pnr_known=pnr_known,
    )
    skip = max(0, int(window_skip_gen_frames))
    if window_skip_s and window_skip_s > 0 and spec.gen_fps > 0:
        skip += int(round(float(window_skip_s) * spec.gen_fps))
    spec.window_skip_gen = skip
    pairs = spec.pairs_for(spec.window_start_gen, None)
    spec.pairs = pairs
    if not pairs:
        logger.warning(
            "Alignment produced no frame pairs (mode=%s, pnr=%d, gen_start=%d, "
            "orig=%d frames, gen=%d frames).",
            spec.mode, spec.pnr_frame, spec.gen_start,
            spec.orig_num_frames, spec.gen_num_frames,
        )
    return spec


# ---------------------------------------------------------------------------
# Aligned views over sequence caches (point tracks, flow, motion, events)
# ---------------------------------------------------------------------------


def pair_index_arrays(
    spec: AlignmentSpec,
    orig_interval: int = 1,
    gen_interval: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """(orig_rows, gen_rows) — aligned row indices into per-frame series.

    ``spec.pairs`` is in native frame indices; series sampled at a
    ``frame_interval`` stride store row ``frame // interval``. Duplicate
    rows (from fps down-mapping) are dropped, keeping the first pair.
    """
    if not spec.pairs:
        z = np.zeros(0, dtype=int)
        return z, z
    arr = np.asarray(spec.pairs, dtype=int)
    o_rows = arr[:, 0] // max(1, int(orig_interval))
    g_rows = arr[:, 1] // max(1, int(gen_interval))
    keep = np.ones(len(o_rows), dtype=bool)
    keep[1:] = (np.diff(o_rows) != 0) | (np.diff(g_rows) != 0)
    return o_rows[keep], g_rows[keep]


def align_timestep_series(
    orig_arr: np.ndarray,
    gen_arr: np.ndarray,
    spec: AlignmentSpec,
    orig_interval: int = 1,
    gen_interval: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Index axis 0 of two per-frame series with the aligned pair rows."""
    orig_arr = np.asarray(orig_arr)
    gen_arr = np.asarray(gen_arr)
    o_rows, g_rows = pair_index_arrays(spec, orig_interval, gen_interval)
    mask = (o_rows < orig_arr.shape[0]) & (g_rows < gen_arr.shape[0])
    o_rows, g_rows = o_rows[mask], g_rows[mask]
    return orig_arr[o_rows], gen_arr[g_rows]


def align_flow_pairs(
    spec: AlignmentSpec,
    orig_pair_idx: List[int],
    gen_pair_idx: List[int],
    orig_interval: int = 1,
    gen_interval: int = 1,
) -> List[Tuple[int, int]]:
    """Match flow entries of the two videos by physical time, not raw index.

    Flow entry ``pair_idx=k`` describes the interval starting at native
    frame ``k * interval``. Returns positions ``(i_orig, i_gen)`` into the
    two input lists whose interval start times coincide (within half the
    coarser frame period). Entries in the generated context (before the
    PNR position) are excluded in ``future_only`` mode.
    """
    if not orig_pair_idx or not gen_pair_idx:
        return []
    o_times = [
        (i, spec.orig_time_s(int(k) * max(1, orig_interval)))
        for i, k in enumerate(orig_pair_idx)
    ]
    g_times = [
        (j, spec.gen_time_s(int(k) * max(1, gen_interval)))
        for j, k in enumerate(gen_pair_idx)
    ]
    os, oe = spec.frame_bounds("orig")
    gs, ge = spec.frame_bounds("gen")
    o_times = [(i, t) for i, t in o_times
               if os <= int(orig_pair_idx[i]) * orig_interval
               and (int(orig_pair_idx[i]) + 1) * orig_interval < oe]
    g_times = [(j, t) for j, t in g_times
               if gs <= int(gen_pair_idx[j]) * gen_interval
               and (int(gen_pair_idx[j]) + 1) * gen_interval < ge]
    o_times.sort(key=lambda it: it[1])
    g_times.sort(key=lambda it: it[1])
    o_period = max(1, orig_interval) / spec.orig_fps if spec.orig_fps > 0 else 0.0
    g_period = max(1, gen_interval) / spec.gen_fps if spec.gen_fps > 0 else 0.0
    tol = max(o_period, g_period) / 2.0 + 1e-9

    matches: List[Tuple[int, int]] = []
    oi = 0
    for j, tg in g_times:
        while oi < len(o_times) - 1 and o_times[oi][1] < tg - tol:
            oi += 1
        best = None
        for cand in (oi - 1, oi, oi + 1):
            if 0 <= cand < len(o_times):
                dt = abs(o_times[cand][1] - tg)
                if dt <= tol and (best is None or dt < best[1]):
                    best = (cand, dt)
        if best is not None:
            matches.append((o_times[best[0]][0], j))
    return matches


def series_start_row(
    spec: AlignmentSpec, side: str, interval: int = 1
) -> int:
    """First row of a per-frame series inside the compared window.

    ``side`` is ``"orig"`` or ``"gen"``. In ``full_video`` mode everything
    is compared, so the start row is 0 on both sides.
    """
    interval = max(1, int(interval))
    # full_video compares everything ONLY when no explicit scored window and no
    # global skip narrow it (agentic CheckContext sets scored_start_gen).
    if (spec.mode == MODE_FULL_VIDEO and spec.window_skip_gen <= 0
            and spec.scored_start_gen is None):
        return 0
    start = (
        spec.orig_compare_start if side == "orig" else spec.window_start_gen
    )
    return int(np.ceil(start / interval))


def slice_motion_post_pnr(
    motion: Dict[str, Any],
    spec: AlignmentSpec,
    side: str = "orig",
    interval: int = 1,
) -> Dict[str, Any]:
    """Clip a ``motion_estimator`` payload to the compared window.

    Per-object per-frame series (``velocities``, ``accelerations``,
    ``speeds``) are sliced at the PNR boundary (original side) or the end
    of the prepended context (generated side). No-op in full_video mode.
    """
    start = series_start_row(spec, side, interval)
    _, end_frame = spec.frame_bounds(side)
    end = int(np.ceil(end_frame / max(1, interval)))
    out = dict(motion)
    sliced_objects: Dict[str, Any] = {}
    for key, obj in (motion.get("object_motion", {}) or {}).items():
        if not isinstance(obj, dict):
            sliced_objects[key] = obj
            continue
        obj = dict(obj)
        for series_key in ("velocities", "accelerations", "speeds",
                           "positions"):
            series = obj.get(series_key)
            if isinstance(series, list) and len(series) > start:
                obj[series_key] = series[start:end]
            elif isinstance(series, list):
                obj[series_key] = []
        sliced_objects[key] = obj
    out["object_motion"] = sliced_objects
    return out


def event_time_s(frame: int, side: str, spec: AlignmentSpec) -> float:
    """Seconds after the PNR for a frame index on either timeline."""
    if side == "orig":
        return spec.orig_time_s(int(frame))
    return spec.gen_time_s(int(frame))


# ---------------------------------------------------------------------------
# Series utilities
# ---------------------------------------------------------------------------


def resample_series(series: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample a (T,) or (T, D) series to n samples."""
    series = np.asarray(series, dtype=np.float64)
    if series.shape[0] == 0 or n <= 0:
        return np.zeros((0,) + series.shape[1:])
    if series.shape[0] == n:
        return series
    src = np.linspace(0.0, 1.0, series.shape[0])
    dst = np.linspace(0.0, 1.0, n)
    if series.ndim == 1:
        return np.interp(dst, src, series)
    return np.stack(
        [np.interp(dst, src, series[:, d]) for d in range(series.shape[1])], axis=1
    )


def dtw_distance(
    a: np.ndarray, b: np.ndarray, band_fraction: float = 0.2
) -> Optional[float]:
    """Normalised DTW distance between two 1-D series (Sakoe-Chiba band).

    Both series are z-scale-free: the caller should pass comparable units.
    Returns mean per-step distance along the optimal path, or None when a
    series is too short.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n, m = a.size, b.size
    if n < 2 or m < 2:
        return None
    band = max(2, int(round(max(n, m) * band_fraction)))
    inf = np.inf
    acc = np.full((n + 1, m + 1), inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        for j in range(j_lo, j_hi + 1):
            cost = abs(a[i - 1] - b[j - 1])
            acc[i, j] = cost + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    if not np.isfinite(acc[n, m]):
        return None
    return float(acc[n, m] / (n + m))


def dtw_path(
    cost: np.ndarray, band_fraction: float = 1.0, open_end: bool = True
) -> Tuple[List[Tuple[int, int]], Optional[float]]:
    """Optimal monotone path through a (n, m) cost matrix (Sakoe-Chiba band).

    Returns ``(path, mean_cost)``: the path as ``(i, j)`` index pairs
    starting at ``(0, 0)`` and the mean cost along it, or ``([], None)``
    when either side has fewer than two rows or the band admits no path.

    ``open_end`` lets the path end anywhere on the last row OR the last
    column (whichever end has the lowest length-normalised cost): a slower
    generation covers only part of the original's future and a faster one
    runs past it, so forcing ``(n-1, m-1)`` would bend the tail of the warp
    to match content that is not there. Used by the tempo estimate
    (agentic §5.6.2) and the tempo-free CLIP trajectory metric.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        return [], None
    n, m = cost.shape
    if n < 2 or m < 2:
        return [], None
    band = max(2, int(round(max(n, m) * float(band_fraction))), abs(n - m) + 1)
    inf = np.inf
    acc = np.full((n + 1, m + 1), inf)
    acc[0, 0] = 0.0
    back = np.zeros((n + 1, m + 1), dtype=np.int8)     # 0 diag, 1 up (i-1), 2 left (j-1)
    for i in range(1, n + 1):
        # keep the band around the diagonal scaled to the two lengths
        centre = int(round((i - 1) * (m - 1) / max(1, n - 1))) + 1
        j_lo = max(1, centre - band)
        j_hi = min(m, centre + band)
        for j in range(j_lo, j_hi + 1):
            c = cost[i - 1, j - 1]
            d, u, l = acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]
            if d <= u and d <= l:
                acc[i, j], back[i, j] = c + d, 0
            elif u <= l:
                acc[i, j], back[i, j] = c + u, 1
            else:
                acc[i, j], back[i, j] = c + l, 2
    end_i, end_j = n, m
    if open_end:
        best = None
        cands = [(n, j) for j in range(2, m + 1)] + [(i, m) for i in range(2, n + 1)]
        for i, j in cands:
            if not np.isfinite(acc[i, j]):
                continue
            score = acc[i, j] / (i + j - 1)              # length-normalised: no bias toward short paths
            if best is None or score < best[0] - 1e-12 or (abs(score - best[0]) <= 1e-12 and (i, j) == (n, m)):
                best = (score, i, j)
        if best is None:
            return [], None
        end_i, end_j = best[1], best[2]
    if not np.isfinite(acc[end_i, end_j]):
        return [], None
    path: List[Tuple[int, int]] = []
    i, j = end_i, end_j
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = back[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path, float(acc[end_i, end_j] / max(1, len(path)))


# ---------------------------------------------------------------------------
# Post-PNR slicing of frame-keyed caches (for the skill sweeper)
# ---------------------------------------------------------------------------


def _filter_frame_dict(frame_dict: Dict[str, Any], pnr: int) -> Dict[str, Any]:
    """Keep only entries with frame index >= pnr, re-keyed from 0."""
    out: Dict[str, Any] = {}
    for k, v in frame_dict.items():
        try:
            fi = int(k)
        except (TypeError, ValueError):
            continue
        if fi >= pnr:
            out[str(fi - pnr)] = v
    return out


def slice_facts_post_pnr(
    facts: Dict[str, Dict[str, Any]], pnr: int, end: Optional[int] = None
) -> Dict[str, Dict[str, Any]]:
    """Restrict an original video's fact bundle to the post-PNR window.

    Frame-keyed structures are filtered and re-indexed to start at 0 so
    verdicts computed on the original window are directly comparable with
    the generated continuation. Sequence-based caches without absolute
    frame keys (point_tracker, optical_flow, motion) are passed through
    unchanged here — the paired axes align those at the metric layer via
    ``pair_index_arrays`` / ``align_flow_pairs`` / ``slice_motion_post_pnr``.
    Skipped entirely in full_video comparison mode (see aggregate.py).
    """
    if end is not None:
        # Clip the right boundary before the existing re-indexing pass.
        # Copy nested structures; original caches are shared across pairs.
        import copy
        facts = copy.deepcopy(facts)
        for data in facts.values():
            if not isinstance(data, dict):
                continue
            for key in ("frame_detections", "frame_relations", "frame_contacts",
                        "frame_depths", "frame_graphs", "camera_poses"):
                if isinstance(data.get(key), dict):
                    data[key] = {k: v for k, v in data[key].items()
                                 if str(k).isdigit() and int(k) < end}
            for key in ("contact_events", "occlusion_events"):
                if isinstance(data.get(key), list):
                    data[key] = [{**ev, "end_frame": min(ev.get("end_frame", 0), end - 1)}
                                 for ev in data[key] if ev.get("start_frame", 0) < end]
            for track in (data.get("tracks", {}) or {}).values():
                track["trajectory"] = [p for p in track.get("trajectory", [])
                                       if p.get("frame", 0) < end]
                for key in ("frames_visible", "frames_occluded"):
                    track[key] = [f for f in track.get(key, []) if f < end]
    if pnr <= 0 and end is None:
        return facts
    out: Dict[str, Dict[str, Any]] = {}
    for tool, data in facts.items():
        if not isinstance(data, dict):
            out[tool] = data
            continue
        data = dict(data)  # shallow copy; we replace filtered sub-dicts
        if tool == "object_detector":
            data["frame_detections"] = _filter_frame_dict(
                data.get("frame_detections", {}), pnr
            )
        elif tool == "object_tracker":
            tracks = {}
            for tid, tr in (data.get("tracks", {}) or {}).items():
                traj = [
                    {**p, "frame": p.get("frame", 0) - pnr}
                    for p in tr.get("trajectory", [])
                    if p.get("frame", 0) >= pnr
                ]
                if not traj:
                    continue
                vis = [f - pnr for f in tr.get("frames_visible", []) if f >= pnr]
                occ = [f - pnr for f in tr.get("frames_occluded", []) if f >= pnr]
                tracks[tid] = {
                    **tr,
                    "trajectory": traj,
                    "frames_visible": vis,
                    "frames_occluded": occ,
                    "first_seen": min(vis) if vis else 0,
                    "last_seen": max(vis) if vis else 0,
                }
            data["tracks"] = tracks
            data["occlusion_events"] = [
                {
                    **ev,
                    "start_frame": max(0, ev.get("start_frame", 0) - pnr),
                    "end_frame": ev.get("end_frame", 0) - pnr,
                }
                for ev in (data.get("occlusion_events", []) or [])
                if ev.get("end_frame", 0) >= pnr
            ]
        elif tool == "spatial_relation":
            frame_rel = _filter_frame_dict(data.get("frame_relations", {}), pnr)
            data["frame_relations"] = frame_rel
            # Recompute the pairwise mode over the post-PNR window.
            counts: Dict[str, Dict[str, int]] = {}
            for rels in frame_rel.values():
                for pair, rel in rels.items():
                    counts.setdefault(pair, {})
                    counts[pair][rel] = counts[pair].get(rel, 0) + 1
            data["pairwise"] = {
                pair: max(rels.items(), key=lambda kv: kv[1])[0]
                for pair, rels in counts.items()
            }
        elif tool == "contact_detector":
            data["frame_contacts"] = _filter_frame_dict(
                data.get("frame_contacts", {}), pnr
            )
            data["contact_events"] = [
                {
                    **ev,
                    "start_frame": max(0, ev.get("start_frame", 0) - pnr),
                    "end_frame": ev.get("end_frame", 0) - pnr,
                }
                for ev in (data.get("contact_events", []) or [])
                if ev.get("end_frame", 0) >= pnr
            ]
        elif tool == "depth_estimator":
            data["frame_depths"] = _filter_frame_dict(
                data.get("frame_depths", {}), pnr
            )
        elif tool == "scene_graph_builder":
            data["frame_graphs"] = _filter_frame_dict(
                data.get("frame_graphs", {}), pnr
            )
        out[tool] = data
    return out
