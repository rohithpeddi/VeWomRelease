"""
Tempo estimate and warp (setup/AGENTIC_EVALUATION.md §5.6.2).

A generation can play the same event slower or faster than the original.
This module estimates, deterministically from caches, how the generated
future is stretched relative to the original:

* a monotone warp path from DTW over the CLIP frame-feature trajectories
  of the two compared futures (cosine cost, Sakoe-Chiba band);
* matched contact-event onsets (same object pair, chronological) that the
  path is forced through;
* a scalar tempo ratio ``r = duration_gen / duration_orig`` over the
  matched span and the residual ``gap_s`` = mean |w(t) − linear(t)|.

The ratio is clipped to ``[1/max_ratio, max_ratio]`` and the path cost to
``max_cost``; outside those bounds the estimate is ``out_of_range`` and no
warp is used (§5.6.2: a warp can be stretched to make almost anything
align; the cap and the reported gap are what stop that). The estimate is
candidate-specific, computed in Phase B, never in Phase A.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evaluation.agentic.schema import TEMPO_ESTIMATED, TEMPO_NONE, TEMPO_OUT_OF_RANGE, TempoEstimate
from evaluation.scoring.alignment import dtw_path
from evaluation.scoring.common import canonical_label, norm_label
from evaluation.scoring.context import VideoPairContext

TEMPO_VERSION = "tempo_v1"


# --------------------------------------------------------------------------
# feature trajectories
# --------------------------------------------------------------------------


def _rows_and_times(ctx: VideoPairContext, side: str, feats: np.ndarray, interval: int) -> Tuple[List[int], List[float]]:
    lo, hi = ctx.align.frame_bounds(side)
    rows = [r for r in range(feats.shape[0]) if lo <= r * interval < hi]
    if side == "orig":
        times = [ctx.align.orig_time_s(r * interval) for r in rows]
    else:
        times = [ctx.align.gen_time_native_s(r * interval) for r in rows]
    return rows, times


def _trajectories(ctx: VideoPairContext, source: str) -> Tuple[Optional[np.ndarray], List[float], Optional[np.ndarray], List[float], str]:
    """(orig feats, orig times, gen feats, gen times, reason) inside the compared window, native clocks."""
    if source == "vjepa2_extractor":
        from evaluation.scoring.axis_k_vjepa import _window_times
        o_feats, o_times = _window_times(ctx, "orig")
        g_feats, g_times = _window_times(ctx, "gen")
        if o_feats.shape[0] == 0 or g_feats.shape[0] == 0:
            return None, [], None, [], "vjepa2 features missing"
        # _window_times reports generated centres on the possibly-warped clock; the base context is unwarped
        return o_feats, list(o_times), g_feats, list(g_times), ""
    o = ctx.orig_clip()
    g = ctx.gen_clip()
    if o is None or g is None:
        return None, [], None, [], "clip features missing"
    o_int = max(1, int(ctx.orig("clip_extractor").get("frame_interval", 1) or 1))
    g_int = max(1, int(ctx.gen("clip_extractor").get("frame_interval", 1) or 1))
    o_rows, o_times = _rows_and_times(ctx, "orig", o, o_int)
    g_rows, g_times = _rows_and_times(ctx, "gen", g, g_int)
    if len(o_rows) < 3 or len(g_rows) < 3:
        return None, [], None, [], "fewer than three feature rows in the compared window"
    return o[o_rows], o_times, g[g_rows], g_times, ""


# --------------------------------------------------------------------------
# event anchors
# --------------------------------------------------------------------------


def event_anchors(ctx: VideoPairContext) -> List[Tuple[float, float]]:
    """Matched contact onsets (t_orig_s, t_gen_native_s): one per class pair whose contact BEGINS
    exactly once on each side of the compared window.

    Anchors are forced breakpoints of the warp (``merge_anchors``), so they must be unambiguous.
    The detector writes one entry per sampled frame and flickers, so the raw ``contact_events``
    list holds dozens of "onsets" per pair; pairing the i-th original entry with the i-th generated
    one (the first pilot's rule) pulled the warp to a 2.4x tempo on OOPS 6369 the moment the frame
    keys were repaired and those entries fell inside the window. Onsets are therefore read from the
    merged spans of the semantic level (``_contacts_in``: flicker merged, carried-over contacts are
    not onsets) and a pair with more than one onset on either side is skipped.
    """
    from evaluation.scoring.axis_e_relational import _contacts_in, _semantic_params
    P = _semantic_params(ctx)
    ocs, oce = ctx.align.frame_bounds("orig")
    gcs, gce = ctx.align.frame_bounds("gen")
    o = _contacts_in(ctx, "orig", ocs, oce, max(1, int(round(P["min_contact_s"] * ctx.align.orig_fps))),
                     max(1, int(round(P["merge_gap_s"] * ctx.align.orig_fps))))
    g = _contacts_in(ctx, "gen", gcs, gce, max(1, int(round(P["min_contact_s"] * ctx.align.gen_fps))),
                     max(1, int(round(P["merge_gap_s"] * ctx.align.gen_fps))))
    if o is None or g is None or o == "flood" or g == "flood":
        return []
    (o, _), (g, _) = o, g

    def unique_onsets(spans, to_time) -> Dict[Tuple[str, ...], float]:
        by_pair: Dict[Tuple[str, ...], List[float]] = {}
        for pair, s, _e, new in spans:
            if new:
                by_pair.setdefault(tuple(pair), []).append(float(to_time(int(s))))
        return {p: ts[0] for p, ts in by_pair.items() if len(ts) == 1}

    orig = unique_onsets(o, ctx.align.orig_time_s)
    gen = unique_onsets(g, ctx.align.gen_time_native_s)
    return sorted((orig[p], gen[p]) for p in set(orig) & set(gen))


# --------------------------------------------------------------------------
# knots
# --------------------------------------------------------------------------


def _collapse(path: Sequence[Tuple[int, int]], o_times: Sequence[float], g_times: Sequence[float]) -> List[Tuple[float, float]]:
    """One point per original row: the MEAN generated time of the path cells on that row.

    A DTW path lives on integer rows, so a raw path point carries a half-frame error on each
    side; averaging the cells of a row removes the staircase (a uniform 2x slowdown yields knots
    of slope exactly 2), which matters because dynamics metrics use the LOCAL warp slope.
    """
    by_row: Dict[int, List[float]] = {}
    for i, j in path:
        by_row.setdefault(int(i), []).append(float(g_times[j]))
    return [(float(o_times[i]), float(np.mean(ts))) for i, ts in sorted(by_row.items())]


def _monotone(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for to, tg in sorted(points):
        if out and (to <= out[-1][0] + 1e-9 or tg <= out[-1][1] + 1e-9):
            continue
        out.append((float(to), float(tg)))
    return out


def _dp_breakpoints(pts: Sequence[Tuple[float, float]], lo: int, hi: int, eps: float, out: List[int]) -> None:
    """Douglas-Peucker on the warp polyline (vertical distance in generated seconds)."""
    if hi - lo < 2:
        return
    (x0, y0), (x1, y1) = pts[lo], pts[hi]
    slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 0.0
    worst, worst_d = -1, eps
    for k in range(lo + 1, hi):
        d = abs(pts[k][1] - (y0 + slope * (pts[k][0] - x0)))
        if d > worst_d:
            worst, worst_d = k, d
    if worst >= 0:
        _dp_breakpoints(pts, lo, worst, eps, out)
        out.append(worst)
        _dp_breakpoints(pts, worst, hi, eps, out)


def _fit(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Least-squares (slope, intercept) of t_gen on t_orig; endpoints when fewer than three points."""
    xs = np.asarray([p[0] for p in pts]); ys = np.asarray([p[1] for p in pts])
    if xs.size < 3 or np.ptp(xs) < 1e-9:
        slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0]) if np.ptp(xs) > 1e-9 else 1.0
        return float(slope), float(ys[0] - slope * xs[0])
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def simplify_warp(points: Sequence[Tuple[float, float]], anchors: Sequence[Tuple[float, float]],
                  tolerance_s: float) -> List[Tuple[float, float]]:
    """Piecewise-linear knots from per-row path points: straight segments wherever the path
    stays within ``tolerance_s`` of a line, each refitted by least squares.

    Integer-row DTW points carry a half-frame error each; a local slope read between two
    raw points amplifies that to +-10%. Fitting each straight run over all its points gives a
    uniform slowdown an exact slope while a real change of tempo keeps its breakpoint. Matched
    event onsets (``anchors``) are forced breakpoints.
    """
    pts = _monotone(merge_anchors(list(points), anchors))
    if len(pts) < 3:
        return pts
    anchor_set = {(round(a, 6), round(b, 6)) for a, b in anchors}
    forced = [k for k, p in enumerate(pts) if (round(p[0], 6), round(p[1], 6)) in anchor_set]
    bounds = sorted(set([0, len(pts) - 1] + forced))
    breaks: List[int] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        _dp_breakpoints(pts, lo, hi, max(1e-6, tolerance_s), breaks)
    bp = sorted(set(bounds + breaks))
    fits = [_fit(pts[a:b + 1]) for a, b in zip(bp[:-1], bp[1:])]
    knots: List[Tuple[float, float]] = []
    for k, idx in enumerate(bp):
        x = pts[idx][0]
        if k == 0:
            y = fits[0][0] * x + fits[0][1]
        elif k == len(bp) - 1:
            y = fits[-1][0] * x + fits[-1][1]
        else:
            y = 0.5 * ((fits[k - 1][0] * x + fits[k - 1][1]) + (fits[k][0] * x + fits[k][1]))
        knots.append((float(x), float(y)))
    return _monotone(knots)


def _thin(points: Sequence[Tuple[float, float]], spacing: float) -> List[Tuple[float, float]]:
    """Strictly monotone knots at roughly ``spacing`` seconds on the original clock (first and last kept)."""
    out: List[Tuple[float, float]] = []
    for k, (to, tg) in enumerate(points):
        last = k == len(points) - 1
        if not out:
            out.append((to, tg))
            continue
        if to <= out[-1][0] + 1e-9 or tg <= out[-1][1] + 1e-9:
            if last and len(out) >= 2:
                out[-1] = (max(to, out[-1][0]), max(tg, out[-1][1]))
            continue
        if last or to - out[-1][0] >= spacing:
            out.append((to, tg))
    return out


def merge_anchors(knots: Sequence[Tuple[float, float]], anchors: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Force the path through the anchors: anchors win, DTW knots that break monotonicity are dropped."""
    if not anchors:
        return list(knots)
    kept_anchors: List[Tuple[float, float]] = []
    for a in sorted(anchors):
        if not kept_anchors or (a[0] > kept_anchors[-1][0] + 1e-9 and a[1] > kept_anchors[-1][1] + 1e-9):
            kept_anchors.append(a)
    out: List[Tuple[float, float]] = []
    ai = 0
    for kn in sorted(knots):
        while ai < len(kept_anchors) and kept_anchors[ai][0] <= kn[0]:
            a = kept_anchors[ai]
            while out and (out[-1][0] >= a[0] - 1e-9 or out[-1][1] >= a[1] - 1e-9):
                out.pop()
            out.append(a)
            ai += 1
        if out and (kn[0] <= out[-1][0] + 1e-9 or kn[1] <= out[-1][1] + 1e-9):
            continue
        if ai < len(kept_anchors) and (kn[1] >= kept_anchors[ai][1] - 1e-9):
            continue                                        # would overtake the next anchor
        out.append(kn)
    while ai < len(kept_anchors):
        a = kept_anchors[ai]
        while out and (out[-1][0] >= a[0] - 1e-9 or out[-1][1] >= a[1] - 1e-9):
            out.pop()
        out.append(a)
        ai += 1
    return out


def _sha(knots: Sequence[Tuple[float, float]], cfg: Dict[str, Any]) -> str:
    payload = {"version": TEMPO_VERSION, "knots": [[round(a, 4), round(b, 4)] for a, b in knots], "config": cfg}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# estimate
# --------------------------------------------------------------------------


def estimate_tempo(ctx: VideoPairContext, cfg: Dict[str, Any]) -> TempoEstimate:
    """Tempo of the generated future relative to the original (§5.6.2).

    ``ctx`` is the UNWARPED pair context over the compared window. ``cfg``
    comes from ``Manifests.tempo_cfg()``.
    """
    cfg = dict(cfg or {})
    max_ratio = max(1.0, float(cfg.get("max_ratio", 3.0)))
    max_cost = float(cfg.get("max_cost", 0.5))
    band = float(cfg.get("band_fraction", 1.0))
    spacing = float(cfg.get("knot_spacing_s", 0.25))
    tolerance = float(cfg.get("knot_tolerance_s", 0.06))
    min_span = float(cfg.get("min_span_s", 0.5))
    source = str(cfg.get("source", "clip_extractor"))
    est = TempoEstimate(status=TEMPO_NONE, source=source, config=cfg)

    # each side's COMPLETE future, unwarped: the estimate must see the whole original even when
    # the generation is shorter or faster (§5.6.1 independent bounds)
    import copy as _copy
    ctx = _copy.copy(ctx)
    ctx.align = _copy.copy(ctx.align)
    ctx.align.independent_bounds = True
    ctx.align.warp_knots = None

    o_feats, o_times, g_feats, g_times, reason = _trajectories(ctx, source)
    anchors = event_anchors(ctx)
    est.anchors = [[a, b] for a, b in anchors]
    if o_feats is None or g_feats is None:
        if len(anchors) >= 2:
            knots = _thin(anchors, 0.0)                      # events alone: a coarse warp
            est.source = "events"
        else:
            est.reason = reason or "no trajectory"
            return est
    else:
        a = np.asarray(o_feats, dtype=np.float64)
        b = np.asarray(g_feats, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
            est.reason = "feature dimension mismatch"
            return est
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
        path, mean_cost = dtw_path(1.0 - a @ b.T, band)
        if not path or mean_cost is None:
            est.reason = "no monotone path inside the band"
            return est
        est.cost = float(mean_cost)
        knots = simplify_warp(_collapse(path, o_times, g_times), anchors, tolerance)
    if len(knots) < 2:
        est.reason = "degenerate path"
        return est
    est.knots = [[a, b] for a, b in knots]
    span_o = knots[-1][0] - knots[0][0]
    span_g = knots[-1][1] - knots[0][1]
    if span_o < min_span or span_g <= 1e-9:
        est.reason = f"matched span {span_o:.2f}s below min_span_s"
        est.status = TEMPO_OUT_OF_RANGE
        return est
    ratio = span_g / span_o
    est.ratio = float(ratio)
    t0o, t0g = knots[0]
    est.gap_s = float(np.mean([abs(tg - (t0g + ratio * (to - t0o))) for to, tg in knots]))
    est.sha256 = _sha(knots, cfg)
    if not (1.0 / max_ratio <= ratio <= max_ratio):
        est.status, est.reason = TEMPO_OUT_OF_RANGE, f"ratio {ratio:.2f} outside [1/{max_ratio:g}, {max_ratio:g}]"
        return est
    if est.cost is not None and est.cost > max_cost:
        est.status, est.reason = TEMPO_OUT_OF_RANGE, f"path cost {est.cost:.3f} above max_cost {max_cost:g}"
        return est
    est.status = TEMPO_ESTIMATED
    return est


def warp_knots(est: Optional[TempoEstimate]) -> Optional[List[Tuple[float, float]]]:
    """Knots for ``AlignmentSpec.with_warp`` when the estimate is usable, else None."""
    if est is None or not est.usable:
        return None
    return [(float(a), float(b)) for a, b in est.knots]
