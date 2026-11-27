"""
Axis K — V-JEPA 2 embedding distance (paired video-dynamics fidelity).

Consumes the ``vjepa2_extractor`` caches written by pipeline step 21
(phase 6): per-video matrices of windowed V-JEPA 2 clip embeddings.
Where axis B's CLIP metrics compare per-frame appearance, these compare
temporal DYNAMICS — did the generated future evolve the way the real one
did?

Metrics
-------
- ``vjepa2_similarity``   : mean cosine between temporally matched
  original/generated windows within the compared range (windows matched
  by seconds-after-PNR; tolerance = half the window stride).
- ``vjepa2_global_distance`` : cosine between the mean-pooled future
  window embeddings of the two videos.
- ``vjepa2_horizon_auc``  : horizon panel over the matched-window cosine
  series (means at 0.5/1/2/4 s after PNR + time-weighted AUC).

All metrics return None when either side's cache is missing — step 21 is
optional and axis K degrades like any other missing tool cache.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from evaluation.scoring.alignment import MODE_FULL_VIDEO
from evaluation.scoring.common import clamp01, safe_mean
from evaluation.scoring.context import VideoPairContext
from evaluation.scoring.horizons import horizon_panel

_METRIC_NAMES = ("vjepa2_similarity", "vjepa2_global_distance",
                 "vjepa2_horizon_auc")


def _window_times(
    ctx: VideoPairContext, side: str
) -> Tuple[np.ndarray, List[float]]:
    """(features, per-window seconds-after-PNR) for one side.

    Window w starts at sampled row ``start_rows[w]``; its native frame is
    ``start_row * frame_interval``; its anchor time is the window CENTER
    on that side's clock.
    """
    if side == "orig":
        feats = ctx.orig_vjepa2()
        data = ctx.orig("vjepa2_extractor")
        to_time = ctx.align.orig_time_s
    else:
        feats = ctx.gen_vjepa2()
        data = ctx.gen("vjepa2_extractor")
        to_time = ctx.align.gen_time_s
    if feats is None or not data:
        return np.zeros((0, 0)), []
    interval = max(1, int(data.get("frame_interval", 1) or 1))
    window_size = max(1, int(data.get("window_size", 16) or 16))
    starts = data.get("window_start_rows") or []
    stride = max(1, int(data.get("window_stride", 8) or 8))
    if not starts:
        starts = [w * stride for w in range(feats.shape[0])]
    n = min(feats.shape[0], len(starts))
    times = [
        to_time((int(starts[w]) + window_size / 2.0) * interval)
        for w in range(n)
    ]
    lo, hi = ctx.align.frame_bounds(side)
    keep = [w for w in range(n)
            if int(starts[w]) * interval >= lo
            and (int(starts[w]) + window_size) * interval <= hi]
    return feats[keep], [times[w] for w in keep]


def _stride_seconds(ctx: VideoPairContext, side: str) -> float:
    data = ctx.orig("vjepa2_extractor") if side == "orig" \
        else ctx.gen("vjepa2_extractor")
    fps = ctx.align.orig_fps if side == "orig" else ctx.align.gen_fps
    interval = max(1, int(data.get("frame_interval", 1) or 1))
    stride = max(1, int(data.get("window_stride", 8) or 8))
    return stride * interval / fps if fps > 0 else 1.0


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}

    o_feats, o_times = _window_times(ctx, "orig")
    g_feats, g_times = _window_times(ctx, "gen")
    if o_feats.shape[0] == 0 or g_feats.shape[0] == 0 \
            or o_feats.shape[1] != g_feats.shape[1]:
        reason = (
            "vjepa2 cache missing"
            if o_feats.shape[0] == 0 or g_feats.shape[0] == 0
            else "embed_dim mismatch between sides"
        )
        for name in _METRIC_NAMES:
            metrics[name] = {"score": None, "reason": reason}
        return metrics

    full_video = ctx.align.mode == MODE_FULL_VIDEO
    # Windows inside the compared range: everything in full_video mode,
    # future-anchored windows otherwise (centers after the PNR).
    def _in_range(t: float) -> bool:
        return True if full_video else t >= -1e-9

    # Temporal matching: for each generated window in range, the nearest
    # original window by seconds-after-PNR, within half a stride.
    tol = max(_stride_seconds(ctx, "orig"), _stride_seconds(ctx, "gen")) / 2.0
    tol += 1e-9
    o_order = sorted(
        (i for i, t in enumerate(o_times) if _in_range(t)),
        key=lambda i: o_times[i],
    )
    sims: List[float] = []
    sim_times: List[float] = []
    oi = 0
    for j in sorted(
        (j for j, t in enumerate(g_times) if _in_range(t)),
        key=lambda j: g_times[j],
    ):
        tg = g_times[j]
        while oi < len(o_order) - 1 and o_times[o_order[oi]] < tg - tol:
            oi += 1
        best = None
        for cand in (oi - 1, oi, oi + 1):
            if 0 <= cand < len(o_order):
                dt = abs(o_times[o_order[cand]] - tg)
                if dt <= tol and (best is None or dt < best[1]):
                    best = (o_order[cand], dt)
        if best is not None:
            sims.append(float(np.dot(o_feats[best[0]], g_feats[j])))
            sim_times.append(tg)

    if sims:
        sims_arr = np.asarray(sims)
        entry: Dict[str, Any] = {
            "score": clamp01(float(np.mean(np.maximum(sims_arr, 0.0)))),
            "mean_cosine": float(np.mean(sims_arr)),
            "min_cosine": float(np.min(sims_arr)),
            "num_matched_windows": len(sims),
        }
        if full_video:
            future = [s for s, t in zip(sims, sim_times) if t >= -1e-9]
            if future:
                entry["future_mean_cosine"] = float(np.mean(future))
        metrics["vjepa2_similarity"] = entry
        panel = horizon_panel(np.maximum(sims_arr, 0.0), sim_times)
        metrics["vjepa2_horizon_auc"] = {
            "score": clamp01(panel["auc"]) if panel["auc"] is not None else None,
            "per_horizon": panel["horizons"],
        }
    else:
        metrics["vjepa2_similarity"] = {
            "score": None, "reason": "no temporally matched windows",
        }
        metrics["vjepa2_horizon_auc"] = {"score": None}

    # Global future-direction agreement: cosine of mean-pooled future
    # windows (all windows in full_video mode still restrict to the
    # future here — the copied context would trivially inflate it).
    o_future = [o_feats[i] for i, t in enumerate(o_times) if t >= -1e-9]
    g_future = [g_feats[j] for j, t in enumerate(g_times) if t >= -1e-9]
    if o_future and g_future:
        mo = np.mean(o_future, axis=0)
        mg = np.mean(g_future, axis=0)
        no, ng = np.linalg.norm(mo), np.linalg.norm(mg)
        if no > 1e-9 and ng > 1e-9:
            cos = float(np.dot(mo, mg) / (no * ng))
            metrics["vjepa2_global_distance"] = {
                "score": clamp01(cos),
                "cosine": cos,
                "num_orig_windows": len(o_future),
                "num_gen_windows": len(g_future),
            }
        else:
            metrics["vjepa2_global_distance"] = {"score": None}
    else:
        metrics["vjepa2_global_distance"] = {
            "score": None, "reason": "no future windows on one side",
        }
    return metrics
