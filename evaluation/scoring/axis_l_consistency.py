"""
Axis L — Long-range self-consistency (paired-normalised).

Measures what the inference-time plugins (TeDiO, BachVid, MemAlign)
actually change: whether the GENERATED video stays self-consistent over
time — no identity drift of revisited content across chunk boundaries,
no frame-to-frame flicker — without rewarding a frozen video.

Every metric here is a *match* between a self-similarity statistic of
the generated future and the SAME statistic of the real future: the
original video is the normaliser, not the target. A generation that
drifts MORE than reality (identity wandering, chunk-boundary snaps) is
penalised, and a generation that drifts LESS than reality (static /
frozen output) is penalised symmetrically — unlike SSIM/LPIPS or the
permanence sweeps, this axis cannot be gamed by not moving.

Metrics
-------
- ``clip_longrange_drift_match`` : for each lag in
  ``longrange_lags_s`` (default 1/2/4 s), the mean CLIP cosine between
  frames ``t`` and ``t + lag`` inside the compared window, on each side;
  per-lag score ``exp(-|drift_gen - drift_orig| / longrange_drift_scale)``
  with ``drift = 1 - mean_cos``, averaged over lags with enough samples.
- ``clip_adjacent_jump_match`` : the 5th percentile of the
  short-lag CLIP cosine series (the "worst local jump" — chunk
  boundary snaps and flicker live here), matched between sides with the
  same exponential mapping (``adjacent_jump_scale``). The lag is the
  COARSER side's frame step in seconds, so a 30 fps original and a
  16 fps generation are compared over the same duration (a chunk snap
  is instantaneous — it survives any lag of >= 1 frame).
- ``vjepa2_longrange_drift_match`` : same drift-match construction on
  the windowed V-JEPA 2 embeddings (dynamics persistence). Lags are
  1x and 2x the coarser side's window stride IN SECONDS, converted to
  each side's own window count; a lag is skipped when the two sides'
  realised durations differ by more than 25%.

Every lagged statistic is computed at (near-)equal wall-clock horizons
on both sides — comparing "one row" or "one window" per side would
compare different durations whenever fps, frame_interval or window
stride differ between the original and the generation.

All metrics return None when the needed feature caches are missing or
either side has too few samples inside the compared window.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluation.scoring.alignment import MODE_FULL_VIDEO
from evaluation.scoring.axis_k_vjepa import _stride_seconds, _window_times
from evaluation.scoring.common import safe_mean
from evaluation.scoring.context import VideoPairContext

# Minimum (t, t + lag) sample pairs per side for a lag to count.
_MIN_PAIRS = 4


def _future_rows(
    ctx: VideoPairContext, side: str
) -> Tuple[Optional[np.ndarray], int]:
    """CLIP feature rows inside the compared window for one side.

    Returns ``(features (N, d) or None, frame_interval)``. Rows are a
    contiguous suffix of the cache (frames >= PNR / end of prepended
    context), so lag arithmetic can use plain row offsets.
    """
    if side == "orig":
        feats = ctx.orig_clip()
        meta = ctx.orig("clip_extractor")
        start_frame = ctx.align.orig_compare_start
    else:
        feats = ctx.gen_clip()
        meta = ctx.gen("clip_extractor")
        start_frame = ctx.align.window_start_gen
    if feats is None or feats.shape[0] == 0:
        return None, 1
    interval = max(1, int(meta.get("frame_interval", 1) or 1))
    start_row = int(np.ceil(start_frame / interval))
    if start_row >= feats.shape[0]:
        return None, interval
    _, end_frame = ctx.align.frame_bounds(side)
    return feats[start_row:int(np.ceil(end_frame / interval))], interval


def _lag_cosines(feats: np.ndarray, lag_rows: int) -> Optional[np.ndarray]:
    """Cosines between rows ``r`` and ``r + lag_rows`` (rows L2-normalised)."""
    if lag_rows < 1 or feats.shape[0] <= lag_rows:
        return None
    cos = np.einsum("ij,ij->i", feats[:-lag_rows], feats[lag_rows:])
    return cos if cos.shape[0] >= _MIN_PAIRS else None


def _drift_match(
    drift_gen: float, drift_orig: float, scale: float
) -> float:
    return float(np.exp(-abs(drift_gen - drift_orig) / max(scale, 1e-6)))


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    lags_s = [float(v) for v in ctx.param("longrange_lags_s", [1.0, 2.0, 4.0])]
    drift_scale = float(ctx.param("longrange_drift_scale", 0.10))
    jump_scale = float(ctx.param("adjacent_jump_scale", 0.05))

    # -- CLIP long-range drift match -----------------------------------------
    o_feats, o_int = _future_rows(ctx, "orig")
    g_feats, g_int = _future_rows(ctx, "gen")
    o_fps, g_fps = ctx.align.orig_fps, ctx.align.gen_fps

    if o_feats is None or g_feats is None or o_fps <= 0 or g_fps <= 0:
        reason = "clip features or fps missing in compared window"
        metrics["clip_longrange_drift_match"] = {"score": None, "reason": reason}
        metrics["clip_adjacent_jump_match"] = {"score": None, "reason": reason}
    else:
        per_lag: Dict[str, Any] = {}
        lag_scores: List[float] = []
        for lag_s in lags_s:
            o_lag = max(1, int(round(lag_s * o_fps / o_int)))
            g_lag = max(1, int(round(lag_s * g_fps / g_int)))
            # Realised per-side durations after rounding to whole rows;
            # skip the lag when they diverge (>25%) — a coarse cache
            # cannot represent this horizon comparably.
            lag_s_o = o_lag * o_int / o_fps
            lag_s_g = g_lag * g_int / g_fps
            if abs(lag_s_o - lag_s_g) > 0.25 * max(lag_s_o, lag_s_g):
                per_lag[f"lag_{lag_s:g}s"] = {
                    "score": None,
                    "reason": "realised lags mismatch",
                    "lag_s_orig": round(lag_s_o, 4),
                    "lag_s_gen": round(lag_s_g, 4),
                }
                continue
            o_cos = _lag_cosines(o_feats, o_lag)
            g_cos = _lag_cosines(g_feats, g_lag)
            if o_cos is None or g_cos is None:
                per_lag[f"lag_{lag_s:g}s"] = {"score": None,
                                              "reason": "too few samples"}
                continue
            drift_o = float(1.0 - np.mean(o_cos))
            drift_g = float(1.0 - np.mean(g_cos))
            score = _drift_match(drift_g, drift_o, drift_scale)
            per_lag[f"lag_{lag_s:g}s"] = {
                "score": round(score, 4),
                "drift_orig": round(drift_o, 4),
                "drift_gen": round(drift_g, 4),
                "lag_s_orig": round(lag_s_o, 4),
                "lag_s_gen": round(lag_s_g, 4),
                "num_orig_pairs": int(o_cos.shape[0]),
                "num_gen_pairs": int(g_cos.shape[0]),
            }
            lag_scores.append(score)
        metrics["clip_longrange_drift_match"] = {
            "score": safe_mean(lag_scores),
            "per_lag": per_lag,
            "drift_scale": drift_scale,
        }

        # -- CLIP short-lag jump match -------------------------------------
        # Equal-duration lag: the coarser side's frame step in seconds,
        # so both sides measure change over the same wall-clock span
        # (at 30 fps vs 16 fps a one-row lag would compare 33 ms of real
        # change against 62 ms of generated change).
        step_o = o_int / o_fps
        step_g = g_int / g_fps
        jump_lag_s = max(step_o, step_g)
        o_jump_lag = max(1, int(round(jump_lag_s / step_o)))
        g_jump_lag = max(1, int(round(jump_lag_s / step_g)))
        o_adj = _lag_cosines(o_feats, o_jump_lag)
        g_adj = _lag_cosines(g_feats, g_jump_lag)
        if o_adj is None or g_adj is None:
            metrics["clip_adjacent_jump_match"] = {
                "score": None, "reason": "too few short-lag samples",
            }
        else:
            # 5th percentile = the worst sustained local jumps; chunk
            # boundary snaps and flicker depress it, and the original's
            # own percentile anchors what a real scene cut looks like.
            p5_o = float(np.percentile(o_adj, 5))
            p5_g = float(np.percentile(g_adj, 5))
            metrics["clip_adjacent_jump_match"] = {
                "score": _drift_match(1.0 - p5_g, 1.0 - p5_o, jump_scale),
                "p5_adjacent_cos_orig": round(p5_o, 4),
                "p5_adjacent_cos_gen": round(p5_g, 4),
                "jump_lag_s": round(jump_lag_s, 4),
                "lag_s_orig": round(o_jump_lag * step_o, 4),
                "lag_s_gen": round(g_jump_lag * step_g, 4),
                "jump_scale": jump_scale,
            }

    # -- V-JEPA 2 long-range drift match ---------------------------------------
    ov_feats, ov_times = _window_times(ctx, "orig")
    gv_feats, gv_times = _window_times(ctx, "gen")
    full_video = ctx.align.mode == MODE_FULL_VIDEO

    def _future_windows(feats: np.ndarray, times: List[float]) -> np.ndarray:
        if full_video:
            return feats
        keep = [i for i, t in enumerate(times) if t >= -1e-9]
        return feats[keep] if keep else feats[:0]

    ov = _future_windows(ov_feats, ov_times) if ov_feats.shape[0] else ov_feats
    gv = _future_windows(gv_feats, gv_times) if gv_feats.shape[0] else gv_feats
    if (
        ov.shape[0] < _MIN_PAIRS + 2 or gv.shape[0] < _MIN_PAIRS + 2
        or ov.shape[1] != gv.shape[1]
    ):
        metrics["vjepa2_longrange_drift_match"] = {
            "score": None,
            "reason": "vjepa2 cache missing or too few future windows",
        }
    else:
        # A window stride is a DURATION that differs per side (stride x
        # frame_interval / fps), so "lag 1 window" is not comparable
        # across sides. Anchor the lags at 1x and 2x the coarser side's
        # stride in seconds and convert to each side's own window count.
        stride_o_s = _stride_seconds(ctx, "orig")
        stride_g_s = _stride_seconds(ctx, "gen")
        base_lag_s = max(stride_o_s, stride_g_s)
        per_lag = {}
        lag_scores = []
        for mult in (1, 2):
            lag_s = mult * base_lag_s
            o_lag = max(1, int(round(lag_s / stride_o_s)))
            g_lag = max(1, int(round(lag_s / stride_g_s)))
            lag_s_o = o_lag * stride_o_s
            lag_s_g = g_lag * stride_g_s
            key = f"lag_{lag_s:g}s"
            if abs(lag_s_o - lag_s_g) > 0.25 * max(lag_s_o, lag_s_g):
                per_lag[key] = {
                    "score": None,
                    "reason": "realised lags mismatch",
                    "lag_s_orig": round(lag_s_o, 4),
                    "lag_s_gen": round(lag_s_g, 4),
                }
                continue
            o_cos = _lag_cosines(ov, o_lag)
            g_cos = _lag_cosines(gv, g_lag)
            if o_cos is None or g_cos is None:
                per_lag[key] = {"score": None, "reason": "too few samples"}
                continue
            drift_o = float(1.0 - np.mean(o_cos))
            drift_g = float(1.0 - np.mean(g_cos))
            score = _drift_match(drift_g, drift_o, drift_scale)
            per_lag[key] = {
                "score": round(score, 4),
                "drift_orig": round(drift_o, 4),
                "drift_gen": round(drift_g, 4),
                "lag_s_orig": round(lag_s_o, 4),
                "lag_s_gen": round(lag_s_g, 4),
            }
            lag_scores.append(score)
        metrics["vjepa2_longrange_drift_match"] = {
            "score": safe_mean(lag_scores),
            "per_lag": per_lag,
            "drift_scale": drift_scale,
        }
    return metrics
