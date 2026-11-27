"""
Axis B — Semantic fidelity to the original (paired).

Metrics
-------
- ``clip_trajectory_similarity`` : mean cosine similarity between CLIP
  frame embeddings at temporally aligned (original, generated) frames.
  Embeddings come from the cached ``clip_features/features.npy`` matrices
  (L2-normalised rows, one per native frame).
- ``divergence_horizon`` : fraction of the generated clip before the CLIP
  similarity first drops below ``clip_divergence_tau`` for
  ``divergence_patience`` consecutive frames. ``horizon_s`` (seconds after
  the PNR) is reported alongside.
- ``video_caption_agreement`` : content-token F1 between the two
  ``video_captioner`` captions.
- ``frame_caption_agreement`` : mean token F1 between ``frame_captioner``
  captions at aligned frames (sampled every ``caption_stride`` gen frames).
- ``action_keyword_overlap`` : Jaccard overlap of ``action_keywords``.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from evaluation.scoring.common import clamp01, safe_mean, token_f1
from evaluation.scoring.context import VideoPairContext
from evaluation.scoring.horizons import horizon_panel

_DIVERGENCE_TAU_SWEEP = (0.6, 0.7, 0.8, 0.9)


def _first_sustained_drop(
    sims: np.ndarray, tau: float, patience: int
) -> int:
    """Index of the first run of ``patience`` frames below ``tau``."""
    run = 0
    for i, b in enumerate(sims < tau):
        run = run + 1 if b else 0
        if run >= patience:
            return i - patience + 1
    return len(sims)


def feature_rows_in_window(ctx: VideoPairContext, side: str, feats: np.ndarray, interval: int):
    """(rows, seconds-after-PNR on that side's NATIVE clock) of feature rows inside the compared window."""
    lo, hi = ctx.align.frame_bounds(side)
    rows = [r for r in range(feats.shape[0]) if lo <= r * interval < hi]
    if side == "orig":
        times = [ctx.align.orig_time_s(r * interval) for r in rows]
    else:
        times = [ctx.align.gen_time_native_s(r * interval) for r in rows]
    return rows, times


def _clip_trajectory_dtw(ctx: VideoPairContext, orig_feats, gen_feats, o_int: int, g_int: int) -> Dict[str, Any]:
    if orig_feats is None or gen_feats is None:
        return {"score": None, "reason": "clip features missing"}
    o_rows, o_times = feature_rows_in_window(ctx, "orig", orig_feats, o_int)
    g_rows, g_times = feature_rows_in_window(ctx, "gen", gen_feats, g_int)
    if len(o_rows) < 2 or len(g_rows) < 2:
        return {"score": None, "reason": "fewer than two feature rows in the compared window"}
    from evaluation.scoring.alignment import dtw_path
    a = np.asarray(orig_feats[o_rows], dtype=np.float64)
    b = np.asarray(gen_feats[g_rows], dtype=np.float64)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    band = float(ctx.param("tempo_band_fraction", 1.0))
    max_ratio = max(1.0, float(ctx.param("tempo_max_ratio", 3.0)))
    path, mean_cost = dtw_path(1.0 - a @ b.T, band)
    if not path or mean_cost is None:
        return {"score": None, "reason": "no monotone path inside the band"}
    # A frozen or near-static side can "match" one instant of the other for its whole length; the
    # same tempo bound as the estimate rejects such paths (agentic §5.6.2). The bound is on ELAPSED
    # SECONDS on each side, never on row counts: sampling density (fps, extraction interval) is
    # not tempo.
    o_span = o_times[path[-1][0]] - o_times[path[0][0]]
    g_span = g_times[path[-1][1]] - g_times[path[0][1]]
    if o_span <= 1e-9 or g_span <= 1e-9 or not (1.0 / max_ratio <= g_span / o_span <= max_ratio):
        ratio = (g_span / o_span) if o_span > 1e-9 else float("inf")
        return {"score": None, "reason": f"path_tempo_out_of_range:{ratio:.2f}", "path_length": len(path),
                "orig_span_s": o_span, "gen_span_s": g_span}
    sims = np.asarray([float(np.dot(a[i], b[j])) for i, j in path])
    strict = None
    if ctx.align.pairs:
        strict_sims = [float(np.dot(orig_feats[o // o_int], gen_feats[g // g_int])) for o, g in ctx.align.pairs
                       if o // o_int < orig_feats.shape[0] and g // g_int < gen_feats.shape[0]]
        strict = float(np.mean(np.maximum(strict_sims, 0.0))) if strict_sims else None
    # Stasis penalty (review 8): a hovering or frozen continuation stays visually close to the
    # original's early frames and scores a high cosine while nothing happens. Compare how much the
    # two embedding trajectories MOVE over the matched span; a generation that moves less than the
    # original is scaled down by that ratio (a generation that moves more is not rewarded).
    o_lo, o_hi = min(i for i, _ in path), max(i for i, _ in path)
    g_lo, g_hi = min(j for _, j in path), max(j for _, j in path)
    energy_o = float(np.linalg.norm(np.diff(a[o_lo:o_hi + 1], axis=0), axis=1).sum()) if o_hi > o_lo else 0.0
    energy_g = float(np.linalg.norm(np.diff(b[g_lo:g_hi + 1], axis=0), axis=1).sum()) if g_hi > g_lo else 0.0
    stasis = 1.0 if energy_o <= 1e-6 else min(1.0, energy_g / energy_o)
    raw_cos = clamp01(float(np.mean(np.maximum(sims, 0.0))))
    return {
        "score": clamp01(raw_cos * stasis),
        "raw_mean_cosine": raw_cos,
        "stasis_ratio": stasis,
        "trajectory_energy_orig": energy_o, "trajectory_energy_gen": energy_g,
        "mean_cosine_on_path": float(np.mean(sims)),
        "path_mean_cost": mean_cost,
        "path_length": len(path),
        "num_orig_rows": len(o_rows), "num_gen_rows": len(g_rows),
        # open-end path: how much of each side's future the matched span covers
        "orig_coverage": (path[-1][0] + 1) / len(o_rows),
        "gen_coverage": (path[-1][1] + 1) / len(g_rows),
        "path_tempo_ratio": g_span / o_span,      # generated seconds per original second along the path
        "orig_span_s": o_span, "gen_span_s": g_span,
        "strict_mean_cosine": strict,          # the fps-ratio alignment's value: the tempo diagnostic
    }


def _end_state_clip(ctx: VideoPairContext, orig_feats, gen_feats, o_int: int, g_int: int) -> Dict[str, Any]:
    """Cosine between the mean CLIP embeddings of the LAST part of each side's future (review 8):
    did the generation end where the original ended, whatever happened in between."""
    if orig_feats is None or gen_feats is None:
        return {"score": None, "reason": "clip features missing"}
    frac = float(ctx.param("end_state_fraction", 0.25))
    o_rows, _ = feature_rows_in_window(ctx, "orig", orig_feats, o_int)
    g_rows, _ = feature_rows_in_window(ctx, "gen", gen_feats, g_int)
    if len(o_rows) < 2 or len(g_rows) < 2:
        return {"score": None, "reason": "fewer than two feature rows in the compared window"}
    no, ng = max(1, int(np.ceil(frac * len(o_rows)))), max(1, int(np.ceil(frac * len(g_rows))))
    mo = np.asarray(orig_feats[o_rows[-no:]], dtype=np.float64).mean(axis=0)
    mg = np.asarray(gen_feats[g_rows[-ng:]], dtype=np.float64).mean(axis=0)
    nmo, nmg = np.linalg.norm(mo), np.linalg.norm(mg)
    if nmo < 1e-9 or nmg < 1e-9:
        return {"score": None, "reason": "degenerate end-state embedding"}
    cos = float(np.dot(mo, mg) / (nmo * nmg))
    # relative to the original's own start->end change, so a static scene is not a free pass
    first = np.asarray(orig_feats[o_rows[:no]], dtype=np.float64).mean(axis=0)
    nf = np.linalg.norm(first)
    start_end_cos = float(np.dot(first, mo) / (nf * nmo)) if nf > 1e-9 else None
    return {"score": clamp01(cos), "cosine": cos, "orig_start_end_cosine": start_end_cos,
            "rows_orig": no, "rows_gen": ng, "end_fraction": frac}


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    tau = float(ctx.param("clip_divergence_tau", 0.80))
    patience = int(ctx.param("divergence_patience", 3))
    stride = int(ctx.param("caption_stride", 8))

    # -- CLIP trajectory ----------------------------------------------------
    orig_feats = ctx.orig_clip()
    gen_feats = ctx.gen_clip()
    # Feature row t corresponds to native frame t * frame_interval
    # (interval is 1 in the standard pipeline, but honour it regardless).
    o_int = max(1, int(ctx.orig("clip_extractor").get("frame_interval", 1) or 1))
    g_int = max(1, int(ctx.gen("clip_extractor").get("frame_interval", 1) or 1))
    if orig_feats is None or gen_feats is None or not ctx.align.pairs:
        metrics["clip_trajectory_similarity"] = {
            "score": None, "reason": "clip features or alignment missing",
        }
        metrics["divergence_horizon"] = {"score": None}
        metrics["clip_horizon_auc"] = {"score": None}
    else:
        sims = []
        times = []
        gen_frames = []
        for o, g in ctx.align.pairs:
            ro, rg = o // o_int, g // g_int
            if ro < orig_feats.shape[0] and rg < gen_feats.shape[0]:
                sims.append(float(np.dot(orig_feats[ro], gen_feats[rg])))
                times.append(ctx.align.gen_time_s(g))
                gen_frames.append(g)
        if not sims:
            metrics["clip_trajectory_similarity"] = {"score": None}
            metrics["divergence_horizon"] = {"score": None}
            metrics["clip_horizon_auc"] = {"score": None}
        else:
            sims_arr = np.asarray(sims)
            metrics["clip_trajectory_similarity"] = {
                "score": clamp01(float(np.mean(np.maximum(sims_arr, 0.0)))),
                "mean_cosine": float(np.mean(sims_arr)),
                "min_cosine": float(np.min(sims_arr)),
                "num_aligned_frames": len(sims),
            }
            # Divergence is an ANTICIPATION horizon — it only makes sense
            # after the PNR. In full_video mode pairs start at g=0, so
            # without this mask the "horizon" can land inside the copied
            # context and come out negative.
            post = [i for i, t in enumerate(times) if t >= -1e-9]
            sims_post = sims_arr[post] if post else sims_arr[:0]
            frames_post = [gen_frames[i] for i in post]
            # First sustained drop below tau (+ a threshold sweep so the
            # horizon isn't an artifact of a single tau choice).
            if len(sims_post) == 0:
                metrics["divergence_horizon"] = {
                    "score": None, "reason": "no post-PNR aligned frames",
                }
                metrics["clip_horizon_auc"] = {"score": None}
            else:
                horizon_idx = _first_sustained_drop(sims_post, tau, patience)
                horizon_s = (
                    ctx.align.gen_time_s(
                        frames_post[min(horizon_idx, len(frames_post) - 1)]
                    )
                    if horizon_idx < len(sims_post)
                    else min(ctx.align.gen_time_s(ctx.align.frame_bounds("gen")[1]),
                             times[-1] + 1.0 / ctx.align.gen_fps)
                )
                frac = horizon_idx / len(sims_post)
                sweep = {}
                for t_sweep in _DIVERGENCE_TAU_SWEEP:
                    idx = _first_sustained_drop(sims_post, t_sweep, patience)
                    sweep[f"tau_{t_sweep:g}"] = {
                        "horizon_frac": round(idx / len(sims_post), 4),
                        "horizon_s": round(
                            ctx.align.gen_time_s(
                                frames_post[min(idx, len(frames_post) - 1)]
                            ) if idx < len(sims_post)
                            else min(ctx.align.gen_time_s(ctx.align.frame_bounds("gen")[1]),
                                     times[-1] + 1.0 / ctx.align.gen_fps),
                            3,
                        ),
                        "diverged": bool(idx < len(sims_post)),
                    }
                metrics["divergence_horizon"] = {
                    "score": clamp01(frac),
                    "horizon_s": round(horizon_s, 3),
                    "diverged": bool(horizon_idx < len(sims_post)),
                    "right_censored": bool(horizon_idx == len(sims_post)),
                    "tau": tau,
                    "threshold_sweep": sweep,
                }
                # Horizon panel: CLIP similarity means at fixed
                # anticipation horizons + time-weighted AUC over the
                # future window (horizon_panel masks t < 0 itself).
                panel = horizon_panel(np.maximum(sims_arr, 0.0), times)
                metrics["clip_horizon_auc"] = {
                    "score": clamp01(panel["auc"]) if panel["auc"] is not None else None,
                    "per_horizon": panel["horizons"],
                }

    # -- Tempo-free CLIP trajectory agreement (agentic §5.6.1, level S) --------
    # Mean cosine along the best monotone warp between the two futures'
    # feature rows inside the compared window: a slower or faster generation
    # of the same event keeps a high value, a different event does not.
    metrics["clip_trajectory_dtw"] = _clip_trajectory_dtw(ctx, orig_feats, gen_feats, o_int, g_int)
    metrics["end_state_clip_similarity"] = _end_state_clip(ctx, orig_feats, gen_feats, o_int, g_int)

    # -- Video caption --------------------------------------------------------
    orig_vc = ctx.orig("video_captioner")
    gen_vc = ctx.gen("video_captioner")
    metrics["video_caption_agreement"] = {
        "score": token_f1(orig_vc.get("caption", ""), gen_vc.get("caption", "")),
        "method": "token_f1",
    }

    orig_kw = set(k.lower() for k in orig_vc.get("action_keywords", []) or [])
    gen_kw = set(k.lower() for k in gen_vc.get("action_keywords", []) or [])
    if orig_kw and gen_kw:
        union = orig_kw | gen_kw
        metrics["action_keyword_overlap"] = {
            "score": len(orig_kw & gen_kw) / len(union),
            "orig_keywords": sorted(orig_kw),
            "gen_keywords": sorted(gen_kw),
        }
    else:
        # One-sided keyword lists say nothing about agreement — a missing
        # captioner output on either side must drop the metric, not score
        # a hard 0 against every variant.
        metrics["action_keyword_overlap"] = {
            "score": None,
            "orig_keywords": sorted(orig_kw),
            "gen_keywords": sorted(gen_kw),
        }

    # -- Frame captions -------------------------------------------------------
    orig_fc = ctx.orig("frame_captioner").get("frame_captions", {})
    gen_fc = ctx.gen("frame_captioner").get("frame_captions", {})
    if orig_fc and gen_fc and ctx.align.pairs:
        f1s = []
        for o, g in ctx.align.pairs[::max(1, stride)]:
            co = orig_fc.get(str(o), {}).get("caption", "")
            cg = gen_fc.get(str(g), {}).get("caption", "")
            f1 = token_f1(co, cg)
            if f1 is not None:
                f1s.append(f1)
        metrics["frame_caption_agreement"] = {
            "score": safe_mean(f1s),
            "num_sampled": len(f1s),
        }
    else:
        metrics["frame_caption_agreement"] = {"score": None}

    # A whole-clip caption cannot be sliced after extraction. Keep it as
    # a diagnostic but do not mix it into a future-window score.
    complete_clips = all(ctx.align.frame_bounds(side) == (0, n) for side, n in
                         (("orig", ctx.align.orig_num_frames),
                          ("gen", ctx.align.gen_num_frames)))
    if not complete_clips:
        for name in ("video_caption_agreement", "action_keyword_overlap"):
            metrics[name]["whole_clip_score"] = metrics[name].get("score")
            metrics[name].update(score=None, status="missing",
                                 reason="whole-clip summary does not cover exactly the common window")

    return metrics
