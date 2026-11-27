"""
Axis D — Dynamics fidelity (paired motion / camera / pose).

Reuses the established per-object comparisons from ``evaluation.run_compare``
(point-track similarity, optical-flow consistency) and adds 3D scene-flow
agreement, per-object motion-profile correlation, camera trajectory
agreement and human-pose fidelity.

Notes on units: optical/scene-flow magnitudes are per frame-pair, so when
the two videos run at different fps the magnitudes are rescaled to
per-second before the ratio is taken. ``motion_estimator`` speeds use each
video's NATIVE fps (px/s), so they do NOT cancel when the two sides differ
in fps — and all pixel-space quantities here assume the two videos share
the same resolution (see ``VideoPairContext.geometry_match``).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from evaluation.run_compare import (
    compute_flow_consistency,
    compute_track_similarity,
)
from evaluation.scoring.alignment import (
    align_flow_pairs,
    dtw_distance,
    pair_index_arrays,
    resample_series,
    series_start_row,
    slice_motion_post_pnr,
)
from evaluation.scoring.common import (
    bbox_diag,
    bbox_iou,
    clamp01,
    cosine_to_unit,
    greedy_match,
    norm_label,
    pearson,
    ratio_score,
    rekey_by_label,
    safe_mean,
)
from evaluation.scoring.context import VideoPairContext


def _rekeyed(data: Dict[str, Any], key: str) -> Dict[str, Any]:
    return {key: rekey_by_label(data.get(key, {}) or {})}


# ---------------------------------------------------------------------------
# Tempo warp: generated RATES on the original clock (agentic §5.6.3)
# ---------------------------------------------------------------------------
# A warp changes frame correspondence but not cached rates: velocities, flow
# magnitudes and camera translations are per GENERATED second. Each generated
# entry is rescaled by the LOCAL slope of the warp at its own moment
# (``AlignmentSpec.local_tempo``), never by the span average — a generation
# that is slow for one second and normal afterwards is not uniformly slow.


def _gen_local_tempo(ctx: VideoPairContext, gen_frame: float) -> float:
    if not ctx.align.warped:
        return 1.0
    return ctx.align.local_tempo(ctx.align.gen_time_s(int(round(gen_frame))))


def _scale_entry(entry: Dict[str, Any], k: float, vec_keys=("mean_flow", "mean_scene_flow"),
                 mag_keys=("mean_magnitude",)) -> Dict[str, Any]:
    if k == 1.0:
        return entry
    out = dict(entry)
    for key in vec_keys:
        v = out.get(key)
        if isinstance(v, (list, tuple)) and v:
            out[key] = [float(x) * k for x in v]
    for key in mag_keys:
        if out.get(key) is not None:
            out[key] = float(out[key]) * k
    return out


def _tempo_scaled_gen_flow(ctx: VideoPairContext, fl: Dict[str, Any], interval: int,
                           series_key: str = "flow_time_series") -> Dict[str, Any]:
    """Copy of a generated flow / scene-flow cache with every entry on the original clock."""
    if not ctx.align.warped:
        return fl
    out = dict(fl)
    for coll in ("object_flows", "object_scene_flows"):
        objs = fl.get(coll)
        if not isinstance(objs, dict):
            continue
        new_objs = {}
        for key, obj in objs.items():
            if not isinstance(obj, dict):
                new_objs[key] = obj
                continue
            series = obj.get(series_key) or []
            scaled = [_scale_entry(e, _gen_local_tempo(ctx, e.get("pair_idx", i) * interval))
                      for i, e in enumerate(series)]
            new_objs[key] = {**obj, series_key: scaled}
        out[coll] = new_objs
    glob = fl.get("global_flow_time_series")
    if isinstance(glob, list):
        out["global_flow_time_series"] = [_scale_entry(e, _gen_local_tempo(ctx, e.get("pair_idx", i) * interval))
                                          for i, e in enumerate(glob)]
    return out


def _speeds_on_orig_clock(ctx: VideoPairContext, mo: Dict[str, Any], side: str, start_row: int,
                          interval: int) -> Dict[str, Any]:
    """label -> (times on the original clock, speed px per ORIGINAL second) for a sliced motion cache."""
    out: Dict[str, Any] = {}
    for lbl, obj in mo.items():
        v = np.array(obj.get("velocities", []))
        if v.ndim != 2 or v.shape[0] == 0:
            continue
        speed = np.linalg.norm(v, axis=1)
        frames = [(start_row + r) * interval for r in range(v.shape[0])]
        if side == "orig":
            times = np.asarray([ctx.align.orig_time_s(f) for f in frames])
        else:
            times = np.asarray([ctx.align.gen_time_s(f) for f in frames])
            if ctx.align.warped:
                speed = speed * np.asarray([ctx.align.local_tempo(t) for t in times])
        out[lbl] = (times, speed)
    return out


def _gen_speed_at(o_times: np.ndarray, g_times: np.ndarray, g_speed: np.ndarray) -> np.ndarray:
    """Generated speed sampled at the original rows' moments (both on the original clock)."""
    if g_times.size == 1:
        return np.full(o_times.shape, float(g_speed[0]))
    order = np.argsort(g_times)
    return np.interp(o_times, g_times[order], g_speed[order])


# COCO-17 keypoint sigmas (nose..ankles) for OKS.
_COCO_SIGMAS = np.array([
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
])


def _trajectory_errors(
    ctx: VideoPairContext,
    orig_pt: Dict[str, Any],
    gen_pt: Dict[str, Any],
    o_rows: np.ndarray,
    g_rows: np.ndarray,
    image_diag: Any,
) -> Dict[str, Any]:
    """Normalised ADE/FDE of per-object centroid trajectories.

    Trajectories are shape-relative (anchored at each object's first
    compared position) so absolute placement offsets — already measured by
    geometric_agreement — don't double-count here.
    """
    ade_scale = float(ctx.param("ade_scale", 0.1))
    diag = float(image_diag or 1000.0)
    o_objs = orig_pt.get("object_tracks", {}) or {}
    g_objs = gen_pt.get("object_tracks", {}) or {}
    ades: List[float] = []
    fdes: List[float] = []
    for lbl in set(o_objs) & set(g_objs):
        op = np.array(o_objs[lbl].get("tracks", []))
        gp = np.array(g_objs[lbl].get("tracks", []))
        if op.ndim != 3 or gp.ndim != 3 or op.size == 0 or gp.size == 0:
            continue
        if o_rows.size:
            mask = (o_rows < op.shape[0]) & (g_rows < gp.shape[0])
            oi, gi = o_rows[mask], g_rows[mask]
            if oi.size < 2:
                continue
            co, cg = op[oi].mean(axis=1), gp[gi].mean(axis=1)  # (T, 2)
        else:
            t = min(op.shape[0], gp.shape[0])
            if t < 2:
                continue
            co, cg = op[:t].mean(axis=1), gp[:t].mean(axis=1)
        co = co - co[0]
        cg = cg - cg[0]
        errs = np.linalg.norm(co - cg, axis=1) / diag
        ades.append(float(errs.mean()))
        fdes.append(float(errs[-1]))
    ade, fde = safe_mean(ades), safe_mean(fdes)
    return {
        "ade_2d": {
            "score": float(np.exp(-ade / ade_scale)) if ade is not None else None,
            "ade_frac_of_diag": ade,
            "num_objects": len(ades),
        },
        "fde_2d": {
            "score": float(np.exp(-fde / ade_scale)) if fde is not None else None,
            "fde_frac_of_diag": fde,
            "num_objects": len(fdes),
        },
    }


def _flow_error_split(
    ctx: VideoPairContext,
    orig_fl: Dict[str, Any],
    gen_fl: Dict[str, Any],
    pair_map_fn,
) -> Dict[str, Any]:
    """Direction and magnitude components of flow agreement, reported
    separately (flow_consistency blends them)."""
    o_objs = orig_fl.get("object_flows", {}) or {}
    g_objs = gen_fl.get("object_flows", {}) or {}
    ang_scores: List[float] = []
    ang_errs: List[float] = []
    mag_scores: List[float] = []
    for lbl in set(o_objs) & set(g_objs):
        o_series = o_objs[lbl].get("flow_time_series", []) or []
        g_series = g_objs[lbl].get("flow_time_series", []) or []
        if not o_series or not g_series:
            continue
        matched = pair_map_fn(
            [e.get("pair_idx", i) for i, e in enumerate(o_series)],
            [e.get("pair_idx", i) for i, e in enumerate(g_series)],
        )
        for i, j in matched:
            o, c = o_series[i], g_series[j]
            fo = np.array(o.get("mean_flow", [0, 0]), dtype=float)
            fg = np.array(c.get("mean_flow", [0, 0]), dtype=float)
            no, ng = np.linalg.norm(fo), np.linalg.norm(fg)
            if no > 1e-9 and ng > 1e-9:
                cos = float(np.clip(np.dot(fo, fg) / (no * ng), -1.0, 1.0))
                ang_scores.append(cosine_to_unit(cos))
                ang_errs.append(float(np.arccos(cos)))
            # generated entries were already put on the original clock (local tempo) by the caller
            mo = float(o.get("mean_magnitude", 0.0)) * ctx.align.orig_fps / ctx.tool_interval("orig", "optical_flow_estimator")
            mg = float(c.get("mean_magnitude", 0.0)) * ctx.align.gen_fps / ctx.tool_interval("gen", "optical_flow_estimator")
            mag_scores.append(ratio_score(mo, mg))
    return {
        "flow_angular_error": {
            "score": safe_mean(ang_scores),
            "mean_angular_rad": safe_mean(ang_errs),
            "num_steps": len(ang_scores),
        },
        "flow_magnitude_ratio": {
            "score": safe_mean(mag_scores),
            "num_steps": len(mag_scores),
        },
    }


def _scene_flow_per_step(
    ctx: VideoPairContext,
    orig_sf: Dict[str, Any],
    gen_sf: Dict[str, Any],
    o_interval: int,
    g_interval: int,
) -> Dict[str, Any]:
    """Per-aligned-step 3D scene-flow EPE and angular error.

    The existing scene_flow_agreement compares whole-clip mean vectors,
    which cancels back-and-forth motion; these compare step-by-step.
    """
    epe_scores: List[float] = []
    rel_epes: List[float] = []
    ang_scores: List[float] = []
    for lbl in set(orig_sf) & set(gen_sf):
        o_series = orig_sf[lbl].get("scene_flow_time_series", []) or []
        g_series = gen_sf[lbl].get("scene_flow_time_series", []) or []
        if not o_series or not g_series:
            continue
        matched = align_flow_pairs(
            ctx.align,
            [e.get("pair_idx", i) for i, e in enumerate(o_series)],
            [e.get("pair_idx", i) for i, e in enumerate(g_series)],
            orig_interval=o_interval, gen_interval=g_interval,
        )
        for i, j in matched:
            vo = np.array(o_series[i].get("mean_scene_flow") or [], dtype=float)
            vg = np.array(g_series[j].get("mean_scene_flow") or [], dtype=float)
            if vo.size != 3 or vg.size != 3:
                continue
            # per-second units so differing fps don't bias magnitudes (generated entries already
            # on the original clock, local tempo)
            vo_s = vo * ctx.align.orig_fps / o_interval
            vg_s = vg * ctx.align.gen_fps / g_interval
            no, ng = np.linalg.norm(vo_s), np.linalg.norm(vg_s)
            epe = float(np.linalg.norm(vo_s - vg_s))
            scale = max(no, ng, 1e-9)
            rel = epe / scale
            rel_epes.append(rel)
            epe_scores.append(float(np.exp(-rel)))
            if no > 1e-9 and ng > 1e-9:
                cos = float(np.clip(np.dot(vo_s, vg_s) / (no * ng), -1.0, 1.0))
                ang_scores.append(cosine_to_unit(cos))
    return {
        "scene_flow_epe": {
            "score": safe_mean(epe_scores),
            "mean_relative_epe": safe_mean(rel_epes),
            "num_steps": len(epe_scores),
        },
        "scene_flow_angular": {
            "score": safe_mean(ang_scores),
            "num_steps": len(ang_scores),
        },
    }


def _motion_profile_errors(
    ctx: VideoPairContext,
    o_profiles: Dict[str, Any],
    g_profiles: Dict[str, Any],
) -> Dict[str, Any]:
    """Speed/acceleration MAE (scale-normalised), jerk and path-length
    ratios over the compared window.

    Both profiles are (times, speed) on the ORIGINAL clock
    (``_speeds_on_orig_clock``): the generated speed is sampled at the
    original rows' moments through the warp and rescaled by the local tempo,
    so a replay of the same motion at any (piecewise) speed compares equal.
    """
    tempo = ctx.align.tempo_ratio
    speed_maes: List[float] = []
    accel_maes: List[float] = []
    jerk_ratios: List[float] = []
    path_ratios: List[float] = []
    for lbl in set(o_profiles) & set(g_profiles):
        o_times, o_speed = o_profiles[lbl]
        g_times, g_speed = g_profiles[lbl]
        if o_speed.size < 4 or g_speed.size < 4:
            continue
        o_rs = o_speed
        g_rs = _gen_speed_at(o_times, g_times, g_speed)
        scale = max(float(np.mean(o_rs)), float(np.mean(g_rs)), 1e-6)
        speed_maes.append(float(np.mean(np.abs(o_rs - g_rs))) / scale)
        o_acc, g_acc = np.diff(o_rs), np.diff(g_rs)
        # accelerations below a few percent of the speed per step are noise (interpolation,
        # tracker jitter), not a profile: never normalise by a vanishing scale
        acc_scale = max(
            float(np.mean(np.abs(o_acc))), float(np.mean(np.abs(g_acc))), 0.05 * scale, 1e-6
        )
        accel_maes.append(float(np.mean(np.abs(o_acc - g_acc))) / acc_scale)
        o_jerk = float(np.mean(np.abs(np.diff(o_acc))))
        g_jerk = float(np.mean(np.abs(np.diff(g_acc))))
        jerk_ratios.append(ratio_score(o_jerk, g_jerk))
        # Path length per unit time == mean speed (fps-independent ratio), both on the original clock.
        path_ratios.append(
            ratio_score(float(np.mean(o_rs)), float(np.mean(g_rs)))
        )
    speed_mae, accel_mae = safe_mean(speed_maes), safe_mean(accel_maes)
    return {
        "speed_mae": {
            "score": float(np.exp(-speed_mae)) if speed_mae is not None else None,
            "normalised_mae": speed_mae,
            "num_objects": len(speed_maes),
        },
        "accel_mae": {
            "score": float(np.exp(-accel_mae)) if accel_mae is not None else None,
            "normalised_mae": accel_mae,
            "num_objects": len(accel_maes),
        },
        "jerk_ratio": {
            "score": safe_mean(jerk_ratios),
            "num_objects": len(jerk_ratios),
        },
        "path_length_ratio": {
            "score": safe_mean(path_ratios),
            "num_objects": len(path_ratios),
            "tempo_ratio": tempo,
        },
    }


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    fps_ratio = (
        ctx.align.orig_fps / ctx.align.gen_fps
        if ctx.align.gen_fps > 0 and ctx.align.orig_fps > 0
        else 1.0
    )

    # -- Point-track similarity & 2D flow consistency (run_compare) ----------
    # Both series are compared on temporally aligned timesteps: the
    # original rows are offset to the post-PNR window and the generated
    # rows past any prepended context (future_only mode), or the whole
    # videos are paired (full_video mode).
    orig_pt = _rekeyed(ctx.orig("point_tracker"), "object_tracks")
    gen_pt = _rekeyed(ctx.gen("point_tracker"), "object_tracks")
    o_rows, g_rows = pair_index_arrays(
        ctx.align,
        orig_interval=ctx.tool_interval("orig", "point_tracker"),
        gen_interval=ctx.tool_interval("gen", "point_tracker"),
    )
    image_diag = ctx.image_diagonal("gen") or ctx.image_diagonal("orig")
    track_kwargs: Dict[str, Any] = {}
    if o_rows.size:
        track_kwargs.update(orig_indices=o_rows, comp_indices=g_rows)
    if image_diag:
        track_kwargs.update(image_diagonal=image_diag)
    track_scores = compute_track_similarity(orig_pt, gen_pt, **track_kwargs)
    metrics["track_similarity"] = {
        "score": safe_mean(list(track_scores.values())),
        "per_object": track_scores,
        "aligned_rows": int(o_rows.size),
        "diag_source": "metadata" if image_diag else "default_1000",
    }

    flow_o_interval = ctx.tool_interval("orig", "optical_flow_estimator")
    flow_g_interval = ctx.tool_interval("gen", "optical_flow_estimator")
    # Under a tempo warp every generated rate is put on the ORIGINAL clock by the LOCAL slope
    # of the warp at its own moment (agentic §5.6.3); 1.0 everywhere without a warp.
    tempo = ctx.align.tempo_ratio
    gen_flow_raw = _tempo_scaled_gen_flow(ctx, ctx.gen("optical_flow_estimator"), flow_g_interval)
    orig_fl = _rekeyed(ctx.orig("optical_flow_estimator"), "object_flows")
    gen_fl = _rekeyed(gen_flow_raw, "object_flows")

    def _flow_pair_map(orig_idx, gen_idx):
        return align_flow_pairs(
            ctx.align, orig_idx, gen_idx,
            orig_interval=flow_o_interval, gen_interval=flow_g_interval,
        )

    flow_scores = compute_flow_consistency(
        orig_fl, gen_fl, pair_map_fn=_flow_pair_map,
        orig_period_s=flow_o_interval / ctx.align.orig_fps,
        comp_period_s=flow_g_interval / ctx.align.gen_fps,
    )
    metrics["flow_consistency"] = {
        "score": safe_mean(list(flow_scores.values())),
        "per_object": flow_scores,
    }

    # -- 3D scene-flow agreement ----------------------------------------------
    sf_o_interval = ctx.tool_interval("orig", "scene_flow_estimator")
    sf_g_interval = ctx.tool_interval("gen", "scene_flow_estimator")
    orig_sf = rekey_by_label(ctx.orig("scene_flow_estimator").get("object_scene_flows", {}) or {})
    gen_sf = rekey_by_label(_tempo_scaled_gen_flow(ctx, ctx.gen("scene_flow_estimator"), sf_g_interval,
                                                   series_key="scene_flow_time_series").get("object_scene_flows", {}) or {})
    sf_scores: List[float] = []
    for lbl in set(orig_sf) & set(gen_sf):
        o_series = orig_sf[lbl].get("scene_flow_time_series", [])
        g_series = gen_sf[lbl].get("scene_flow_time_series", [])
        if not o_series or not g_series:
            continue
        # Restrict both series to the temporally aligned window before
        # comparing (post-PNR original vs generated future, or full-video).
        matched = align_flow_pairs(
            ctx.align,
            [e.get("pair_idx", i) for i, e in enumerate(o_series)],
            [e.get("pair_idx", i) for i, e in enumerate(g_series)],
            orig_interval=sf_o_interval, gen_interval=sf_g_interval,
        )
        if not matched:
            continue
        o_series = [o_series[i] for i, _ in matched]
        g_series = [g_series[j] for _, j in matched]
        o_vecs = np.array([e["mean_scene_flow"] for e in o_series if e.get("mean_scene_flow")])
        g_vecs = np.array([e["mean_scene_flow"] for e in g_series if e.get("mean_scene_flow")])
        if o_vecs.size == 0 or g_vecs.size == 0:
            continue
        o_mean, g_mean = o_vecs.mean(axis=0), g_vecs.mean(axis=0)
        o_norm, g_norm = np.linalg.norm(o_mean), np.linalg.norm(g_mean)
        if o_norm > 1e-9 and g_norm > 1e-9:
            dir_score = cosine_to_unit(float(np.dot(o_mean, g_mean) / (o_norm * g_norm)))
        else:
            dir_score = 1.0 if max(o_norm, g_norm) < 1e-9 else 0.0
        # per-second magnitudes: orig pairs advance 1/orig_fps s, gen 1/gen_fps s
        o_mag = float(np.mean([e.get("mean_magnitude", 0.0) for e in o_series])) * ctx.align.orig_fps / sf_o_interval
        g_mag = float(np.mean([e.get("mean_magnitude", 0.0) for e in g_series])) * ctx.align.gen_fps / sf_g_interval
        sf_scores.append(0.5 * dir_score + 0.5 * ratio_score(o_mag, g_mag))
    metrics["scene_flow_agreement"] = {
        "score": safe_mean(sf_scores),
        "num_objects": len(sf_scores),
    }

    # -- Motion-profile correlation ---------------------------------------------
    # Clip each side's per-frame series to the compared window (post-PNR
    # original / post-context generated) before correlating.
    mo_o_interval = ctx.tool_interval("orig", "motion_estimator")
    mo_g_interval = ctx.tool_interval("gen", "motion_estimator")
    orig_mo_data = slice_motion_post_pnr(
        ctx.orig("motion_estimator"), ctx.align, "orig", mo_o_interval,
    )
    gen_mo_data = slice_motion_post_pnr(
        ctx.gen("motion_estimator"), ctx.align, "gen", mo_g_interval,
    )
    orig_mo = rekey_by_label(orig_mo_data.get("object_motion", {}) or {})
    gen_mo = rekey_by_label(gen_mo_data.get("object_motion", {}) or {})
    # speed profiles on the ORIGINAL clock: row -> native frame -> time (through the warp), and
    # generated speeds rescaled by the local tempo at their own moment
    o_profiles = _speeds_on_orig_clock(ctx, orig_mo, "orig", series_start_row(ctx.align, "orig", mo_o_interval), mo_o_interval)
    g_profiles = _speeds_on_orig_clock(ctx, gen_mo, "gen", series_start_row(ctx.align, "gen", mo_g_interval), mo_g_interval)
    corr_scores: List[float] = []
    dtw_scores: List[float] = []
    for lbl in set(o_profiles) & set(g_profiles):
        o_times, o_speed = o_profiles[lbl]
        g_times, g_speed = g_profiles[lbl]
        if o_speed.size < 3 or g_speed.size < 3:
            continue
        o_rs = o_speed
        g_rs = _gen_speed_at(o_times, g_times, g_speed)
        n = o_rs.size
        r = pearson(o_rs, g_rs)
        if r is not None:
            corr_scores.append(cosine_to_unit(r))
        scale = max(float(np.mean(o_rs)), float(np.mean(g_rs)), 1e-6)
        # Cap series length before DTW (pure-Python O(n*band) inner loop).
        max_dtw = 200
        o_dtw = resample_series(o_rs, min(o_rs.size, max_dtw))
        g_dtw = resample_series(g_rs, min(g_rs.size, max_dtw))
        d = dtw_distance(o_dtw / scale, g_dtw / scale)
        if d is not None:
            dtw_scores.append(clamp01(1.0 / (1.0 + d)))
    metrics["motion_profile_correlation"] = {
        "score": safe_mean(corr_scores),
        "dtw_score": safe_mean(dtw_scores),
        "num_objects": len(corr_scores),
    }

    # -- Global motion magnitude ratio -------------------------------------------
    o_glob = ctx.orig("optical_flow_estimator").get("global_flow_time_series", []) or []
    g_glob = gen_flow_raw.get("global_flow_time_series", []) or []          # already on the original clock
    matched_global = _flow_pair_map([e["pair_idx"] for e in o_glob],
                                    [e["pair_idx"] for e in g_glob])
    if matched_global:
        o_mag = float(np.mean([o_glob[i]["mean_magnitude"] for i, _ in matched_global])) * ctx.align.orig_fps / flow_o_interval
        g_mag = float(np.mean([g_glob[j]["mean_magnitude"] for _, j in matched_global])) * ctx.align.gen_fps / flow_g_interval
        metrics["global_motion_ratio"] = {
            "score": ratio_score(o_mag, g_mag),
            "orig_px_per_s": round(o_mag, 3),
            "gen_px_per_s": round(g_mag, 3),
            "tempo_ratio": tempo,
        }
    else:
        metrics["global_motion_ratio"] = {"score": None, "status": "missing",
            "reason": "aligned global flow series unavailable; re-extract legacy caches"}

    # -- Camera trajectory agreement ----------------------------------------------
    orig_poses = ctx.orig("depth_estimator").get("camera_poses", {}) or {}
    gen_poses = ctx.gen("depth_estimator").get("camera_poses", {}) or {}
    cam_scores: List[float] = []
    rot_scores: List[float] = []
    rot_errs: List[float] = []
    if orig_poses and gen_poses and len(ctx.align.pairs) >= 2:
        for (o0, g0), (o1, g1) in zip(ctx.align.pairs[:-1], ctx.align.pairs[1:]):
            if o0 == o1:
                continue                        # warped pairs: no original advance on this generated step
            po0, po1 = orig_poses.get(str(o0)), orig_poses.get(str(o1))
            pg0, pg1 = gen_poses.get(str(g0)), gen_poses.get(str(g1))
            if not all(p is not None for p in (po0, po1, pg0, pg1)):
                continue
            po0, po1 = np.array(po0), np.array(po1)
            pg0, pg1 = np.array(pg0), np.array(pg1)
            to = po1[:3, 3] - po0[:3, 3]
            tg = pg1[:3, 3] - pg0[:3, 3]
            # per-second on each clock, generated on the original clock under a warp (local tempo)
            to = to * ctx.align.orig_fps / max(1, o1 - o0)
            tg = tg * ctx.align.gen_fps / max(1, g1 - g0) * _gen_local_tempo(ctx, g0)
            no, ng = np.linalg.norm(to), np.linalg.norm(tg)
            if no > 1e-9 and ng > 1e-9:
                dir_score = cosine_to_unit(float(np.dot(to, tg) / (no * ng)))
            else:
                dir_score = 1.0 if max(no, ng) < 1e-9 else 0.0
            # both per-second (generated on the original clock under a warp)
            cam_scores.append(0.5 * dir_score + 0.5 * ratio_score(no, ng))
            # Relative-rotation geodesic error between the two per-step
            # camera rotations (current camera_agreement is translation-only).
            try:
                ro = po1[:3, :3] @ po0[:3, :3].T
                rg = pg1[:3, :3] @ pg0[:3, :3].T
                rel = ro.T @ rg
                cos_theta = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
                theta = float(np.arccos(cos_theta))
                rot_errs.append(theta)
                rot_scores.append((1.0 + cos_theta) / 2.0)
            except (ValueError, TypeError):
                pass
    metrics["camera_agreement"] = {
        "score": safe_mean(cam_scores),
        "num_steps": len(cam_scores),
    }
    metrics["camera_rotation_geodesic"] = {
        "score": safe_mean(rot_scores),
        "mean_geodesic_rad": safe_mean(rot_errs),
        "num_steps": len(rot_scores),
    }

    # -- Human pose fidelity ---------------------------------------------------------
    kp_conf_min = float(ctx.param("pose_kp_conf_min", 0.3))
    pose_norm = float(ctx.param("pose_error_norm", 0.5))  # fraction of person diag → 0
    orig_pose = ctx.orig("vitpose_poses").get("poses", {}) or {}
    gen_pose = ctx.gen("vitpose_poses").get("poses", {}) or {}
    pck_thresh = float(ctx.param("pose_pck_thresh", 0.1))
    pose_scores: List[float] = []
    pck_scores: List[float] = []
    oks_scores: List[float] = []
    for o, g in ctx.align.pairs:
        persons_o = orig_pose.get(str(o), []) or []
        persons_g = gen_pose.get(str(g), []) or []
        if not persons_o or not persons_g:
            continue
        iou = np.zeros((len(persons_o), len(persons_g)))
        for i, po in enumerate(persons_o):
            for j, pg in enumerate(persons_g):
                if po.get("bbox") and pg.get("bbox"):
                    iou[i, j] = bbox_iou(po["bbox"], pg["bbox"])
        for i, j in greedy_match(iou, min_score=0.05):
            ko = np.array(persons_o[i].get("keypoints", []))
            kg = np.array(persons_g[j].get("keypoints", []))
            if ko.ndim != 2 or kg.ndim != 2 or ko.shape[1] < 3 or kg.shape[1] < 3:
                continue
            n = min(ko.shape[0], kg.shape[0])
            ko, kg = ko[:n], kg[:n]
            valid = (ko[:, 2] >= kp_conf_min) & (kg[:, 2] >= kp_conf_min)
            if not valid.any():
                continue
            diag = max(bbox_diag(persons_o[i]["bbox"]), 1.0)
            dists_px = np.linalg.norm(ko[valid, :2] - kg[valid, :2], axis=1)
            dists = dists_px / diag
            pose_scores.append(clamp01(1.0 - float(np.mean(dists)) / pose_norm))
            # PCK@thresh: fraction of keypoints within thresh × person diag.
            pck_scores.append(float(np.mean(dists_px <= pck_thresh * diag)))
            # OKS with COCO sigmas (truncated to the shared keypoint count).
            sigmas = _COCO_SIGMAS[:n][valid[:n]] if n <= _COCO_SIGMAS.size \
                else np.full(int(valid.sum()), 0.079)
            bbox_o = persons_o[i].get("bbox") or [0, 0, 1, 1]
            area = max(
                (bbox_o[2] - bbox_o[0]) * (bbox_o[3] - bbox_o[1]), 1.0
            )
            oks = np.exp(
                -(dists_px ** 2) / (2.0 * area * (2.0 * sigmas) ** 2 + 1e-9)
            )
            oks_scores.append(float(np.mean(oks)))
    metrics["pose_fidelity"] = {
        "score": safe_mean(pose_scores),
        "num_matches": len(pose_scores),
    }
    metrics["pose_pck"] = {
        "score": safe_mean(pck_scores),
        "threshold": pck_thresh,
        "num_matches": len(pck_scores),
    }
    metrics["pose_oks"] = {
        "score": safe_mean(oks_scores),
        "num_matches": len(oks_scores),
    }

    # -- Trajectory ADE / FDE (normalised, shape-relative) ---------------------
    metrics.update(_trajectory_errors(ctx, orig_pt, gen_pt, o_rows, g_rows,
                                      image_diag))

    # -- Optical-flow angular error / magnitude ratio (split) ------------------
    metrics.update(_flow_error_split(ctx, orig_fl, gen_fl, _flow_pair_map))

    # -- Per-step 3D scene-flow EPE / angular error ----------------------------
    metrics.update(_scene_flow_per_step(ctx, orig_sf, gen_sf,
                                        sf_o_interval, sf_g_interval))

    # -- Speed / acceleration / jerk / path-length profiles --------------------
    metrics.update(_motion_profile_errors(ctx, o_profiles, g_profiles))

    return metrics
