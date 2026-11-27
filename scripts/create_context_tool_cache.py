#!/usr/bin/env python3
"""
Build the **context** (PNR-truncated) tool cache from the full-segment cache.

The perception tools in ``evaluation/run_tools.py`` are computed over the whole
segment video ``{video_id}_seg{N}_{start}_{end}.mp4`` — which extends **past the
PNR into the failure**.  Feeding those caches to agent-mode Early Detection /
Anticipation (stage-3 reflection) leaks post-PNR evidence: the model can "see"
the very failure it is meant to anticipate.

This script mirrors the source cache into a new root, rewriting every tool JSON
so it contains **only information computable from the context frames**
``0 … cutoff-1`` (the pre-PNR window):

    <src_root>/<dataset>/<video_id>_seg{N}_..._<hash>/<tool>.json
        ─────────────────────────────────────────────────────────►
    <dst_root>/<dataset>/<video_id>_seg{N}_..._<hash>/<tool>.json   (truncated)

The PNR cutoff for each segment is the **frame count of its VideoContext clip**
(``{video_id}_seg{N}.mp4`` under ``context_root``): those clips are the segment
trimmed from ``t=0`` to the PNR, so their frame count is exactly the number of
pre-PNR frames — and, sharing the segment's native fps, it lines up frame-for-
frame with the cache's native frame indices.  No fps is assumed.

Every tool file written by ``run_tools.py`` has a dedicated truncator that
knows its exact on-disk structure (see ``TOOL_TRUNCATORS``); derived statistics
(unique object lists, speeds, fused boxes, cosine series …) are **recomputed
from the kept frames**, and video-level artifacts that cannot be truncated
offline (``video_captioner``, ``vbench*``) are **excluded** rather than copied.
Dense sidecar folders (``depth_maps/``, ``scene_flow/``, ``clip_features/``)
are truncated too.

Usage::

    python scripts/create_context_tool_cache.py \
        --config configs/anticipation/config_pragya.yaml \
        --datasets oops,captaincook

    # Preview the plan without writing anything
    python scripts/create_context_tool_cache.py \
        --config configs/anticipation/config_pragya.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from anticipation.common import frames as F                     # noqa: E402
from anticipation.common import tools_io                        # noqa: E402
from anticipation.common.dataset_iter import collect_segments   # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
)
logger = logging.getLogger("create_context_tool_cache")


# ══════════════════════════════════════════════════════════════════════
#  Per-video truncation context (lazily loads sibling caches for cross-
#  tool recomputation, e.g. motion ← tracker alignment)
# ══════════════════════════════════════════════════════════════════════


class TruncationCtx:
    def __init__(self, src_dir: Path, dst_dir: Path, cutoff: int):
        self.src_dir = src_dir
        self.dst_dir = dst_dir
        self.cutoff = cutoff          # keep frames 0 .. cutoff-1
        self._cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def payload(self, stem: str) -> Optional[Dict[str, Any]]:
        """Load the (untruncated) ``data`` payload of a sibling tool file."""
        if stem not in self._cache:
            path = self.src_dir / f"{stem}.json"
            data: Optional[Dict[str, Any]] = None
            if path.exists():
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        wrapper = json.load(f)
                    data = wrapper.get("data", wrapper) if isinstance(wrapper, dict) else None
                except (json.JSONDecodeError, OSError):
                    data = None
            self._cache[stem] = data
        return self._cache[stem]

    def prepnr_labels(self) -> Optional[set]:
        """Object labels visible in pre-PNR frames (from object_detector)."""
        det = self.payload("object_detector")
        if not det:
            return None
        labels: set = set()
        for fi, dets in (det.get("frame_detections") or {}).items():
            if fi.lstrip("-").isdigit() and int(fi) < self.cutoff:
                for d in dets or []:
                    lbl = d.get("label") if isinstance(d, dict) else None
                    if lbl:
                        labels.add(lbl)
        return labels


# ══════════════════════════════════════════════════════════════════════
#  Shared helpers
# ══════════════════════════════════════════════════════════════════════


def _frame_dict(v: Dict[str, Any], cutoff: int) -> Dict[str, Any]:
    """Keep only entries whose stringified-frame-index key is < cutoff."""
    return {k: val for k, val in v.items()
            if isinstance(k, str) and k.lstrip("-").isdigit() and int(k) < cutoff}


def _is_frame_dict(v: Any) -> bool:
    if not isinstance(v, dict) or not v:
        return False
    return all(isinstance(k, str) and k.lstrip("-").isdigit() for k in v)


def _clamp_events(events: List[Any], cutoff: int) -> List[Any]:
    """Drop events starting at/after the PNR; clamp ones spanning it."""
    out: List[Any] = []
    for e in events or []:
        if not isinstance(e, dict):
            out.append(e)
            continue
        sf = e.get("start_frame")
        if isinstance(sf, (int, float)) and sf >= cutoff:
            continue
        e = dict(e)
        ef = e.get("end_frame")
        if isinstance(ef, (int, float)) and ef >= cutoff:
            e["end_frame"] = cutoff - 1
            if isinstance(sf, (int, float)) and "duration_frames" in e:
                e["duration_frames"] = int(e["end_frame"] - sf + 1)
        out.append(e)
    return out


def _dist(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


# ══════════════════════════════════════════════════════════════════════
#  Per-tool truncators — one per JSON structure run_tools.py produces.
#  Each takes the tool's ``data`` payload and returns the truncated copy.
# ══════════════════════════════════════════════════════════════════════


def _t_vlm_discovery(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{objects[], frame_objects{fi:[labels]}, num_frames} — UNWRAPPED file.

    ``objects`` is the union over ALL frames (incl. post-PNR discoveries such
    as "spilled liquid"), so it is recomputed from the kept frames only.
    """
    frame_objects = _frame_dict(d.get("frame_objects") or {}, ctx.cutoff)
    objects: set = set()
    for labels in frame_objects.values():
        objects.update(labels or [])
    out = dict(d)
    out["frame_objects"] = frame_objects
    out["objects"] = sorted(objects)
    out["num_frames"] = min(int(d.get("num_frames", ctx.cutoff) or 0), ctx.cutoff)
    return out


def _t_object_detector(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_frames, frame_detections{fi:[det]}, unique_objects[]}."""
    fd = _frame_dict(d.get("frame_detections") or {}, ctx.cutoff)
    uniq: set = set()
    for dets in fd.values():
        for det in dets or []:
            if isinstance(det, dict) and det.get("label"):
                uniq.add(det["label"])
    out = dict(d)
    out["frame_detections"] = fd
    out["unique_objects"] = sorted(uniq)
    out["num_frames"] = min(int(d.get("num_frames", ctx.cutoff) or 0), ctx.cutoff)
    return out


def _t_object_tracker(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_frames, tracks{tid:{trajectory,frames_visible,…}}, occlusion_events}."""
    cutoff = ctx.cutoff
    tracks_out: Dict[str, Any] = {}
    for tid, tr in (d.get("tracks") or {}).items():
        if not isinstance(tr, dict):
            tracks_out[tid] = tr
            continue
        tr = dict(tr)
        tr["trajectory"] = [
            t for t in tr.get("trajectory", [])
            if isinstance(t, dict) and t.get("frame", 0) < cutoff
        ]
        fv = [f for f in tr.get("frames_visible", []) if f < cutoff]
        fo = [f for f in tr.get("frames_occluded", []) if f < cutoff]
        tr["frames_visible"], tr["frames_occluded"] = fv, fo
        tr["first_seen"] = min(fv) if fv else 0
        tr["last_seen"] = max(fv) if fv else 0
        tracks_out[tid] = tr
    out = dict(d)
    out["tracks"] = tracks_out
    out["occlusion_events"] = _clamp_events(d.get("occlusion_events"), cutoff)
    out["num_frames"] = min(int(d.get("num_frames", cutoff) or 0), cutoff)
    return out


def _t_depth_estimator(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_frames, frame_depths{fi}, camera_poses{fi}, depth_maps_dir}."""
    out = dict(d)
    out["frame_depths"] = _frame_dict(d.get("frame_depths") or {}, ctx.cutoff)
    out["camera_poses"] = _frame_dict(d.get("camera_poses") or {}, ctx.cutoff)
    out["num_frames"] = min(int(d.get("num_frames", ctx.cutoff) or 0), ctx.cutoff)
    if "depth_maps_dir" in d:
        out["depth_maps_dir"] = str(ctx.dst_dir / "depth_maps")
    return out


def _t_boxer_3d_obbs(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{per_frame_obbs{fi:[obb]}, fused_obbs{tid:obb}, gravity_direction} —
    UNWRAPPED file.

    ``fused_obbs`` is a confidence-weighted average over ALL frames (its
    center is dragged toward the object's post-PNR position — a direct leak
    of where things end up), so it is **re-fused from the kept frames only**
    with the same math as ``BoxerBackend.fuse_across_frames``.
    """
    cutoff = ctx.cutoff
    per_frame = _frame_dict(d.get("per_frame_obbs") or {}, cutoff)

    accum: Dict[str, Dict[str, Any]] = {}
    for obbs in per_frame.values():
        for obb in obbs or []:
            if not isinstance(obb, dict):
                continue
            tid = obb.get("track_id") or obb.get("label") or "unknown"
            a = accum.setdefault(tid, {"centers": [], "extents": [],
                                       "confs": [], "label": ""})
            a["centers"].append(obb.get("center", [0, 0, 0]))
            a["extents"].append(obb.get("extents", [0, 0, 0]))
            a["confs"].append(float(obb.get("confidence", 0.0) or 0.0))
            a["label"] = obb.get("label", a["label"])

    def _wavg(rows: List[List[float]], weights: List[float]) -> List[float]:
        n = len(rows)
        wsum = sum(weights)
        if wsum <= 0:   # median fallback, as in the original fusion
            cols = list(zip(*rows))
            return [sorted(c)[len(c) // 2] for c in cols]
        return [sum(r[i] * w for r, w in zip(rows, weights)) / wsum
                for i in range(len(rows[0]))] if n else [0.0, 0.0, 0.0]

    fused: Dict[str, Any] = {}
    for tid, a in accum.items():
        fused[tid] = {
            "center": _wavg(a["centers"], a["confs"]),
            "extents": _wavg(a["extents"], a["confs"]),
            "rotation": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "label": a["label"],
            "confidence": (sum(a["confs"]) / len(a["confs"])) if a["confs"] else 0.0,
            "track_id": tid,
        }

    out = dict(d)
    out["per_frame_obbs"] = per_frame
    out["fused_obbs"] = fused
    return out


def _t_vitpose_poses(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{poses{fi:[person_kpts]}} (also tolerates a legacy frame_poses key)."""
    out = dict(d)
    for key in ("poses", "frame_poses"):
        if isinstance(d.get(key), dict):
            out[key] = _frame_dict(d[key], ctx.cutoff)
    return out


def _t_motion_estimator(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{fps, object_motion{key:{positions,velocities,accelerations,stats}}}.

    Sequences are indexed by each track's *visible-frame sequence* (not by
    absolute frame), so the keep-count per object is the number of that
    track's visible frames before the cutoff — recovered from the sibling
    ``object_tracker`` cache via ``track_id``.  Scalar stats are recomputed.
    """
    cutoff = ctx.cutoff
    tracker = ctx.payload("object_tracker") or {}
    tracks = tracker.get("tracks", {})

    def n_visible_before(track_id: Any) -> Optional[int]:
        tr = tracks.get(str(track_id)) or tracks.get(track_id)
        if not isinstance(tr, dict):
            return None
        return sum(
            1 for t in tr.get("trajectory", [])
            if isinstance(t, dict) and t.get("visible", True)
            and t.get("frame", 0) < cutoff
        )

    om_out: Dict[str, Any] = {}
    for key, m in (d.get("object_motion") or {}).items():
        if not isinstance(m, dict):
            om_out[key] = m
            continue
        m = dict(m)
        nv = n_visible_before(m.get("track_id"))
        if nv is None:
            # No alignment available — clear dynamics rather than risk
            # leaking a post-PNR velocity; keep label/track_id for context.
            logger.debug("motion: no tracker alignment for %s — clearing dynamics", key)
            nv = 0
        pos = list(m.get("positions", []))[:nv]
        vel = list(m.get("velocities", []))[:max(0, nv - 1)]
        acc = list(m.get("accelerations", []))[:len(vel)]
        m["positions"], m["velocities"], m["accelerations"] = pos, vel, acc
        speeds = [math.hypot(v[0], v[1]) for v in vel
                  if isinstance(v, (list, tuple)) and len(v) >= 2]
        m["mean_speed"] = float(sum(speeds) / len(speeds)) if speeds else 0.0
        m["max_speed"] = float(max(speeds)) if speeds else 0.0
        if len(pos) >= 2:
            m["total_displacement"] = float(_dist(pos[0], pos[-1]))
            m["path_length"] = float(sum(_dist(pos[i], pos[i + 1])
                                         for i in range(len(pos) - 1)))
        else:
            m["total_displacement"], m["path_length"] = 0.0, 0.0
        om_out[key] = m

    out = dict(d)
    out["object_motion"] = om_out
    return out


def _t_frame_keyed(key: str, *extra_keys: str) -> Callable:
    """Factory for tools that are plain frame-keyed dicts under ``key``."""
    def _t(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
        out = dict(d)
        for k in (key,) + extra_keys:
            if isinstance(d.get(k), dict):
                out[k] = _frame_dict(d[k], ctx.cutoff)
        if "num_frames" in d:
            out["num_frames"] = len(out.get(key) or {})
        return out
    return _t


def _t_contact_detector(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    out = dict(d)
    out["frame_contacts"] = _frame_dict(d.get("frame_contacts") or {}, ctx.cutoff)
    out["contact_events"] = _clamp_events(d.get("contact_events"), ctx.cutoff)
    out["num_frames"] = len(out["frame_contacts"])
    return out


def _t_material_classifier(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{object_materials{label:{...}}} — object-level.  Materials are static,
    but objects discovered only AFTER the PNR must not appear; filter by the
    labels visible in pre-PNR detector frames when available."""
    labels = ctx.prepnr_labels()
    out = dict(d)
    om = d.get("object_materials") or {}
    if labels is not None:
        out["object_materials"] = {k: v for k, v in om.items()
                                   if k in labels or k.split("#")[0] in labels}
    return out


def _pair_series_truncate(
    d: Dict[str, Any], ctx: TruncationCtx,
    flows_key: str, series_key: str,
) -> Dict[str, Any]:
    """Shared truncation for the pair-indexed flow tools.

    Pair ``p`` connects frames ``p`` and ``p+1`` (interior frame = p+1), so a
    pair is fully pre-PNR iff ``p + 1 < cutoff`` → keep ``p < cutoff - 1``.
    Per-object overall stats are recomputed from the kept series.
    """
    max_pairs = max(0, ctx.cutoff - 1)
    flows_out: Dict[str, Any] = {}
    kept_means: List[float] = []
    for label, of in (d.get(flows_key) or {}).items():
        if not isinstance(of, dict):
            flows_out[label] = of
            continue
        of = dict(of)
        series = [s for s in of.get(series_key, [])
                  if isinstance(s, dict) and s.get("pair_idx", 0) < max_pairs]
        of[series_key] = series
        mags = [s.get("mean_magnitude") for s in series
                if isinstance(s.get("mean_magnitude"), (int, float))]
        of["overall_mean_magnitude"] = float(sum(mags) / len(mags)) if mags else 0.0
        of["overall_max_magnitude"] = float(max(mags)) if mags else 0.0
        kept_means.extend(mags)
        if series:   # objects with no pre-PNR observations are dropped
            flows_out[label] = of
    out = dict(d)
    out[flows_key] = flows_out
    out["num_pairs"] = min(int(d.get("num_pairs", max_pairs) or 0), max_pairs)
    out["num_objects"] = len(flows_out)
    return out, kept_means


def _t_optical_flow(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_pairs, object_flows{label:{flow_time_series[{pair_idx}]}},
    global_flow_stats} — dense maps are NOT persisted, so global stats are
    recomputed (approximately) from the kept per-object magnitudes."""
    out, kept = _pair_series_truncate(d, ctx, "object_flows", "flow_time_series")
    out["global_flow_stats"] = {
        "mean_magnitude": float(sum(kept) / len(kept)) if kept else 0.0,
        "max_magnitude": float(max(kept)) if kept else 0.0,
    }
    return out


def _t_scene_flow(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """Like optical flow, plus the ``scene_flow/pair_%04d.npy`` sidecar —
    global stats are recomputed EXACTLY from the kept dense maps."""
    out, kept = _pair_series_truncate(
        d, ctx, "object_scene_flows", "scene_flow_time_series",
    )
    if "scene_flow_dir" in d:
        out["scene_flow_dir"] = str(ctx.dst_dir / "scene_flow")

    # Exact global stats from the kept dense maps (they ARE persisted here).
    stats = None
    try:
        import numpy as np
        src_sf = ctx.src_dir / "scene_flow"
        mags: List[float] = []
        for p in range(max(0, ctx.cutoff - 1)):
            npy = src_sf / f"pair_{p:04d}.npy"
            if npy.exists():
                sf_map = np.load(str(npy))
                mags.append(float(np.mean(np.linalg.norm(sf_map, axis=2))))
        if mags:
            stats = {"mean_magnitude": float(np.mean(mags)),
                     "max_magnitude": float(np.max(mags))}
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("scene_flow: exact global stats failed (%s)", exc)
    if stats is None:  # fall back to the per-object approximation
        stats = {"mean_magnitude": float(sum(kept) / len(kept)) if kept else 0.0,
                 "max_magnitude": float(max(kept)) if kept else 0.0}
    out["global_scene_flow_stats"] = stats
    return out


def _t_clip_extractor(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_frames(T sampled), frame_interval, features_path, mean_embedding,
    adjacent_frame_cosine[T-1], mean_adjacent_cosine} + clip_features/features.npy.

    Sampled row ``t`` corresponds to original frame ``t * frame_interval``;
    keep rows with ``t * interval < cutoff``.  The npy matrix is rewritten
    truncated and the summary stats recomputed from it.
    """
    out = dict(d)
    interval = max(1, int(d.get("frame_interval", 1) or 1))
    n_keep = (ctx.cutoff + interval - 1) // interval

    src_npy = ctx.src_dir / "clip_features" / "features.npy"
    dst_clip_dir = ctx.dst_dir / "clip_features"
    try:
        import numpy as np
        if src_npy.exists():
            emb = np.load(str(src_npy))[:n_keep]
            dst_clip_dir.mkdir(parents=True, exist_ok=True)
            np.save(str(dst_clip_dir / "features.npy"), emb.astype(np.float32))
            T = int(emb.shape[0])
            cos = [float(np.dot(emb[t], emb[t - 1])) for t in range(1, T)]
            out["num_frames"] = T
            out["mean_embedding"] = emb.mean(axis=0).tolist() if T else []
            out["adjacent_frame_cosine"] = cos
            out["mean_adjacent_cosine"] = float(np.mean(cos)) if cos else 1.0
            out["features_path"] = str(dst_clip_dir / "features.npy")
            return out
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("clip_extractor: npy truncation failed (%s) — "
                       "truncating JSON summary only", exc)
    # npy unavailable: truncate the JSON series; mean_embedding cannot be
    # recomputed without the matrix, so drop it rather than leak.
    out["num_frames"] = min(int(d.get("num_frames", n_keep) or 0), n_keep)
    cos = list(d.get("adjacent_frame_cosine", []))[:max(0, n_keep - 1)]
    out["adjacent_frame_cosine"] = cos
    out["mean_adjacent_cosine"] = (float(sum(cos) / len(cos)) if cos else 1.0)
    out["mean_embedding"] = []
    out["features_path"] = str(dst_clip_dir / "features.npy")
    return out


def _t_vjepa2_extractor(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """Windowed V-JEPA 2 embeddings: keep windows whose full extent lies
    inside the cutoff (start_row + window_size sampled frames), rewrite
    the npy and recompute the summary stats."""
    out = dict(d)
    interval = max(1, int(d.get("frame_interval", 1) or 1))
    window_size = max(1, int(d.get("window_size", 16) or 16))
    stride = max(1, int(d.get("window_stride", 8) or 8))
    starts = d.get("window_start_rows") or []
    n_rows_keep = (ctx.cutoff + interval - 1) // interval

    src_npy = ctx.src_dir / "vjepa2_features" / "features.npy"
    dst_dir = ctx.dst_dir / "vjepa2_features"
    try:
        import numpy as np
        if src_npy.exists():
            emb = np.load(str(src_npy))
            if not starts:
                starts = [w * stride for w in range(emb.shape[0])]
            keep = [
                w for w in range(min(emb.shape[0], len(starts)))
                if int(starts[w]) + window_size <= n_rows_keep
            ]
            emb = emb[keep]
            dst_dir.mkdir(parents=True, exist_ok=True)
            np.save(str(dst_dir / "features.npy"), emb.astype(np.float32))
            n = int(emb.shape[0])
            cos = [float(np.dot(emb[t], emb[t - 1])) for t in range(1, n)]
            out["num_windows"] = n
            out["num_frames"] = min(int(d.get("num_frames", 0) or 0),
                                    n_rows_keep)
            out["window_start_rows"] = [int(starts[w]) for w in keep]
            out["mean_embedding"] = emb.mean(axis=0).tolist() if n else []
            out["adjacent_window_cosine"] = cos
            out["mean_adjacent_cosine"] = float(np.mean(cos)) if cos else 1.0
            out["features_path"] = str(dst_dir / "features.npy")
            return out
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("vjepa2_extractor: npy truncation failed (%s) — "
                       "truncating JSON summary only", exc)
    keep_n = sum(
        1 for s in starts if int(s) + window_size <= n_rows_keep
    )
    out["num_windows"] = keep_n
    out["window_start_rows"] = [int(s) for s in starts][:keep_n]
    cos = list(d.get("adjacent_window_cosine", []))[:max(0, keep_n - 1)]
    out["adjacent_window_cosine"] = cos
    out["mean_adjacent_cosine"] = (float(sum(cos) / len(cos)) if cos else 1.0)
    out["mean_embedding"] = []
    out["features_path"] = str(dst_dir / "features.npy")
    return out


def _t_frame_captioner(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    out = dict(d)
    out["frame_captions"] = _frame_dict(d.get("frame_captions") or {}, ctx.cutoff)
    out["num_frames_captioned"] = len(out["frame_captions"])
    return out


#: file stem → truncator.  Stems may carry a param-hash suffix
#: (BaseTool: ``{name}_{hash}.json``), matched by prefix below.
TOOL_TRUNCATORS: Dict[str, Callable[[Dict[str, Any], TruncationCtx], Dict[str, Any]]] = {
    "vlm_discovery": _t_vlm_discovery,                    # UNWRAPPED
    "boxer_3d_obbs": _t_boxer_3d_obbs,                    # UNWRAPPED
    "object_detector": _t_object_detector,
    "object_tracker": _t_object_tracker,
    "depth_estimator": _t_depth_estimator,
    "vitpose_poses": _t_vitpose_poses,
    "pose_estimator": _t_vitpose_poses,                   # legacy name
    "motion_estimator": _t_motion_estimator,
    "spatial_relation": _t_frame_keyed("frame_relations"),
    "contact_detector": _t_contact_detector,
    "scene_graph_builder_vlm": _t_frame_keyed("frame_graphs"),
    "scene_graph_builder": _t_frame_keyed("frame_graphs"),
    "material_classifier": _t_material_classifier,
    "optical_flow_estimator": _t_optical_flow,
    "scene_flow_estimator": _t_scene_flow,
    "point_tracker": None,   # set below (needs its own function)
    "clip_extractor": _t_clip_extractor,
    "vjepa2_extractor": _t_vjepa2_extractor,
    "frame_captioner": _t_frame_captioner,
}


def _t_point_tracker(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """{num_frames, object_tracks{key:{tracks[T], visibility[T], …}}} —
    leading (per-frame) axes trimmed to the cutoff."""
    cutoff = ctx.cutoff
    ot_out: Dict[str, Any] = {}
    for k, ot in (d.get("object_tracks") or {}).items():
        if not isinstance(ot, dict):
            ot_out[k] = ot
            continue
        ot = dict(ot)
        if isinstance(ot.get("tracks"), list):
            ot["tracks"] = ot["tracks"][:cutoff]
        if isinstance(ot.get("visibility"), list):
            ot["visibility"] = ot["visibility"][:cutoff]
        if isinstance(ot.get("mean_displacement_per_frame"), list):
            ot["mean_displacement_per_frame"] = \
                ot["mean_displacement_per_frame"][:max(0, cutoff - 1)]
        if isinstance(ot.get("visible_point_count_per_frame"), list):
            ot["visible_point_count_per_frame"] = \
                ot["visible_point_count_per_frame"][:cutoff]
        ot_out[k] = ot
    out = dict(d)
    out["object_tracks"] = ot_out
    out["num_frames"] = min(int(d.get("num_frames", cutoff) or 0), cutoff)
    return out


TOOL_TRUNCATORS["point_tracker"] = _t_point_tracker

#: Video-level caches that CANNOT be truncated offline — their content is
#: derived from the whole segment (a caption of the failure, quality scores
#: over the full video).  They are excluded from the context cache entirely.
SKIP_STEMS = ("video_captioner", "vbench")


def _generic_truncate(d: Dict[str, Any], ctx: TruncationCtx) -> Dict[str, Any]:
    """Fallback for unknown tool files: truncate every frame-keyed dict and
    known event list; leave the rest untouched (logged as a warning)."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if _is_frame_dict(v):
            out[k] = _frame_dict(v, ctx.cutoff)
        elif k in ("contact_events", "occlusion_events") and isinstance(v, list):
            out[k] = _clamp_events(v, ctx.cutoff)
        elif k == "num_frames" and isinstance(v, (int, float)):
            out[k] = min(int(v), ctx.cutoff)
        else:
            out[k] = v
    return out


def _match_truncator(stem: str) -> Optional[Callable]:
    """Longest-prefix match so param-hash suffixes (``name_ab12``) resolve."""
    if stem in TOOL_TRUNCATORS:
        return TOOL_TRUNCATORS[stem]
    for name in sorted(TOOL_TRUNCATORS, key=len, reverse=True):
        if stem.startswith(name + "_"):
            return TOOL_TRUNCATORS[name]
    return None


def _is_skipped(stem: str) -> bool:
    return any(stem == s or stem.startswith(s + "_") for s in SKIP_STEMS)


# ══════════════════════════════════════════════════════════════════════
#  Sidecar folders (dense per-frame artifacts)
# ══════════════════════════════════════════════════════════════════════


def _copy_indexed_sidecar(
    src_dir: Path, dst_dir: Path, folder: str, prefix: str, limit: int,
) -> int:
    """Copy ``<folder>/<prefix>_%04d.*`` files with index < limit."""
    src = src_dir / folder
    if not src.is_dir():
        return 0
    dst = dst_dir / folder
    kept = 0
    for f in sorted(src.iterdir()):
        if not f.name.startswith(prefix + "_"):
            continue
        idx = f.stem.split("_")[-1]
        if idx.isdigit() and int(idx) < limit:
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f.name)
            kept += 1
    return kept


# ══════════════════════════════════════════════════════════════════════
#  Per-cache-dir processing
# ══════════════════════════════════════════════════════════════════════


def process_cache_dir(
    src_dir: Path, dst_dir: Path, cutoff: int,
    copy_sidecars: bool = True, dry_run: bool = False,
) -> Dict[str, int]:
    """Truncate every tool JSON in one cache dir → ``dst_dir``.

    Returns ``{"tools": n_written, "skipped": n_video_level, "unknown": n}``.
    """
    ctx = TruncationCtx(src_dir, dst_dir, cutoff)
    stats = {"tools": 0, "skipped": 0, "unknown": 0}

    for tf in sorted(src_dir.glob("*.json")):
        stem = tf.stem
        if _is_skipped(stem):
            stats["skipped"] += 1
            logger.debug("  %s: video-level cache — excluded from context cache.",
                         tf.name)
            continue

        try:
            with open(tf, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("  skip unreadable %s (%s)", tf.name, exc)
            continue
        if not isinstance(obj, dict):
            logger.warning("  skip non-dict json %s", tf.name)
            continue

        truncator = _match_truncator(stem)
        if truncator is None:
            stats["unknown"] += 1
            logger.warning("  %s: unknown tool structure — using generic "
                           "frame-dict truncation.", tf.name)
            truncator = _generic_truncate

        # Wrapped ({tool_name, video_id, data, metadata}) vs unwrapped payload.
        wrapped = "data" in obj and ("tool_name" in obj or "metadata" in obj)
        payload = obj.get("data") if wrapped else obj
        if not isinstance(payload, dict):
            logger.warning("  %s: payload is not a dict — copied verbatim.", tf.name)
            if not dry_run:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tf, dst_dir / tf.name)
            continue

        new_payload = truncator(payload, ctx)
        marker = {"cutoff_frame": cutoff,
                  "source": "create_context_tool_cache"}
        if wrapped:
            new_obj = dict(obj)
            new_obj["data"] = new_payload
            md = dict(new_obj.get("metadata") or {})
            md["context_truncation"] = marker
            new_obj["metadata"] = md
        else:
            new_obj = dict(new_payload)
            new_obj["context_truncation"] = marker

        if not dry_run:
            dst_dir.mkdir(parents=True, exist_ok=True)
            with open(dst_dir / tf.name, "w", encoding="utf-8") as f:
                json.dump(new_obj, f, ensure_ascii=False)
        stats["tools"] += 1

    if copy_sidecars and not dry_run:
        n_d = _copy_indexed_sidecar(src_dir, dst_dir, "depth_maps", "frame", cutoff)
        n_s = _copy_indexed_sidecar(src_dir, dst_dir, "scene_flow", "pair",
                                    max(0, cutoff - 1))
        if n_d or n_s:
            logger.debug("  sidecars: %d depth maps, %d scene-flow pairs", n_d, n_s)
        # clip_features/features.npy is rewritten (truncated) by its truncator.

    return stats


# ══════════════════════════════════════════════════════════════════════
#  Driver
# ══════════════════════════════════════════════════════════════════════


def run(args: argparse.Namespace) -> None:
    from configs import set_config_path
    set_config_path(args.config)
    from anticipation.config import AnticipationConfig
    cfg = AnticipationConfig.load()

    src_root = (Path(args.src_root) if args.src_root else cfg.tool_cache_root())
    if args.dst_root:
        dst_root = Path(args.dst_root)
    else:
        try:
            dst_root = cfg.context_tool_cache_root()
        except ValueError:  # no dedicated path configured — derive a sibling
            dst_root = src_root.parent.parent / "VideoWorldOODContextCache" / src_root.name

    datasets = (args.datasets.split(",") if args.datasets else cfg.datasets)

    logger.info("=" * 72)
    logger.info("  Context tool-cache builder")
    logger.info("  src=%s", src_root)
    logger.info("  dst=%s", dst_root)
    logger.info("  datasets=%s  dry_run=%s", datasets, args.dry_run)
    logger.info("=" * 72)

    if not src_root.exists():
        logger.error("Source cache root does not exist: %s", src_root)
        sys.exit(1)

    totals = {"segments": 0, "resolved": 0, "missing_cache": 0,
              "missing_clip": 0, "tools": 0, "skipped": 0, "unknown": 0}

    for dataset in datasets:
        segments = collect_segments(cfg, dataset)
        if not segments:
            logger.warning("[%s] no segments (check context_root / annotations).",
                           dataset)
            continue
        logger.info("[%s] %d segments", dataset, len(segments))

        for seg in segments:
            totals["segments"] += 1
            src_dir = tools_io.resolve_tool_dir(
                src_root, seg.video_id, dataset=dataset, segment_id=seg.segment_id,
            )
            if src_dir is None:
                totals["missing_cache"] += 1
                logger.debug("  [%s seg%d] no source cache dir — skipping.",
                             seg.video_id, seg.segment_id)
                continue

            try:
                # PNR cutoff = frame count of the pre-PNR context clip.
                cutoff = F.get_video_frame_count(seg.video_path)
            except Exception as exc:
                totals["missing_clip"] += 1
                logger.warning("  [%s seg%d] cannot read clip %s (%s) — skipping.",
                               seg.video_id, seg.segment_id, seg.video_path, exc)
                continue
            if cutoff <= 0:
                totals["missing_clip"] += 1
                logger.warning("  [%s seg%d] clip has 0 frames — skipping.",
                               seg.video_id, seg.segment_id)
                continue

            # Mirror the exact source dir name under the destination dataset dir.
            dst_dir = dst_root / dataset / src_dir.name
            stats = process_cache_dir(
                src_dir, dst_dir, cutoff,
                copy_sidecars=not args.no_sidecars, dry_run=args.dry_run,
            )
            totals["resolved"] += 1
            for k in ("tools", "skipped", "unknown"):
                totals[k] += stats[k]
            logger.info("  [%s seg%d] cutoff=%d frames · %d tool(s), "
                        "%d video-level excluded → %s",
                        seg.video_id, seg.segment_id, cutoff, stats["tools"],
                        stats["skipped"], "(dry)" if args.dry_run else dst_dir.name)

    logger.info("=" * 72)
    logger.info("  DONE  segments=%d resolved=%d missing_cache=%d missing_clip=%d",
                totals["segments"], totals["resolved"], totals["missing_cache"],
                totals["missing_clip"])
    logger.info("        tools_written=%d video_level_excluded=%d unknown_structure=%d",
                totals["tools"], totals["skipped"], totals["unknown"])
    logger.info("=" * 72)
    if not args.dry_run:
        logger.info("Point the pipelines at the context cache by setting "
                    "scripts.anticipation.paths.context_tool_cache_root: %s",
                    dst_root)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build the PNR-truncated context tool cache.")
    p.add_argument("--config", required=True, help="Path to anticipation config YAML.")
    p.add_argument("--datasets", default=None,
                   help="Comma-separated datasets (override).")
    p.add_argument("--src-root", default=None,
                   help="Source cache root (default: cfg.tool_cache_root()).")
    p.add_argument("--dst-root", default=None,
                   help="Destination cache root (default: "
                        "cfg.context_tool_cache_root() or sibling "
                        "VideoWorldOODContextCache).")
    p.add_argument("--no-sidecars", action="store_true",
                   help="Skip the depth_maps/ and scene_flow/ sidecar folders "
                        "(JSON + clip features only).")
    p.add_argument("--dry-run", action="store_true",
                   help="Plan only; do not write any files.")
    run(p.parse_args())


if __name__ == "__main__":
    main()
