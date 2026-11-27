"""
CheckContext (§5.2): scored window vs evidence-context window, instance
scope enforced at the cache-loader level, one-to-one instance matching.

Design (after the 2026-09-15/16 implementation reviews):

* The scored window is expressed through ``AlignmentSpec.windowed`` so every
  property the axis modules read (``pairs``, ``frame_bounds``,
  ``orig_compare_start``, ``window_start_gen``, ``series_start_row``)
  describes the SAME window.
* The evidence-context window is built from the native timelines with
  ``AlignmentSpec.pairs_for`` and may reach into the copied pre-PNR
  context of a future_only video; it is never scored.
* Scope is enforced by returning FILTERED caches from ``orig()`` / ``gen()``.
  Under an instance scope the tracker keeps exact track ids (original: the
  requested instances; candidate: their one-to-one matches), the detector
  cache is RE-DERIVED from those tracks (step-2 detections carry no track
  id), motion entries are kept by their ``track_id`` and point tracks are
  tied to a track through their ``seed_bbox``. Caches that can only be
  filtered by label are recorded as such, and ``scope_level`` is the
  WEAKEST level among the caches the check actually reads.
* Matching required-but-impossible is ``MATCH_NOT_PERFORMED``, not "none".
* Events overlapping the context window are kept and clamped, never dropped.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from evaluation.agentic.schema import (
    MATCH_AMBIGUOUS, MATCH_LABEL_LEVEL, MATCH_MATCHED, MATCH_NONE, MATCH_NOT_PERFORMED,
    MATCH_UNMATCHED_GEN, MATCH_UNMATCHED_ORIG, Check, Window,
)
from evaluation.scoring.alignment import AlignmentSpec, MODE_FULL_VIDEO
from evaluation.scoring.common import bbox_iou, norm_label
from evaluation.scoring.context import VideoPairContext

SLOT_OBJECT_KEYS = ("object", "occluder", "screen", "subject", "container", "support", "query_subject", "query_object")

# caches with no per-object structure: never filtered by scope
GLOBAL_CACHES = {"clip_extractor", "vjepa2_extractor", "vbench", "vbench_consistency", "vbench_quality",
                 "vbench_alignment", "vbench_motion", "vbench_semantic", "pixel_metrics",
                 "video_captioner", "frame_captioner", "vlm_discovery"}
OBJECT_KEYED = {
    "point_tracker": ("object_tracks",),
    "motion_estimator": ("object_motion", "object_motions", "objects"),
    "optical_flow_estimator": ("object_flows",),
    "scene_flow_estimator": ("object_scene_flows",),
    "material_classifier": ("object_materials",),
    "boxer_3d_obbs": ("fused_obbs", "objects"),
}
PAIR_KEYED_PER_FRAME = {"spatial_relation": ("frame_relations",), "contact_detector": ("frame_contacts",)}
# caches whose entries belong to objects (scope level is meaningful for them)
OBJECT_BEARING = set(OBJECT_KEYED) | set(PAIR_KEYED_PER_FRAME) | {
    "object_detector", "object_tracker", "depth_estimator", "scene_graph_builder", "scene_graph_builder_vlm",
    "vitpose_poses",
}


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


def gen_range_for_window(align: AlignmentSpec, window: Window) -> Tuple[int, int, bool]:
    """Half-open generated frame range for a window in seconds after the PNR (clipped to the compared window)."""
    lo, hi = align.default_window_start_gen, align.gen_num_frames
    if window.full:
        return lo, hi, False
    if window.seam:
        s, e = align.pnr_gen_frame - 1, align.pnr_gen_frame + 2
        return max(lo, s), min(hi, e), False
    start = align.seconds_to_gen_frame(0.0 if window.start_s is None else float(window.start_s))
    end = hi if window.end_s is None else align.seconds_to_gen_frame(float(window.end_s)) + 1
    clipped = start < lo or end > hi
    return max(lo, start), min(hi, end), clipped


def context_range(align: AlignmentSpec, start_gen: int, end_gen: int,
                  context_before_s: float, context_after_s: float) -> Tuple[int, int]:
    """Evidence-context range on the native generated timeline (may precede the compared window)."""
    before = int(round(float(context_before_s or 0.0) * align.gen_fps))
    after = int(round(float(context_after_s or 0.0) * align.gen_fps))
    return max(0, start_gen - before), min(align.gen_num_frames, end_gen + after)


def window_pairs(align: AlignmentSpec, window: Window, context_before_s: float = 0.0,
                 context_after_s: float = 0.0) -> Tuple[AlignmentSpec, List[Tuple[int, int]], bool]:
    """(windowed alignment spec, evidence-context pairs, clipped)."""
    if align.gen_num_frames <= 0 or align.orig_num_frames <= 0:
        return copy.copy(align), [], False
    s, e, clipped = gen_range_for_window(align, window)
    scored = align.windowed(s, e)
    cs, ce = context_range(align, s, e, context_before_s, context_after_s)
    context = align.pairs_for(cs, ce)
    return scored, context, clipped


def independent_side_pairs(align: AlignmentSpec) -> List[Tuple[int, int]]:
    """Evidence pairs for a tempo-free comparison (§5.6.1): the i-th pair joins the frame at the
    same FRACTION of each side's complete compared future, so a 1.5 s generation is shown against
    all 3 s of the original rather than its first half."""
    o_lo, o_hi = align.orig_compare_start, align.orig_num_frames
    g_lo, g_hi = align.window_start_gen, align.gen_num_frames
    if align.independent_bounds:                        # honours the tempo cap on the generated future
        o_lo, o_hi = align.frame_bounds("orig")
        g_lo, g_hi = align.frame_bounds("gen")
    o_frames = list(range(max(0, o_lo), max(o_lo, o_hi)))
    g_frames = list(range(max(0, g_lo), max(g_lo, g_hi)))
    if not o_frames or not g_frames:
        return []
    k = max(len(o_frames), len(g_frames))
    if k == 1:
        return [(o_frames[0], g_frames[0])]
    return [(o_frames[int(round(i * (len(o_frames) - 1) / (k - 1)))],
             g_frames[int(round(i * (len(g_frames) - 1) / (k - 1)))]) for i in range(k)]


def sample_count(scored_pairs: Sequence[Tuple[int, int]], orig_interval: int = 1, gen_interval: int = 1) -> int:
    """Theoretical samples inside the scored window at the coarser side's sampling.

    Diagnostic only: eligibility uses ``executor.usable_samples`` (metric
    counts or counted evidence), never this number.
    """
    step = max(1, int(orig_interval or 1), int(gen_interval or 1))
    return int(np.ceil(len(scored_pairs) / step)) if scored_pairs else 0


# --------------------------------------------------------------------------
# Instances: one-to-one matching
# --------------------------------------------------------------------------


def _track_boxes(tracker: Dict[str, Any], track_key: str) -> Dict[int, List[float]]:
    tr = (tracker.get("tracks", {}) or {}).get(track_key) or {}
    out: Dict[int, List[float]] = {}
    for p in tr.get("trajectory", []) or []:
        if isinstance(p, dict) and p.get("bbox") is not None and p.get("visible", True):
            try:
                out[int(p.get("frame"))] = [float(x) for x in p["bbox"]]
            except (TypeError, ValueError):
                continue
    return out


def _track_label(tracker: Dict[str, Any], key: str) -> str:
    tr = (tracker.get("tracks", {}) or {}).get(key) or {}
    return norm_label(tr.get("label", "") or key)


def _tracks_with_label(tracker: Dict[str, Any], label: str) -> List[str]:
    return [k for k in (tracker.get("tracks", {}) or {}) if _track_label(tracker, k) == label]


def _mean_iou(o_boxes: Dict[int, List[float]], g_boxes: Dict[int, List[float]],
              pairs: Sequence[Tuple[int, int]]) -> Optional[float]:
    ious = [bbox_iou(o_boxes[o], g_boxes[g]) for o, g in pairs if o in o_boxes and g in g_boxes]
    return float(np.mean(ious)) if ious else None


def _assign(score: np.ndarray) -> List[Tuple[int, int]]:
    """Maximum-score one-to-one assignment (Hungarian when scipy is present)."""
    if score.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(-score)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:  # greedy fallback
        out, used_r, used_c = [], set(), set()
        for r, c in sorted(((r, c) for r in range(score.shape[0]) for c in range(score.shape[1])),
                           key=lambda rc: -score[rc[0], rc[1]]):
            if r in used_r or c in used_c:
                continue
            out.append((r, c)); used_r.add(r); used_c.add(c)
        return out


def match_instances_one_to_one(orig_tracker: Dict[str, Any], gen_tracker: Dict[str, Any],
                               instances: Sequence[str], pairs: Sequence[Tuple[int, int]],
                               iou_floor: float = 0.1, ambiguity_margin: float = 0.1
                               ) -> Dict[str, Tuple[str, Optional[str], Dict[str, float]]]:
    """Match requested original instances to candidate tracks, one-to-one within each label.

    Returns {instance: (outcome, matched candidate track key, per-candidate mean IoU)}.
    Bare labels (not track keys) resolve at ``label_level``; instances absent from the
    original tracker are ``unmatched_orig``. Two originals can never share a candidate.
    """
    out: Dict[str, Tuple[str, Optional[str], Dict[str, float]]] = {}
    o_tracks = orig_tracker.get("tracks", {}) or {}
    by_label: Dict[str, List[str]] = {}
    for inst in instances:
        if inst in o_tracks:
            by_label.setdefault(_track_label(orig_tracker, inst), []).append(inst)
        elif any(_track_label(orig_tracker, k) == norm_label(inst) for k in o_tracks):
            out[inst] = (MATCH_LABEL_LEVEL, None, {})
        else:
            out[inst] = (MATCH_UNMATCHED_ORIG, None, {})
    for label, insts in by_label.items():
        cands = _tracks_with_label(gen_tracker, label)
        o_boxes = {i: _track_boxes(orig_tracker, i) for i in insts}
        g_boxes = {c: _track_boxes(gen_tracker, c) for c in cands}
        score = np.full((len(insts), len(cands)), -1.0)
        for r, i in enumerate(insts):
            for c, gk in enumerate(cands):
                m = _mean_iou(o_boxes[i], g_boxes[gk], pairs)
                score[r, c] = -1.0 if m is None else m
        assigned = {r: c for r, c in _assign(score)} if cands else {}
        for r, inst in enumerate(insts):
            scores = {cands[c]: float(score[r, c]) for c in range(len(cands)) if score[r, c] >= 0}
            if not o_boxes[inst]:
                out[inst] = (MATCH_UNMATCHED_ORIG, None, scores)
                continue
            c = assigned.get(r)
            if c is None or score[r, c] < iou_floor:
                out[inst] = (MATCH_UNMATCHED_GEN, None, scores)
                continue
            others = sorted((score[r, k] for k in range(len(cands)) if k != c), reverse=True)
            if others and (score[r, c] - others[0]) < ambiguity_margin:
                out[inst] = (MATCH_AMBIGUOUS, None, scores)
                continue
            out[inst] = (MATCH_MATCHED, cands[c], scores)
    return out


# --------------------------------------------------------------------------
# Scope filtering of caches
# --------------------------------------------------------------------------


def _pair_labels(key: str) -> Optional[Tuple[str, str]]:
    parts = str(key).split("__")
    if len(parts) != 2:
        return None
    return norm_label(parts[0]), norm_label(parts[1])


def detections_from_tracks(tracker: Dict[str, Any], ids: Set[str], template: Dict[str, Any]) -> Dict[str, Any]:
    """Re-derive a detector cache from the selected tracks (exact instance identity, review-2 finding 1)."""
    out = {k: v for k, v in template.items() if k != "frame_detections"}
    fd: Dict[str, List[Dict[str, Any]]] = {}
    labels: Set[str] = set()
    for key, tr in (tracker.get("tracks", {}) or {}).items():
        if key not in ids:
            continue
        label = tr.get("label", key)
        labels.add(label)
        for p in tr.get("trajectory", []) or []:
            if not isinstance(p, dict) or not p.get("visible", True) or p.get("bbox") is None:
                continue
            b = [float(x) for x in p["bbox"]]
            fd.setdefault(str(int(p["frame"])), []).append({
                "label": label, "track_id": key, "bbox_2d": b, "confidence": 1.0,
                "centroid": p.get("center") or [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                "mask_area_px": p.get("mask_area_px", (b[2] - b[0]) * (b[3] - b[1])),
            })
    out["frame_detections"] = fd
    out["unique_objects"] = sorted(labels)
    out["derived_from_tracks"] = sorted(ids)
    return out


def _seed_frame_bbox(track: Dict[str, Any]) -> Optional[Tuple[int, List[float]]]:
    for p in track.get("trajectory", []) or []:
        if isinstance(p, dict) and p.get("visible", True) and p.get("bbox") is not None:
            return int(p["frame"]), [float(x) for x in p["bbox"]]
    return None


def _bbox_at_or_after(boxes: Dict[int, List[float]], frame: int) -> Optional[List[float]]:
    """The track's bbox at ``frame``, else at the nearest visible frame after it (the seed frame semantics)."""
    if frame in boxes:
        return boxes[frame]
    later = [f for f in boxes if f >= frame]
    return boxes[min(later)] if later else None


def point_track_keys_for_ids(pt: Dict[str, Any], tracker: Dict[str, Any], ids: Set[str],
                             iou_floor: float = 0.3) -> Set[str]:
    """Point-tracker entries (keyed label_idx) that belong to the selected tracks.

    Association is made AT THE SEED FRAME (``seed_frame``, default 0) — never against
    every frame of a trajectory, which would attach a point track to any object the
    requested one later passes through — and it is one-to-one (review-3 finding 4).
    """
    tracks = tracker.get("tracks", {}) or {}
    entries = [(k, v) for k, v in (pt.get("object_tracks", {}) or {}).items()
               if isinstance(v, dict) and v.get("seed_bbox")]
    wanted = [tid for tid in sorted(ids) if tid in tracks]
    if not entries or not wanted:
        return set()
    score = np.full((len(wanted), len(entries)), -1.0)
    for r, tid in enumerate(wanted):
        boxes = _track_boxes(tracker, tid)
        label = _track_label(tracker, tid)
        for c, (key, entry) in enumerate(entries):
            if norm_label(entry.get("label", "") or key) != label:
                continue
            seed_frame = int(entry.get("seed_frame", 0) or 0)
            box = _bbox_at_or_after(boxes, seed_frame)
            if box is not None:
                score[r, c] = bbox_iou([float(x) for x in entry["seed_bbox"]], box)
    keep: Set[str] = set()
    for r, c in _assign(score):
        if score[r, c] >= iou_floor:
            keep.add(entries[c][0])
    return keep


def labels_unique_in(tracker: Dict[str, Any], labels: Set[str]) -> bool:
    """True when every label has at most one track on this side — a label filter is then instance-exact."""
    tracks = tracker.get("tracks", {}) or {}
    if not tracks:
        return False
    counts: Dict[str, int] = {}
    for k, tr in tracks.items():
        lbl = norm_label(tr.get("label", "") or k)
        counts[lbl] = counts.get(lbl, 0) + 1
    return all(counts.get(lbl, 0) <= 1 for lbl in labels)


def scope_filter(tool: str, data: Dict[str, Any], ids: Set[str], labels: Set[str],
                 pair_allow: Optional[Set[Tuple[str, str]]] = None,
                 tracker: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    """Return (filtered copy, level) where level ∈ {instance, label, global}.

    ``ids`` are exact track keys to keep on this side; ``labels`` the bare
    labels the check is about; ``tracker`` the SAME side's raw tracker cache
    (needed to re-derive detections and to tie point tracks to ids).
    """
    if not data or tool in GLOBAL_CACHES or (not ids and not labels):
        return data, "global" if tool in GLOBAL_CACHES else "label"
    level = "label"

    def _label_ok(name: Any) -> bool:
        return norm_label(str(name)) in labels

    def _pair_ok(a: str, b: str) -> bool:
        la, lb = norm_label(a), norm_label(b)
        if pair_allow:
            return (la, lb) in pair_allow or (lb, la) in pair_allow
        return la in labels and lb in labels

    if tool == "object_detector" and ids and tracker and tracker.get("tracks"):
        return detections_from_tracks(tracker, ids, data), "instance"

    out = copy.deepcopy(data)
    if tool == "object_tracker" and isinstance(out.get("tracks"), dict):
        if ids:
            out["tracks"] = {k: v for k, v in out["tracks"].items() if k in ids}
            level = "instance"
        else:
            out["tracks"] = {k: v for k, v in out["tracks"].items() if _label_ok(v.get("label", "") or k)}
        occ = out.get("occlusion_events")
        if isinstance(occ, list):
            keep = set(out["tracks"])
            out["occlusion_events"] = [e for e in occ if not isinstance(e, dict)
                                       or e.get("track_id") in keep or _label_ok(e.get("label", ""))]
    if tool == "object_detector" and isinstance(out.get("frame_detections"), dict):
        has_ids = any(isinstance(d, dict) and d.get("track_id") is not None
                      for dets in out["frame_detections"].values() for d in (dets or []))
        fd = {}
        for f, dets in out["frame_detections"].items():
            if has_ids and ids:
                fd[f] = [d for d in (dets or []) if str(d.get("track_id")) in ids]
                level = "instance"
            else:
                fd[f] = [d for d in (dets or []) if _label_ok(d.get("label", ""))]
        out["frame_detections"] = fd
        if isinstance(out.get("unique_objects"), list):
            out["unique_objects"] = [u for u in out["unique_objects"] if _label_ok(u)]
    if tool == "motion_estimator":
        for key in OBJECT_KEYED[tool]:
            if isinstance(out.get(key), dict):
                if ids:
                    out[key] = {k: v for k, v in out[key].items()
                                if k in ids or (isinstance(v, dict) and str(v.get("track_id")) in ids)}
                    level = "instance"
                else:
                    out[key] = {k: v for k, v in out[key].items() if _label_ok(k)}
    elif tool == "point_tracker" and isinstance(out.get("object_tracks"), dict):
        entries = out["object_tracks"]
        tieable = bool(entries) and all(isinstance(v, dict) and v.get("seed_bbox") for v in entries.values())
        if ids and tracker and tracker.get("tracks") and tieable:
            keep = point_track_keys_for_ids(out, tracker, ids)
            out["object_tracks"] = {k: v for k, v in entries.items() if k in keep}
            level = "instance"
        else:
            # no seed_bbox -> point tracks cannot be tied to a track id: label level, reported as such
            out["object_tracks"] = {k: v for k, v in entries.items() if _label_ok(k)}
    else:
        for key in OBJECT_KEYED.get(tool, ()):
            if isinstance(out.get(key), dict):
                out[key] = {k: v for k, v in out[key].items() if k in ids or _label_ok(k)}
    if tool == "depth_estimator" and isinstance(out.get("frame_depths"), dict):
        for f, info in out["frame_depths"].items():
            if isinstance(info, dict) and isinstance(info.get("object_depths"), dict):
                info["object_depths"] = {k: v for k, v in info["object_depths"].items() if _label_ok(k)}
    for key in PAIR_KEYED_PER_FRAME.get(tool, ()):
        if isinstance(out.get(key), dict):
            for f, rels in out[key].items():
                if isinstance(rels, dict):
                    out[key][f] = {k: v for k, v in rels.items()
                                   if (_pair_labels(k) is not None and _pair_ok(*_pair_labels(k)))}
    if tool == "contact_detector" and isinstance(out.get("contact_events"), list):
        kept = []
        for ev in out["contact_events"]:
            if not isinstance(ev, dict):
                continue
            names = [ev.get(k) for k in ("object_a", "object_b", "obj_a", "obj_b", "subject", "object", "source", "target")
                     if ev.get(k)]
            pair = ev.get("pair")
            if not names and isinstance(pair, (list, tuple)) and len(pair) == 2:
                names = [str(pair[0]), str(pair[1])]            # contact_detector stores the pair as a list
            elif not names and isinstance(pair, str):
                pl = _pair_labels(pair)
                names = list(pl) if pl else []
            if len(names) >= 2:
                if _pair_ok(names[0], names[1]):
                    kept.append(ev)
            elif names:
                if _label_ok(names[0]):
                    kept.append(ev)
            else:
                kept.append(ev)
        out["contact_events"] = kept
    if tool in ("scene_graph_builder", "scene_graph_builder_vlm") and isinstance(out.get("frame_graphs"), dict):
        for f, g in out["frame_graphs"].items():
            if not isinstance(g, dict):
                continue
            if isinstance(g.get("objects"), list):
                g["objects"] = [o for o in g["objects"]
                                if _label_ok(o.get("label", o) if isinstance(o, dict) else o)]
            if isinstance(g.get("relations"), list):
                g["relations"] = [r for r in g["relations"] if isinstance(r, dict)
                                  and _pair_ok(str(r.get("source", r.get("subject", ""))),
                                               str(r.get("target", r.get("object", ""))))]
    if tool == "vitpose_poses" and labels and "person" not in labels:
        out["poses"] = {}
    return out, level


# --------------------------------------------------------------------------
# Fact filtering for skills (frame windows)
# --------------------------------------------------------------------------

_FRAME_KEYED = ("frame_detections", "frame_relations", "frame_contacts", "frame_depths",
                "frame_graphs", "camera_poses", "frame_captions", "poses")
_EVENT_START_KEYS = ("start_frame", "onset_frame", "disappear_frame", "occlusion_start", "frame")
_EVENT_END_KEYS = ("end_frame", "offset_frame", "reappear_frame", "occlusion_end")


def _event_span(ev: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], Optional[str], Optional[str]]:
    sk = next((k for k in _EVENT_START_KEYS if isinstance(ev.get(k), (int, float)) and not isinstance(ev.get(k), bool)), None)
    ek = next((k for k in _EVENT_END_KEYS if isinstance(ev.get(k), (int, float)) and not isinstance(ev.get(k), bool)), None)
    s = int(ev[sk]) if sk else None
    e = int(ev[ek]) if ek else None
    return s, e, sk, ek


def _reindex_event(ev: Dict[str, Any], lo: int, hi: Optional[int]) -> Dict[str, Any]:
    """Clamp an event to [lo, hi) and re-index; boundary crossings are recorded, not hidden."""
    q = dict(ev)
    s, e, sk, ek = _event_span(ev)
    if sk is not None and s < lo:
        q["truncated_start"] = True
        q[sk] = lo
    if ek is not None and hi is not None and e >= hi:
        q["truncated_end"] = True
        q[ek] = hi - 1
    for k in _EVENT_START_KEYS + _EVENT_END_KEYS:
        if isinstance(q.get(k), (int, float)) and not isinstance(q.get(k), bool):
            q[k] = int(q[k]) - lo
    for k in ("frames", "frames_occluded"):
        if isinstance(q.get(k), list):
            q[k] = [int(f) - lo for f in q[k] if isinstance(f, (int, float)) and lo <= int(f) and (hi is None or int(f) < hi)]
    return q


def filter_facts_window(facts: Dict[str, Dict[str, Any]], lo: int, hi: Optional[int]) -> Dict[str, Dict[str, Any]]:
    """Keep frame-keyed entries, trajectory points and OVERLAPPING events in [lo, hi); re-index from lo."""
    out = copy.deepcopy(facts)

    def _in(f: Any) -> bool:
        return isinstance(f, (int, float)) and int(f) >= lo and (hi is None or int(f) < hi)

    for data in out.values():
        if not isinstance(data, dict):
            continue
        for key in _FRAME_KEYED:
            if isinstance(data.get(key), dict):
                data[key] = {str(int(k) - lo): v for k, v in data[key].items()
                             if str(k).lstrip("-").isdigit() and _in(int(k))}
        tracks = data.get("tracks")
        if isinstance(tracks, dict):
            for tr in tracks.values():
                traj = tr.get("trajectory")
                if isinstance(traj, list):
                    kept = []
                    for p in traj:
                        f = p.get("frame") if isinstance(p, dict) else None
                        if f is not None and _in(int(f)):
                            q = dict(p); q["frame"] = int(f) - lo
                            kept.append(q)
                    tr["trajectory"] = kept
                for k in ("frames_visible", "frames_occluded"):
                    if isinstance(tr.get(k), list):
                        tr[k] = [int(f) - lo for f in tr[k] if _in(f)]
        for key in ("contact_events", "occlusion_events"):
            evs = data.get(key)
            if isinstance(evs, list):
                kept = []
                for ev in evs:
                    if not isinstance(ev, dict):
                        continue
                    s, e, sk, ek = _event_span(ev)
                    if s is None:
                        kept.append(_reindex_event(ev, lo, hi))
                        continue
                    end = e if e is not None else s
                    overlaps = end >= lo and (hi is None or s < hi)
                    if overlaps:
                        kept.append(_reindex_event(ev, lo, hi))
                data[key] = kept
    return out


def filter_facts_instances(facts: Dict[str, Dict[str, Any]], ids: Set[str], labels: Set[str],
                           pair_allow: Optional[Set[Tuple[str, str]]] = None) -> Dict[str, Dict[str, Any]]:
    """Scope a skill fact bundle: exact tracker ids, labels elsewhere (§5.2)."""
    if not ids and not labels:
        return facts
    tracker = facts.get("object_tracker") or {}
    return {tool: scope_filter(tool, data, ids, labels, pair_allow, tracker=tracker)[0] for tool, data in facts.items()}


# --------------------------------------------------------------------------
# CheckContext
# --------------------------------------------------------------------------


def check_instances(check: Check) -> List[str]:
    """Every object the check is about: listed objects AND skill slot values."""
    names: List[str] = [inst for group in check.objects for inst in group]
    for k in SLOT_OBJECT_KEYS:
        v = check.params.get(k)
        if isinstance(v, str) and v:
            names.append(v)
    seen: List[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return seen


@dataclass
class CheckContext(VideoPairContext):
    """A VideoPairContext restricted to one check's windows and instances.

    ``align`` is the WINDOWED spec (scored window). ``orig()`` / ``gen()``
    return scope-filtered caches when the check names objects.
    """

    check: Optional[Check] = None
    scored_pairs: List[Tuple[int, int]] = field(default_factory=list)
    context_pairs: List[Tuple[int, int]] = field(default_factory=list)
    instance_allow: Optional[Set[str]] = None          # requested original instances / labels
    labels_allow: Set[str] = field(default_factory=set)
    pair_allow: Optional[Set[Tuple[str, str]]] = None
    match_outcomes: Dict[str, str] = field(default_factory=dict)
    matched_gen: Dict[str, str] = field(default_factory=dict)
    samples: int = 0
    clipped: bool = False
    text: Optional[str] = None
    actor_enforced: bool = False       # §5a.2: the frozen actor replaced the per-check IoU assignment
    scope_levels: Dict[str, str] = field(default_factory=dict, repr=False)
    _scoped: Dict[Tuple[str, str], Dict[str, Any]] = field(default_factory=dict, repr=False)

    # -- scoped loaders --------------------------------------------------------
    def orig_raw(self, tool: str) -> Dict[str, Any]:
        return VideoPairContext.orig(self, tool)

    def gen_raw(self, tool: str) -> Dict[str, Any]:
        return VideoPairContext.gen(self, tool)

    def _ids_for(self, side: str) -> Set[str]:
        if not self.instance_allow:
            return set()
        if self.check is not None and not self.check.requires_instance_match:
            return set()                                    # label scopes never pretend to know ids
        return set(self.instance_allow) if side == "orig" else set(self.matched_gen.values())

    def _scoped_load(self, side: str, tool: str) -> Dict[str, Any]:
        key = (side, tool)
        if key not in self._scoped:
            raw = self.orig_raw(tool) if side == "orig" else self.gen_raw(tool)
            if self.instance_allow:
                tracker = self.orig_raw("object_tracker") if side == "orig" else self.gen_raw("object_tracker")
                filtered, level = scope_filter(tool, raw, self._ids_for(side), self.labels_allow, self.pair_allow,
                                               tracker=tracker)
                # a label filter IS instance-exact when every scoped label has a single track on this
                # side (pair-keyed caches carry labels only; review-3 finding 5)
                if level == "label" and tool in OBJECT_BEARING and self._ids_for(side) \
                        and labels_unique_in(tracker, self.labels_allow):
                    level = "instance"
                self.scope_levels[f"{side}:{tool}"] = level
                self._scoped[key] = filtered
            else:
                self._scoped[key] = raw
        return self._scoped[key]

    def orig(self, tool: str) -> Dict[str, Any]:
        return self._scoped_load("orig", tool)

    def gen(self, tool: str) -> Dict[str, Any]:
        return self._scoped_load("gen", tool)

    # -- derived ---------------------------------------------------------------
    @property
    def match_outcome(self) -> str:
        if not self.match_outcomes:
            return MATCH_NONE
        outcomes = set(self.match_outcomes.values())
        for bad in (MATCH_NOT_PERFORMED, MATCH_UNMATCHED_ORIG, MATCH_UNMATCHED_GEN, MATCH_AMBIGUOUS):
            if bad in outcomes:
                return bad
        if outcomes == {MATCH_MATCHED}:
            return MATCH_MATCHED
        return MATCH_LABEL_LEVEL

    @property
    def scope_level(self) -> str:
        """The WEAKEST scope level among the object-bearing caches the check reads."""
        if not self.instance_allow or self.check is None:
            return "global"
        if not self.check.requires_instance_match:
            return "label"
        if self.match_outcome != MATCH_MATCHED:
            return "label"
        sides = ("gen",) if self.check.sides == "candidate" else ("orig", "gen")
        levels: List[str] = []
        for tool in self.check.tools or []:
            if tool not in OBJECT_BEARING:
                continue
            for side in sides:
                loader = self.orig if side == "orig" else self.gen
                raw = self.orig_raw(tool) if side == "orig" else self.gen_raw(tool)
                if not raw:
                    continue
                loader(tool)
                levels.append(self.scope_levels.get(f"{side}:{tool}", "label"))
        if not levels:
            return "instance"
        return "instance" if all(l == "instance" for l in levels) else "label"

    def frame_bounds_context(self, side: str) -> Tuple[int, Optional[int]]:
        """Half-open native-frame bounds of the evidence-context window."""
        if not self.context_pairs:
            return 0, None
        idx = 0 if side == "orig" else 1
        frames = [p[idx] for p in self.context_pairs]
        return min(frames), max(frames) + 1

    def frame_bounds_scored(self, side: str) -> Tuple[int, Optional[int]]:
        if not self.scored_pairs:
            return 0, None
        idx = 0 if side == "orig" else 1
        frames = [p[idx] for p in self.scored_pairs]
        return min(frames), max(frames) + 1


def build_check_context(base: VideoPairContext, check: Check, text: Optional[str] = None,
                        orig_interval: int = 1, gen_interval: int = 1,
                        match: bool = True) -> CheckContext:
    """Derive a CheckContext: windowed alignment, evidence context, scope, matching."""
    scored_align, context, clipped = window_pairs(base.align, check.window, check.context_before_s, check.context_after_s)
    scored_pairs = list(scored_align.pairs)
    if check.is_semantic:
        # §5.6.1: a set / DTW comparison examines EACH side's complete future; the common-duration
        # window would truncate the original against a shorter or faster generation. The generated
        # future is capped at the span that corresponds to the original's under the tempo (review 8).
        scored_align.independent_bounds = True
        scored_align.gen_future_cap_s = getattr(base.align, "gen_future_cap_s", None)
        scored_align.estimated_tempo = getattr(base.align, "estimated_tempo", None)
        scored_align.warp_knots = None                      # never warped
        # the Verifier's evidence (facts + frame grid) is built from these pairs: pair the two
        # complete futures by FRACTION of each side's own duration so neither is cut short
        scored_pairs = context = independent_side_pairs(scored_align)
    params = dict(base.params)
    if check.params.get("focal_labels"):
        params["focal_labels"] = list(check.params["focal_labels"])     # the Planner's focal actors (§5.6.1)
    ctx = CheckContext(
        stem=base.stem, orig_dir=base.orig_dir, gen_dir=base.gen_dir, align=scored_align,
        params=params, prompts=list(base.prompts), setting=base.setting,
        check=check, scored_pairs=scored_pairs, context_pairs=context, clipped=clipped, text=text,
    )
    ctx._orig_cache, ctx._gen_cache = base._orig_cache, base._gen_cache
    ctx._orig_meta, ctx._gen_meta, ctx._clip = base._orig_meta, base._gen_meta, base._clip
    # frame-key repair is a property of the PAIR, not of one check: a tool first loaded inside a
    # check context must be normalised exactly as one loaded by the tempo estimate (tenth review)
    ctx.normalise_frame_keys = base.normalise_frame_keys
    ctx.frame_keys_report = base.frame_keys_report
    ctx.samples = sample_count(ctx.scored_pairs, orig_interval, gen_interval)

    instances = check_instances(check)
    if instances:
        ctx.instance_allow = set(instances)
        o_tr = ctx.orig_raw("object_tracker")
        ctx.labels_allow = {_track_label(o_tr, i) if i in (o_tr.get("tracks") or {}) else norm_label(i)
                            for i in instances}
        if check.objects and all(len(g) == 2 for g in check.objects):
            ctx.pair_allow = {(norm_label(g[0]), norm_label(g[1])) for g in check.objects}
        if match and check.requires_instance_match:
            g_tr = ctx.gen_raw("object_tracker")
            if not (o_tr.get("tracks") and g_tr.get("tracks")):
                for inst in instances:
                    ctx.match_outcomes[inst] = MATCH_NOT_PERFORMED
            else:
                results = match_instances_one_to_one(o_tr, g_tr, instances, context or ctx.scored_pairs)
                for inst, (outcome, gk, _) in results.items():
                    ctx.match_outcomes[inst] = outcome
                    if gk:
                        ctx.matched_gen[inst] = gk
                # §5a.2: the FROZEN actor wins over a per-check IoU assignment. IoU matching is
                # local and reruns per check, so two checks could silently name two different
                # objects "the actor" on one candidate; the frozen identity is one decision,
                # taken once, on multiple cues.
                a_o = params.get("actor_track_orig")
                a_g = params.get("actor_track_gen")
                if a_o and a_o in ctx.instance_allow:
                    if a_g:
                        ctx.matched_gen[a_o] = str(a_g)
                        ctx.match_outcomes[a_o] = MATCH_MATCHED
                        ctx.actor_enforced = True
                    else:
                        ctx.matched_gen.pop(a_o, None)
                        ctx.match_outcomes[a_o] = MATCH_AMBIGUOUS
                        ctx.actor_enforced = True
    return ctx
