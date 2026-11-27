"""
Frame-key normalisation for perception caches (setup/AGENTIC_EVALUATION.md, tenth review).

Every frame-keyed cache SHOULD key an entry by the native frame index of the frame it
describes. Two writer conventions in this project's caches violate that, and the evaluator —
which windows in native frames — silently reads the wrong frames when they do:

``scaled``      keys are ``i * frame_interval`` for native frame ``i``. The old seek-based
                sampler trusted ``CAP_PROP_FRAME_COUNT``, which over-reports on VFR files
                (488 for a 122-frame clip); seeking past the end returns the NEXT sequential
                frame, so ``n`` entries hold the first ``n`` native frames under inflated keys.
                Detected by: keys are exactly ``0, k, 2k, …`` AND their count matches the
                video's native frame count. Repair: ``native = key // k``.
``positional``  keys are the sampled POSITION ``i``, i.e. native frame ``i * k``. Detected by:
                keys are exactly ``0, 1, 2, …`` AND their count matches ``native / k``.
                Repair: ``native = key * k``.
``native``      keys already are native frame indices (the contract). Nothing to do.

Anything else is reported as ``unknown`` and the caller refuses to score rather than guess:
mis-keyed evidence must never look like a measured value (§3.3 four-way status).

Verified on OOPS 8714 (2026-09-18): the original's ``object_detector`` cache holds 122 entries
keyed 0…484 for a 122-frame clip; all 122 entries are distinct, consecutive keys differ by 1–2 px
of object motion and the ``man`` detections of the landing appear at keys 400–484 — the frames are
sequential, so ``native = key // 4`` is exact.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# caches whose top-level maps are keyed by frame, and the event lists that carry frame fields
FRAME_MAPS = (
    "frame_contacts", "frame_graphs", "frame_detections", "frame_depths", "frame_relations",
    "frame_poses", "frame_obbs", "frame_flows", "frames",
)
EVENT_LISTS = ("contact_events", "occlusion_events", "relation_events", "events")
# ``object_tracker`` keys nothing at the top level: every trajectory point, ``frames_visible`` /
# ``frames_occluded`` and ``first_seen`` / ``last_seen`` carry frame indices instead (remapped too)
EVENT_FRAME_FIELDS = ("frame", "start_frame", "end_frame", "peak_frame", "onset_frame")

CONVENTION_NATIVE = "native"
CONVENTION_SCALED = "scaled"
CONVENTION_POSITIONAL = "positional"
CONVENTION_UNKNOWN = "unknown"
CACHE_KEYS_VERSION = "cache_keys_v1"


def _int_keys(m: Any) -> List[int]:
    if not isinstance(m, dict):
        return []
    return sorted(int(k) for k in m if str(k).lstrip("-").isdigit())


def _track_frames(data: Dict[str, Any]) -> List[int]:
    """Sorted union of the frames an ``object_tracker`` cache's trajectories mention."""
    tracks = data.get("tracks")
    if not isinstance(tracks, dict):
        return []
    frames = set()
    for tr in tracks.values():
        if not isinstance(tr, dict):
            continue
        for pt in tr.get("trajectory") or []:
            if isinstance(pt, dict) and isinstance(pt.get("frame"), (int, float)):
                frames.add(int(pt["frame"]))
        for key in ("frames_visible", "frames_occluded"):
            frames.update(int(f) for f in (tr.get(key) or []) if isinstance(f, (int, float)))
    return sorted(frames)


def _primary_map(data: Dict[str, Any]) -> Tuple[str, List[int]]:
    for name in FRAME_MAPS:
        keys = _int_keys(data.get(name))
        if keys:
            return name, keys
    # the tracker keys nothing at the top level: its frames live inside every trajectory
    keys = _track_frames(data)
    if keys:
        return "tracks", keys
    return "", []


def _remap_tracks(tracks: Dict[str, Any], to_native) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tid, tr in tracks.items():
        if not isinstance(tr, dict):
            out[tid] = tr
            continue
        t2 = dict(tr)
        traj = []
        for pt in tr.get("trajectory") or []:
            if isinstance(pt, dict) and isinstance(pt.get("frame"), (int, float)):
                p2 = dict(pt)
                p2["frame"] = to_native(int(pt["frame"]))
                traj.append(p2)
            else:
                traj.append(pt)
        if "trajectory" in tr:
            t2["trajectory"] = traj
        for key in ("frames_visible", "frames_occluded"):
            if isinstance(tr.get(key), list):
                t2[key] = [to_native(int(f)) for f in tr[key] if isinstance(f, (int, float))]
        for key in ("first_seen", "last_seen"):
            if isinstance(tr.get(key), (int, float)):
                t2[key] = to_native(int(tr[key]))
        out[tid] = t2
    return out


def _uniform_step(keys: List[int]) -> int:
    """The common spacing of a regularly strided key list (0 when irregular)."""
    if len(keys) < 2:
        return 0
    step = keys[1] - keys[0]
    if step <= 0:
        return 0
    return step if all(b - a == step for a, b in zip(keys, keys[1:])) else 0


def detect_convention(data: Dict[str, Any], interval: int, native_frames: Optional[int]) -> Tuple[str, int]:
    """``(convention, scale)`` for one cache. ``scale`` is the factor between key and native frame.

    The stride is taken from the keys themselves when the cache's metadata does not declare a
    ``frame_interval`` (the contact and scene-graph caches declare none).
    """
    name, keys = _primary_map(data)
    if not name or len(keys) < 3:
        return CONVENTION_NATIVE, 1
    n = len(keys)
    step = _uniform_step(keys)
    k = max(1, int(interval or 1))
    if step > 1:
        k = step                                   # the keys' own spacing wins over declared metadata
    dense = keys == list(range(n))
    strided = step > 1 and keys == [i * step for i in range(n)]
    if dense:
        # positional keys: entry i is native frame i*interval. Only a declared interval > 1 can tell
        # us so — a dense list is otherwise exactly what a native stride-1 cache looks like.
        if k > 1 and native_frames and abs(n * k - native_frames) <= k:
            return CONVENTION_POSITIONAL, k
        return CONVENTION_NATIVE, 1
    if strided:
        if native_frames is None:
            return CONVENTION_SCALED, k
        # a sparse NATIVE cache holds about native/k entries; a scaled one holds about `native`.
        # Anything markedly denser than sparse-native means the keys are inflated (a truncated
        # decode leaves fewer entries than the clip has frames but keeps the inflated keys).
        if n > (native_frames / k) * 1.5:
            return CONVENTION_SCALED, k
        if keys[-1] < native_frames:
            return CONVENTION_NATIVE, 1
        return CONVENTION_UNKNOWN, k
    if native_frames is None or keys[-1] < native_frames:
        return CONVENTION_NATIVE, 1
    return CONVENTION_UNKNOWN, k


def remap(data: Dict[str, Any], convention: str, scale: int) -> Dict[str, Any]:
    """A shallow copy of ``data`` whose frame keys and event frame fields are native indices."""
    if convention == CONVENTION_NATIVE or scale <= 1:
        return data

    def to_native(x: int) -> int:
        return x // scale if convention == CONVENTION_SCALED else x * scale

    out = dict(data)
    if isinstance(data.get("tracks"), dict) and _track_frames(data):
        out["tracks"] = _remap_tracks(data["tracks"], to_native)
    for name in FRAME_MAPS:
        m = data.get(name)
        if isinstance(m, dict) and _int_keys(m):
            out[name] = {str(to_native(int(kk))): vv for kk, vv in m.items() if str(kk).lstrip("-").isdigit()}
    for name in EVENT_LISTS:
        evs = data.get(name)
        if isinstance(evs, list) and evs and isinstance(evs[0], dict):
            new_evs = []
            for ev in evs:
                if not isinstance(ev, dict):
                    new_evs.append(ev)
                    continue
                e2 = dict(ev)
                for f in EVENT_FRAME_FIELDS:
                    if isinstance(e2.get(f), (int, float)):
                        e2[f] = to_native(int(e2[f]))
                if isinstance(e2.get("duration_frames"), (int, float)) and convention == CONVENTION_SCALED:
                    e2["duration_frames"] = max(1, int(e2["duration_frames"]) // scale)
                new_evs.append(e2)
            out[name] = new_evs
    out["_frame_keys"] = {"convention": convention, "scale": scale, "version": CACHE_KEYS_VERSION}
    return out
