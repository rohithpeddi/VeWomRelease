"""
Corrected per-tool summarizers for the compressed-cache builder.

``tools_io.summarize_tool`` mis-reads three of the perception caches written
by ``evaluation/run_tools.py`` (that module is frozen, so the corrections
live here and are used by ``scripts/create_compressed_tool_cache.py``):

* **object_tracker** — the cache stores ``data.tracks`` (per-track ``label``,
  ``frames_visible``, ``trajectory``); the generic summarizer looks for
  ``frame_objects``/``frame_detections`` and always reports "No detected
  objects in target frames."
* **scene_graph_builder** — the cache stores per-frame graphs under
  ``data.frame_graphs[frame].edges`` (with ``source_label``/``relation``/
  ``target_label``); the generic summarizer looks for top-level
  ``data.triplets``/``data.edges`` and always reports "No scene-graph
  triplets available."
* **motion_estimator** — ``object_motion[*].velocities`` is a compact series
  over an object's *visible track points*, not per absolute frame; the
  generic summarizer indexes it with absolute frame numbers
  (``vel[min(f, len-1)]``), so late-appearing/occluded objects get the wrong
  (usually final, repeated) velocity.  The frame mapping lives in the
  tracker's trajectory, so the corrected summarizer joins the two caches.

All other tools delegate to ``tools_io.summarize_tool`` unchanged, and any
per-tool failure falls back to it — a tool is never lost to a correction.

Note: the *runtime* evidence path (``_load_tool_evidence``) and detection s3
reflection call the frozen summarizers directly and keep the old behaviour;
the persistent compressed cache built from THIS module is the correct
source, which is one more reason to build it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from anticipation.common import tools_io

logger = logging.getLogger(__name__)


def _summarize_tracker(tool_json: Dict[str, Any],
                       target_frames: List[int]) -> Any:
    """``data.tracks`` → labels of tracks visible/occluded in the window."""
    tracks = (tool_json.get("data", {}) or {}).get("tracks", {}) or {}
    window = set(int(f) for f in target_frames)
    visible: List[str] = []
    occluded: List[str] = []
    for track in tracks.values():
        label = str(track.get("label", "unknown"))
        if window & set(int(f) for f in track.get("frames_visible", []) or []):
            visible.append(label)
        elif window & set(int(f) for f in track.get("frames_occluded", []) or []):
            occluded.append(label)
    counts: Dict[str, int] = {}
    for lbl in visible:
        counts[lbl] = counts.get(lbl, 0) + 1
    out = [lbl if n == 1 else f"{lbl} x{n}" for lbl, n in sorted(counts.items())]
    out += [f"{lbl} (occluded)" for lbl in sorted(set(occluded) - set(counts))]
    return out or "No tracked objects in target frames."


def _edge_str(edge: Dict[str, Any]) -> str:
    s = edge.get("source_label") or edge.get("source") or ""
    r = edge.get("relation") or edge.get("type") or ""
    o = edge.get("target_label") or edge.get("target") or ""
    return " ".join(str(x) for x in (s, r, o) if x)


def _summarize_scene_graph(tool_json: Dict[str, Any],
                           target_frames: List[int]) -> Any:
    """``data.frame_graphs`` → decision-point triplets + window changes."""
    fg = (tool_json.get("data", {}) or {}).get("frame_graphs", {}) or {}
    present = [f for f in target_frames if str(f) in fg]
    if not present:
        return "No scene-graph data in target frames."

    def _triplets(frame: int) -> List[str]:
        edges = (fg.get(str(frame)) or {}).get("edges", []) or []
        return list(dict.fromkeys(
            t for t in (_edge_str(e) for e in edges if isinstance(e, dict)) if t
        ))

    at_pnr = _triplets(present[-1])
    first = set(_triplets(present[0]))
    out: Dict[str, Any] = {"at_decision_point": at_pnr}
    new = [t for t in at_pnr if t not in first]
    if new and present[-1] != present[0]:
        out["new_in_window"] = new
    return out if at_pnr else "No scene-graph edges in target frames."


def _visible_frames(track: Dict[str, Any]) -> List[int]:
    """Frames of the track's visible trajectory points, in trajectory order.

    ``velocities[i]`` in the motion cache is the transition between visible
    points ``i`` and ``i+1`` — this list is the frame axis for that series.
    """
    return [int(p.get("frame", -1))
            for p in (track.get("trajectory", []) or [])
            if isinstance(p, dict) and p.get("visible", True)]


def _summarize_motion(tool_json: Dict[str, Any], tool_dir: Path,
                      target_frames: List[int]) -> Any:
    """``data.object_motion`` → per-object velocities WITHIN the window.

    Joins the tracker cache to map each velocity sample to its actual frame
    pair; objects not visible in the window are reported by last-seen frame
    instead of being credited with stale velocities.
    """
    om = (tool_json.get("data", {}) or {}).get("object_motion", {}) or {}
    if not om:
        return "No motion data in target frames."
    tracker = tools_io.load_tool_json(Path(tool_dir), "object_tracker") or {}
    tracks = (tracker.get("data", {}) or {}).get("tracks", {}) or {}
    lo, hi = min(target_frames), max(target_frames)

    out: Dict[str, Any] = {}
    outside: List[str] = []
    for key, entry in om.items():
        vels = entry.get("velocities") or []
        if not vels:
            continue
        track = tracks.get(str(entry.get("track_id", "")))
        frames = _visible_frames(track) if track else []
        if len(frames) == len(vels) + 1:
            # Strict overlap with the window interior: a transition that
            # merely ENDS at the window start (arrival long before the
            # decision) is stale, not decision-window motion.
            in_window = [vels[i] for i in range(len(vels))
                         if frames[i] < hi and frames[i + 1] > lo]
            if in_window:
                out[key] = in_window
            else:
                last_seen = track.get("last_seen", frames[-1] if frames else "?")
                outside.append(f"{key} (last seen frame {last_seen})")
        else:
            # No usable frame mapping — take the most recent samples, one per
            # window transition, and mark the approximation.
            tail = vels[-max(1, len(target_frames) - 1):]
            out[f"{key} (recent motion, window mapping unavailable)"] = tail
    if out:
        return out
    if outside:
        return ("No tracked object motion within the decision window; "
                "moving earlier: " + ", ".join(sorted(outside)))
    return "No motion data in target frames."


def summarize_tools_for_frames(
    tool_dir: Path,
    tool_names: List[str],
    target_frames: List[int],
) -> Dict[str, Any]:
    """Corrected drop-in for ``tools_io.summarize_tools_for_frames``.

    Same contract (missing tools reported, never dropped); the three
    mis-read tools use the corrected summarizers above, everything else
    delegates to ``tools_io.summarize_tool``.
    """
    corrected = {
        "object_tracker": _summarize_tracker,
        "scene_graph_builder": _summarize_scene_graph,
    }
    results: Dict[str, Any] = {}
    for name in tool_names:
        tj = tools_io.load_tool_json(Path(tool_dir), name)
        if tj is None:
            results[name] = "Error: tool output not found."
            continue
        try:
            if name == "motion_estimator":
                results[name] = _summarize_motion(tj, Path(tool_dir), target_frames)
            elif name in corrected:
                results[name] = corrected[name](tj, target_frames)
            else:
                results[name] = tools_io.summarize_tool(name, tj, target_frames)
        except Exception as exc:  # pragma: no cover - defensive per tool
            logger.warning("Corrected summarizer for '%s' failed (%s); "
                           "falling back to tools_io.", name, exc)
            results[name] = tools_io.summarize_tool(name, tj, target_frames)
    return results
