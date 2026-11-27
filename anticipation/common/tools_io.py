"""
Precomputed tool-cache I/O for the ``model_tools`` (staged) pipeline.

Locates a video's precomputed perception-tool outputs and summarizes the
frames around the PNR into compact text for the reflection stage.  Supports
both cache layouts used in the codebase:

  * ``evaluation/tools`` layout:   ``<root>/<video_id>/<tool>.json``
  * flat per-video layout:         ``<root>/<video_id>_*/<tool>.json``

This generalizes the ad-hoc ``summarize_tool_data`` from the original
``s3_reflection`` script and removes its hardcoded paths.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Prompt-facing tool name → cache filename written by ``evaluation/run_tools.py``.
#: The reflection prompt offers ``pose_estimator``; run_tools saves ``vitpose_poses``.
TOOL_ALIASES: Dict[str, str] = {
    "pose_estimator": "vitpose_poses",
}

#: Every perception tool with a text summarizer — the full evidence set fed to
#: stage-3 reflection (``detection.tool_scope: all``) and to the anticipation
#: levels (``forecast.use_tool_context``).  Order = presentation order in
#: prompts (most directly failure-relevant first).
ALL_TOOLS: List[str] = [
    "contact_detector",
    "motion_estimator",
    "spatial_relation",
    "object_detector",
    "object_tracker",
    "scene_graph_builder",
    "pose_estimator",
    "depth_estimator",
]

_SEP = {"_", "-", "."}


def _prefix_matches(root: Path, stem: str) -> List[Path]:
    """Separator-bounded prefix matches of *stem* among *root*'s child dirs.

    Requiring the char after the prefix to be a separator avoids 'oops_100'
    colliding with 'oops_1004'.
    """
    return sorted(
        d for d in root.iterdir()
        if d.is_dir()
        and d.name.startswith(stem)
        and (len(d.name) == len(stem) or d.name[len(stem)] in _SEP)
    )


def resolve_tool_dir(
    cache_root: Path,
    video_id: str,
    dataset: Optional[str] = None,
    segment_id: Optional[int] = None,
) -> Optional[Path]:
    """Find the directory holding a video's precomputed tool JSONs.

    ``run_tools.py`` writes caches under ``<cache_root>/<dataset>/<stem>_<hash>/``
    where *stem* is the segment video filename stem (e.g. ``{vid}_seg{N}``), so
    the search covers, in order of preference:

    1. ``<root>/{video_id}_seg{segment_id}*`` (segment-qualified, hashed or not)
    2. ``<root>/{video_id}`` exact
    3. ``<root>/{video_id}<sep>*`` prefix — but **never** a directory that is
       clearly a *different* segment of the same video.

    Both ``cache_root/dataset`` (when *dataset* is given) and ``cache_root``
    itself are searched.  Returns ``None`` when nothing matches.
    """
    cache_root = Path(cache_root)
    roots = []
    if dataset:
        roots.append(cache_root / dataset)
    roots.append(cache_root)

    other_seg = re.compile(re.escape(video_id) + r"[_\-.]seg(\d+)")

    for root in roots:
        if not root.is_dir():
            continue

        # 1 — segment-qualified stem (matches run_tools' hashed dir names).
        if segment_id is not None:
            seg_stem = f"{video_id}_seg{segment_id}"
            exact_seg = root / seg_stem
            if exact_seg.is_dir():
                return exact_seg
            matches = _prefix_matches(root, seg_stem)
            if matches:
                if len(matches) > 1:
                    logger.warning(
                        "Multiple tool dirs match '%s': %s — using first.",
                        seg_stem, [m.name for m in matches],
                    )
                return matches[0]

        # 2 — exact video-id directory.
        exact = root / video_id
        if exact.is_dir():
            return exact

        # 3 — prefix match, excluding directories that belong to a
        #     *different* segment of the same video (using seg0's cache for
        #     seg1 would silently feed the wrong evidence to reflection).
        matches = []
        for d in _prefix_matches(root, video_id):
            m = other_seg.match(d.name)
            if m and segment_id is not None and int(m.group(1)) != segment_id:
                continue
            matches.append(d)
        if matches:
            if len(matches) > 1:
                logger.warning(
                    "Multiple tool dirs match '%s': %s — using first.",
                    video_id, [m.name for m in matches],
                )
            return matches[0]

    return None


def load_tool_json(tool_dir: Path, tool_name: str) -> Optional[Dict[str, Any]]:
    """Load ``<tool_dir>/<tool_name>.json`` (or its aliased cache file)."""
    candidates = [tool_name]
    alias = TOOL_ALIASES.get(tool_name)
    if alias:
        candidates.append(alias)
    for name in candidates:
        path = Path(tool_dir) / f"{name}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def summarize_tool(
    tool_name: str, tool_json: Dict[str, Any], target_frames: List[int],
) -> Any:
    """Summarize a (potentially huge) tool JSON down to the target frames.

    Knows the data shapes of the common perception tools; falls back to a
    short note for tools without a dedicated summarizer.
    """
    data = tool_json.get("data", {}) if isinstance(tool_json, dict) else {}

    if tool_name == "contact_detector":
        frames = data.get("frame_contacts", {})
        out: Dict[str, Any] = {}
        for f in target_frames:
            fc = frames.get(str(f))
            if fc:
                active = {k: v for k, v in fc.items() if v.get("in_contact")}
                if active:
                    out[str(f)] = active
        return out or "No active contacts in target frames."

    if tool_name == "motion_estimator":
        obj_motion = data.get("object_motion", {})
        out = {}
        for obj, d in obj_motion.items():
            vel = d.get("velocities", [])
            if vel:
                out[obj] = [vel[min(f, len(vel) - 1)] for f in target_frames]
        return out or "No motion data in target frames."

    if tool_name == "spatial_relation":
        frames = data.get("frame_relations", {})
        out = {}
        for f in target_frames:
            rels = frames.get(str(f))
            if isinstance(rels, dict):
                # run_tools cache: {"objA__objB": "<RCC-8 code>"} — keep all
                # but DC (disconnected), which carries no contact information.
                strong = {k: v for k, v in rels.items() if v != "DC"}
                if strong:
                    out[str(f)] = strong
            elif isinstance(rels, list):
                scored = [
                    r for r in rels
                    if isinstance(r, dict) and r.get("score", 0) > 0.5
                ]
                if scored:
                    out[str(f)] = scored
        return out or "No strong spatial relations in target frames."

    if tool_name in ("object_detector", "object_tracker"):
        # Report object labels present near the PNR.
        frame_objs = data.get("frame_objects") or data.get("frame_detections") or {}
        labels = set()
        for f in target_frames:
            for det in frame_objs.get(str(f), []) or []:
                lbl = det.get("label") or det.get("name")
                if lbl:
                    labels.add(lbl)
        if not labels and isinstance(data.get("objects"), list):
            labels.update(data["objects"])
        return sorted(labels) or "No detected objects in target frames."

    if tool_name == "scene_graph_builder":
        # run_tools writes ``data.frame_graphs[frame].{nodes, edges}`` with
        # edges keyed source_label/relation/target_label — NOT top-level
        # triplets.  Read that shape first (historically this branch only
        # looked for top-level keys and silently returned "no triplets" for
        # every run_tools cache), emitting canonical
        # {subject, predicate, object} dicts; legacy flat caches fall back
        # to their top-level lists.
        fg = data.get("frame_graphs") or {}
        if isinstance(fg, dict) and fg:
            # A baseline is a state, not the union of a recent window.  Use
            # the latest requested frame that is actually present; an empty
            # edge list at that frame is meaningful and must not fall back to
            # stale relations from an earlier frame.
            g: Dict[str, Any] = {}
            found = False
            for f in reversed(target_frames):
                key = str(f)
                if key in fg:
                    g = fg[key] or {}
                    found = True
                    break
                if f in fg:
                    g = fg[f] or {}
                    found = True
                    break
            triplets: List[Dict[str, str]] = []
            seen = set()
            for e in ((g.get("edges") or []) if found else []):
                if not isinstance(e, dict):
                    continue
                s = e.get("source_label") or e.get("source")
                p = e.get("relation") or e.get("type")
                o = e.get("target_label") or e.get("target")
                if not (s and p and o):
                    continue
                key = (str(s).lower(), str(p).lower(), str(o).lower())
                if key in seen:
                    continue
                seen.add(key)
                triplets.append({"subject": str(s), "predicate": str(p),
                                 "object": str(o)})
            return (triplets[:30] if triplets
                    else "No scene-graph edges in target frames.")
        triplets = data.get("triplets") or data.get("edges") or []
        return triplets[:30] if triplets else "No scene-graph triplets available."

    if tool_name == "pose_estimator":
        # run_tools' vitpose cache stores per-frame keypoints under "poses".
        frames = data.get("frame_poses") or data.get("poses") or {}
        present = [str(f) for f in target_frames if str(f) in frames]
        return {"frames_with_pose": present} if present else "No pose in target frames."

    if tool_name in ("depth_estimator", "point_tracker"):
        return f"{tool_name} cache present (dense; used numerically by stage 0)."

    return f"Tool '{tool_name}' output present (no text summarizer)."


# ──────────────────────────────────────────────────────────────────────
# Evidence distillation — keep the crucial facts, not everything.
# ──────────────────────────────────────────────────────────────────────


def _frame_order(keys: Any) -> List[str]:
    """Frame-dict keys sorted numerically (non-numeric keys last, stable)."""
    return sorted(keys, key=lambda s: (not str(s).isdigit(),
                                       int(s) if str(s).isdigit() else 0))


def _speed_of(v: Any) -> Optional[float]:
    """Best-effort scalar speed from one velocity entry (float | vector | dict)."""
    if isinstance(v, (int, float)):
        return abs(float(v))
    if isinstance(v, (list, tuple)) and v and all(
            isinstance(x, (int, float)) for x in v):
        return sum(float(x) ** 2 for x in v) ** 0.5
    if isinstance(v, dict):
        for k in ("speed", "magnitude", "velocity"):
            if isinstance(v.get(k), (int, float)):
                return abs(float(v[k]))
    return None


def _rel_str(r: Any, with_score: bool = False) -> str:
    """Render one spatial-relation entry as ``subject predicate object``."""
    if isinstance(r, dict):
        s = r.get("subject") or r.get("s") or r.get("object1") or ""
        p = r.get("predicate") or r.get("relation") or r.get("p") or ""
        o = r.get("object") or r.get("o") or r.get("object2") or ""
        base = " ".join(str(x) for x in (s, p, o) if x)
        if base:
            score = r.get("score")
            if with_score and isinstance(score, (int, float)):
                return f"{base} ({score:.2f})"
            return base
    return str(r)


def _distill_contacts(val: Dict[str, Any]) -> Any:
    """{frame: {pair: info}} → contacts at the decision point + window changes."""
    frames = _frame_order(val)
    if not frames:
        return val
    last_pairs = sorted(val.get(frames[-1], {}) or {})
    first_pairs = set(val.get(frames[0], {}) or {})
    out: Dict[str, Any] = {"at_decision_point": last_pairs}
    appeared = [p for p in last_pairs if p not in first_pairs]
    lost = sorted(first_pairs.difference(last_pairs))
    if appeared:
        out["new_in_window"] = appeared
    if lost:
        out["lost_in_window"] = lost
    return out


def _distill_motion(val: Dict[str, Any], top_k: int = 6) -> Any:
    """{object: [velocity, ...]} → top-k movers with last speed + trend."""
    objs: Dict[str, Any] = {}
    for obj, series in val.items():
        if not isinstance(series, list) or not series:
            continue
        speeds = [s for s in (_speed_of(x) for x in series) if s is not None]
        if not speeds:
            objs[obj] = {"last": series[-1]}
            continue
        entry: Dict[str, Any] = {"last_speed": round(speeds[-1], 3)}
        if len(speeds) >= 2:
            if speeds[-1] > speeds[0] * 1.2:
                entry["trend"] = "accelerating"
            elif speeds[-1] < speeds[0] * 0.8:
                entry["trend"] = "decelerating"
            else:
                entry["trend"] = "steady"
        objs[obj] = entry
    if not objs:
        return "No usable motion data in target frames."
    ranked = sorted(
        objs.items(),
        key=lambda kv: -(kv[1].get("last_speed", 0.0)
                         if isinstance(kv[1], dict) else 0.0),
    )
    return dict(ranked[:top_k])


def _distill_relations(val: Dict[str, Any], top_k: int = 10) -> Any:
    """{frame: [relations]} → top relations at the decision point + changes."""
    frames = _frame_order(val)
    if not frames:
        return val
    last_rels = val.get(frames[-1]) or []
    first_set = {_rel_str(r) for r in (val.get(frames[0]) or [])}
    ranked = sorted(
        (r for r in last_rels if isinstance(r, dict)),
        key=lambda r: -(r.get("score") or 0.0),
    ) or list(last_rels)
    out: Dict[str, Any] = {
        "at_decision_point": [_rel_str(r, with_score=True) for r in ranked[:top_k]],
    }
    changed = [_rel_str(r) for r in ranked[:top_k] if _rel_str(r) not in first_set]
    if changed:
        out["new_in_window"] = changed
    return out


#: Marker key stamped on distilled evidence; makes distillation idempotent
#: (re-distilling frame-keyed dicts that are no longer frame-keyed would
#: mangle them).  Stripped before prompt injection.
DISTILLED_MARK = "_distilled"


def distill_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Reduce raw per-tool summaries to the decision-relevant facts.

    Tool-aware: contacts/relations keep the **decision-point state plus what
    changed across the window** (the physics of an imminent failure lives in
    those deltas); motion keeps the top movers with speed + trend; inventories
    and triplets are capped.  Unknown shapes and string notes pass through
    untouched, and any per-tool failure falls back to the raw summary — the
    distilled view must never lose a tool entirely.

    Idempotent: evidence carrying :data:`DISTILLED_MARK` is returned as-is.
    """
    if evidence.get(DISTILLED_MARK):
        return evidence
    out: Dict[str, Any] = {DISTILLED_MARK: True}
    for name, val in evidence.items():
        try:
            if isinstance(val, str):
                out[name] = val
            elif name == "contact_detector" and isinstance(val, dict):
                out[name] = _distill_contacts(val)
            elif name == "motion_estimator" and isinstance(val, dict):
                out[name] = _distill_motion(val)
            elif name == "spatial_relation" and isinstance(val, dict):
                out[name] = _distill_relations(val)
            elif name in ("object_detector", "object_tracker") and isinstance(val, list):
                out[name] = val[:30]
            elif name == "scene_graph_builder" and isinstance(val, list):
                # Dedupe (repeated triplets are common) before capping.
                out[name] = list(dict.fromkeys(
                    _rel_str(t) if isinstance(t, dict) else str(t)
                    for t in val
                ))[:15]
            else:
                out[name] = val
        except Exception as exc:  # pragma: no cover - defensive per tool
            logger.warning("distill_evidence: '%s' fell back to raw (%s).",
                           name, exc)
            out[name] = val
    return out


def evidence_for_prompt(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Evidence view for prompt injection — internal marker keys removed."""
    return {k: v for k, v in evidence.items() if k != DISTILLED_MARK}


def compact_evidence(
    evidence: Dict[str, Any], max_chars: int = 4000,
) -> Dict[str, Any]:
    """Bound the serialized size of a tool-evidence dict for prompt injection.

    Long evidence (spatial relations / contacts over many frames) inflates
    every query's prompt and measurably degrades small VLMs' JSON-format
    compliance.  When the whole dict serializes under ``max_chars`` it is
    returned unchanged; otherwise each oversized tool value is replaced by a
    truncated JSON string with a ``…[truncated]`` marker — still readable
    evidence, just bounded.
    """
    def _size(obj: Any) -> int:
        return len(json.dumps(obj, ensure_ascii=False, default=str))

    if _size(evidence) <= max_chars:
        return evidence
    per_tool = max(max_chars // max(len(evidence), 1), 200)
    out: Dict[str, Any] = {}
    for name, val in evidence.items():
        s = json.dumps(val, ensure_ascii=False, default=str)
        out[name] = val if len(s) <= per_tool else s[:per_tool] + " …[truncated]"
    logger.debug("compact_evidence: %d chars -> ~%d chars (per-tool budget %d).",
                 _size(evidence), _size(out), per_tool)
    return out


def summarize_tools_for_frames(
    tool_dir: Path,
    tool_names: List[str],
    target_frames: List[int],
) -> Dict[str, Any]:
    """Load + summarize a set of tools for the given frames.

    Missing tools are reported rather than dropped, so the model can reason
    about what evidence was unavailable.
    """
    results: Dict[str, Any] = {}
    for name in tool_names:
        tj = load_tool_json(tool_dir, name)
        if tj is None:
            results[name] = "Error: tool output not found."
            continue
        results[name] = summarize_tool(name, tj, target_frames)
    return results


def end_target_frames(
    clip_num_frames: int, fps: float, frames_back: int,
) -> List[int]:
    """Absolute frame indices for the last ``frames_back`` frames of the clip.

    VideoContext clips are pre-PNR trimmed, so their frames are exactly the
    pre-PNR frames ``0 … clip_num_frames-1`` at the clip's native fps — the
    same native frame numbering the tool cache is keyed by (both derive from
    one segment video).  The **last context frame** ``clip_num_frames-1`` is
    therefore the decision point (PNR), and we walk ``frames_back`` frames
    back from it.  ``fps`` is accepted for API symmetry / logging only; the
    frame count is authoritative, so no fps multiply can misalign the index.
    """
    last = max(int(clip_num_frames) - 1, 0)
    start = max(last - max(frames_back, 1) + 1, 0)
    return list(range(start, last + 1))
