"""
Cache → compact-text compression for the API-based pipelines.

Policy for API runs: **send everything, but compressed**. Instead of char-cap
truncation (`compact_evidence(…, max_chars)` — which cuts JSON mid-structure
and loses information), every cache type is rendered into a *lossless-enough*
compact text form: full object inventories, all contacts/relations/movers,
no `…[truncated]` markers — just terse notation instead of verbose JSON.

Three consumers:

* :func:`compress_tool_evidence` — per-tool renderers turning the raw
  perception-tool summaries (``tools_io.summarize_tools_for_frames``) into
  one short text line per tool.  The result dict carries
  ``tools_io.DISTILLED_MARK``, so the unchanged forecast pipeline
  (``_load_tool_evidence`` → ``distill_evidence`` idempotence) accepts a
  **pre-written** ``tool_evidence`` ThinkingCache slot as-is and injects it
  into every level/rollout prompt.
* The **persistent compressed cache** (``VideoWorldOODContextCompressedCache``)
  — :func:`write_compressed_evidence` / :func:`load_compressed_evidence`
  store/read the compressed evidence on disk, one ``<tool>.txt`` per tool
  (plus a combined ``evidence.json``), mirroring the tool-cache directory
  names so :func:`tools_io.resolve_tool_dir` finds them.  Built once by
  ``scripts/create_compressed_tool_cache.py``; the API driver auto-loads it
  into each segment's ``tool_evidence`` slot at run time.
* :func:`compress_thinking_cache` — renders a whole ThinkingCache file
  (slots + thought log) as a compact text report, for inspection and for
  feeding a full cache as context manually.

Documentation: ``setup/API_CACHE_COMPRESSION.md``.

Only imports from ``anticipation.common`` — nothing outside ``api_based/``
is modified.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from anticipation.common.tools_io import (
    DISTILLED_MARK,
    _distill_contacts,
    _distill_motion,
    _frame_order,
    _rel_str,
    _speed_of,
    resolve_tool_dir,
)

logger = logging.getLogger(__name__)

#: RCC-8 spatial-relation codes → compact gloss appended once per evidence
#: block, so the model can read `cup EC table` without a per-line expansion.
RCC8_LEGEND = ("RCC8: EC=touching, PO=overlapping, TPP/NTPP=inside, "
               "TPPi/NTPPi=contains, EQ=same-region")


def _json_min(obj: Any) -> str:
    """Minified JSON — the fallback text form for unknown shapes."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                      default=str)


def _pair(p: str) -> str:
    """Contact/relation pair key ``a__b`` → ``a↔b``."""
    return str(p).replace("__", "↔")


def _join(items: List[str], sep: str = ", ") -> str:
    return sep.join(str(x) for x in items if str(x))


def _fmt_range(frames: List[str]) -> str:
    """['110','111','115'] → '110-111,115' (compact frame-index ranges)."""
    idx = sorted(int(f) for f in frames if str(f).isdigit())
    if not idx:
        return _join([str(f) for f in frames])
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        runs.append(f"{start}-{prev}" if prev > start else str(start))
        start = prev = i
    runs.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(runs)


# ── Per-tool compressors ─────────────────────────────────────────────────
# Each accepts the RAW summarize_tool output *or* the already-distilled
# shape *or* a string note, and returns compact text.  Any failure falls
# back to minified JSON — compression must never lose a tool.

def _compress_contacts(val: Any) -> str:
    if isinstance(val, str):
        return val
    d = val
    # Raw {frame: {pair: info}} → distilled {at_decision_point, new, lost}.
    if isinstance(d, dict) and "at_decision_point" not in d:
        d = _distill_contacts(d)
    if not isinstance(d, dict):
        return _json_min(val)
    parts = []
    at = d.get("at_decision_point") or []
    parts.append("at PNR: " + (_join([_pair(p) for p in at]) or "none"))
    if d.get("new_in_window"):
        parts.append("new: " + _join([_pair(p) for p in d["new_in_window"]]))
    if d.get("lost_in_window"):
        parts.append("lost: " + _join([_pair(p) for p in d["lost_in_window"]]))
    return " | ".join(parts)


def _compress_motion(val: Any) -> str:
    if isinstance(val, str):
        return val
    if not isinstance(val, dict):
        return _json_min(val)
    # Raw {obj: [velocities]} → distilled {obj: {last_speed, trend}} — but
    # WITHOUT the top-k cap: send every mover, compressed.
    sample = next(iter(val.values()), None)
    d = val
    if isinstance(sample, list):
        d = _distill_motion(val, top_k=len(val) or 1)
    if not isinstance(d, dict):
        return _json_min(val)
    entries = []
    for obj, info in d.items():
        if isinstance(info, dict) and "last_speed" in info:
            trend = info.get("trend", "")
            entries.append((info["last_speed"],
                            f"{obj} v={info['last_speed']:g}"
                            + (f" {trend}" if trend else "")))
        elif isinstance(info, dict) and "last" in info:
            entries.append((0.0, f"{obj} last={_json_min(info['last'])}"))
        else:
            entries.append((0.0, f"{obj}={_json_min(info)}"))
    entries.sort(key=lambda e: -e[0])
    return _join([e[1] for e in entries], "; ") or "no motion data"


def _compress_relations(val: Any) -> str:
    if isinstance(val, str):
        return val
    if not isinstance(val, dict):
        return _json_min(val)
    # Distilled shape.
    if "at_decision_point" in val:
        parts = ["at PNR: " + (_join(val["at_decision_point"], "; ") or "none")]
        if val.get("new_in_window"):
            parts.append("new: " + _join(val["new_in_window"], "; "))
        return " | ".join(parts) + f" [{RCC8_LEGEND}]"
    # Raw {frame: {pair: rcc8_code}} or {frame: [relation dicts]}.
    frames = _frame_order(val)
    if not frames:
        return _json_min(val)
    last, first = val.get(frames[-1]) or {}, val.get(frames[0]) or {}

    def _render(rels: Any) -> Dict[str, str]:
        """→ {stable_key: rendered} for the new-vs-first diff."""
        if isinstance(rels, dict):        # {a__b: "EC"}
            return {f"{k}:{v}": f"{_pair(k)} {v}" for k, v in rels.items()}
        if isinstance(rels, list):        # [{subject, predicate, object, score}]
            return {_rel_str(r): _rel_str(r, with_score=True) for r in rels}
        return {}

    last_r, first_r = _render(last), _render(first)
    parts = ["at PNR: " + (_join(list(last_r.values()), "; ") or "none")]
    new = [txt for key, txt in last_r.items() if key not in first_r]
    if new:
        parts.append("new: " + _join(new, "; "))
    return " | ".join(parts) + f" [{RCC8_LEGEND}]"


def _compress_objects(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        labels = list(dict.fromkeys(str(x) for x in val))
        return f"{len(labels)} objects: " + _join(labels)
    return _json_min(val)


def _compress_scene_graph(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        triplets = list(dict.fromkeys(
            _rel_str(t) if isinstance(t, dict) else str(t) for t in val
        ))
        return _join(triplets, "; ") or "no triplets"
    # Corrected summarizer shape (tool_summaries._summarize_scene_graph):
    # decision-point triplets + what changed across the window.
    if isinstance(val, dict) and "at_decision_point" in val:
        parts = ["at PNR: " + (_join(val["at_decision_point"], "; ") or "none")]
        if val.get("new_in_window"):
            parts.append("new: " + _join(val["new_in_window"], "; "))
        return " | ".join(parts)
    return _json_min(val)


def _compress_pose(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and "frames_with_pose" in val:
        frames = val["frames_with_pose"] or []
        if not frames:
            return "no pose in target frames"
        return f"pose tracked in {len(frames)} target frames ({_fmt_range(frames)})"
    return _json_min(val)


_COMPRESSORS: Dict[str, Callable[[Any], str]] = {
    "contact_detector": _compress_contacts,
    "motion_estimator": _compress_motion,
    "spatial_relation": _compress_relations,
    "object_detector": _compress_objects,
    "object_tracker": _compress_objects,
    "scene_graph_builder": _compress_scene_graph,
    "pose_estimator": _compress_pose,
}


def compress_tool_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Raw (or distilled) per-tool summaries → ``{tool: compact_text}``.

    The result carries :data:`tools_io.DISTILLED_MARK`, so when it is
    pre-written into the ``tool_evidence`` ThinkingCache slot the unchanged
    forecast pipeline treats it as final: ``distill_evidence`` returns it
    as-is (idempotence mark) and — with the API configs' uncapped
    ``tool_evidence_max_chars`` — ``compact_evidence`` never truncates it.
    ``_augment_header`` then injects it into every level/rollout prompt.

    Per-tool failures fall back to minified JSON of the raw value — the
    compressed view must never lose a tool.
    """
    out: Dict[str, Any] = {DISTILLED_MARK: True}
    for name, val in evidence.items():
        if name == DISTILLED_MARK:
            continue
        fn = _COMPRESSORS.get(name)
        try:
            out[name] = fn(val) if fn else (
                val if isinstance(val, str) else _json_min(val)
            )
        except Exception as exc:  # pragma: no cover - defensive per tool
            logger.warning("compress_tool_evidence: '%s' fell back to raw "
                           "JSON (%s).", name, exc)
            out[name] = _json_min(val)
    return out


def evidence_chars(evidence: Dict[str, Any]) -> int:
    """Serialized size of an evidence dict as it would enter the prompt."""
    return len(json.dumps(
        {k: v for k, v in evidence.items() if k != DISTILLED_MARK},
        ensure_ascii=False, default=str,
    ))


# ── Persistent compressed cache (VideoWorldOODContextCompressedCache) ────
# Layout mirrors the tool cache so tools_io.resolve_tool_dir finds entries:
#   <root>/<dataset>/<segment_dir_name>/<tool>.txt     one text file per tool
#   <root>/<dataset>/<segment_dir_name>/evidence.json  combined + build meta

#: Combined-evidence filename inside each segment directory.
EVIDENCE_FILENAME = "evidence.json"


def write_compressed_evidence(
    dir_path: Path | str,
    evidence: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist compressed evidence: one ``<tool>.txt`` per tool + the
    combined ``evidence.json`` (evidence + build metadata).

    ``evidence.json`` is the **authoritative completeness marker** and is
    written LAST, atomically (temp file + ``os.replace``): the ``.txt``
    files are a human-readable mirror, and an interrupted build can never
    leave a directory that loads as partial evidence.
    """
    import os
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in evidence.items() if k != DISTILLED_MARK}
    for tool, text in clean.items():
        (dir_path / f"{tool}.txt").write_text(str(text), encoding="utf-8")
    payload: Dict[str, Any] = {"evidence": clean}
    if meta:
        payload["meta"] = meta
    tmp = dir_path / (EVIDENCE_FILENAME + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, dir_path / EVIDENCE_FILENAME)


def load_compressed_evidence_dir(dir_path: Path | str) -> Optional[Dict[str, Any]]:
    """Load one segment directory of the compressed cache.

    Only a **valid, non-empty** ``evidence.json`` counts — the per-tool
    ``.txt`` files are a human-readable mirror, never assembled into
    evidence (a crash between writing them and the atomic ``evidence.json``
    rename must not serve a partial tool set).  Returns the slot-ready dict
    (with the distillation mark, so the unchanged pipeline injects it
    verbatim), or ``None`` when the directory holds no complete evidence
    (callers fall back to runtime computation).
    """
    ev_file = Path(dir_path) / EVIDENCE_FILENAME
    if not ev_file.exists():
        return None
    try:
        payload = json.loads(ev_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Compressed cache: corrupt %s (%s) — treating the "
                       "entry as missing; rebuild it with "
                       "create_compressed_tool_cache.py --overwrite.",
                       ev_file, exc)
        return None
    evidence = payload.get("evidence")
    if not isinstance(evidence, dict) or not evidence:
        logger.warning("Compressed cache: %s has no evidence — treating the "
                       "entry as missing.", ev_file)
        return None
    return {**evidence, DISTILLED_MARK: True}


def is_complete_evidence_dir(dir_path: Path | str) -> bool:
    """True when the directory holds a valid, non-empty ``evidence.json``.

    The builder's skip-existing check — mere file existence is not enough
    (a corrupt file must be rebuilt, not skipped forever).
    """
    ev_file = Path(dir_path) / EVIDENCE_FILENAME
    if not ev_file.exists():
        return False
    try:
        payload = json.loads(ev_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    evidence = payload.get("evidence")
    return isinstance(evidence, dict) and bool(evidence)


def load_compressed_evidence(
    root: Path | str,
    video_id: str,
    dataset: Optional[str] = None,
    segment_id: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Locate + load a segment's compressed evidence under *root*.

    Directory resolution reuses :func:`tools_io.resolve_tool_dir` (the
    compressed cache mirrors the tool cache's directory names), so hashed
    segment directory names and both layout variants work unchanged.
    """
    d = resolve_tool_dir(Path(root), video_id,
                         dataset=dataset, segment_id=segment_id)
    if d is None:
        return None
    return load_compressed_evidence_dir(d)


# ── Whole-cache report ───────────────────────────────────────────────────

def _slot_line(name: str, slot: Dict[str, Any]) -> str:
    meta = []
    if slot.get("stage"):
        meta.append(str(slot["stage"]))
    if slot.get("confidence") is not None:
        meta.append(f"conf={slot['confidence']:.2f}")
    head = f"- {name}" + (f" [{', '.join(meta)}]" if meta else "")
    val = slot.get("value")
    if isinstance(val, str):
        return f"{head}: {val}"
    return f"{head}: {_json_min(val)}"


def compress_thinking_cache(data: Dict[str, Any],
                            include_thoughts: bool = True) -> str:
    """Render one ThinkingCache file (``to_dict()`` shape) as compact text.

    Every slot value is kept in full (nothing dropped), just rendered as
    one minified line per slot; the thought log becomes one line per step.
    Useful for inspection (`scripts/compress_api_cache.py --print`) and for
    handing an entire cache to a model as plain-text context.
    """
    lines = [
        f"=== ThinkingCache {data.get('video_id', '?')}"
        f" seg{data.get('segment_id', 0)}"
        f" ({data.get('dataset', '?')}, model={data.get('vlm_model', '?')},"
        f" horizon={data.get('horizon', '?')}) ===",
        "SLOTS:",
    ]
    slots = data.get("slots", {}) or {}
    if not slots:
        lines.append("- (none)")
    for name, slot in slots.items():
        lines.append(_slot_line(name, slot or {}))
    if include_thoughts:
        thoughts = data.get("thoughts", []) or []
        lines.append(f"THOUGHTS ({len(thoughts)}):")
        for t in thoughts:
            content = t.get("content")
            content_s = content if isinstance(content, str) else _json_min(content)
            conf = t.get("confidence")
            conf_s = f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
            lines.append(f"- [{t.get('order')}] {t.get('stage')}/{t.get('role')}"
                         f"{conf_s}: {content_s}")
    return "\n".join(lines)
