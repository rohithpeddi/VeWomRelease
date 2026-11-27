"""
Anticipation → Generation text conditioning.

Bridges the hierarchical anticipation pipeline's ``GlobalPrediction`` JSONs
(anticipation/common/schema/global_schema.py) to the Wan V2V generation
pipeline's per-chunk prompt format (the ``anticipation_prompts`` entries
consumed by ``scripts/run_generation_v2v.py``: ``positive_prompt`` /
``negative_prompt`` / ``events``).

Three conditioning settings, coarse → fine:

1. **event_text** — the Level-1 final event prediction sentence becomes the
   single prompt for the whole continuation (``build_event_prompt``).
2. **interaction_chunked** — Level-2 interaction anticipations (timestamped
   verb/object tuples) drive per-chunk prompts; optionally the chunk
   boundaries themselves are placed at interaction phase changes
   (``build_interaction_chunk_prompts`` + ``plan_interaction_chunks``).
3. **sg_chunked** — Level-3 scene-graph rollouts (nodes + subject/predicate/
   object edges + edge deltas) are woven into each chunk's narration on top
   of the interaction text (``build_scenegraph_chunk_prompts``).

This module is torch-free (importable on machines without GPU deps) and is
unit-testable in isolation.

Timestamp conventions
---------------------
Anticipation ``frames[*].timestamp_sec`` are seconds AFTER the PNR/decision
point (see global_schema.py).  Generation chunk windows are expressed on the
same post-PNR clock: chunk ``c`` covers ``[bounds[c][0], bounds[c][1])``
seconds where bounds derive from cumulative generated frames at the
generation FPS (Wan native: 16).
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: Rendering-style clause appended to every positive prompt (overridable).
DEFAULT_STYLE_SUFFIX = (
    "Realistic video, natural human motion, consistent lighting, "
    "objects keep their appearance and identity."
)

#: Method (top-level) folders searched for prediction trees under output_dir.
_PREDICTION_TREES = (
    os.path.join("TextualAnticipations", "Predictions"),
    "anticipation",
    "api_anticipation",
)

#: Restricted tree set: the finalized TextualAnticipations predictions only,
#: NOT the local ``anticipation`` / ``api_anticipation`` cache trees. Used
#: when the caller wants generation to consume only synced predictions.
_TEXTUAL_ONLY_TREES = (
    os.path.join("TextualAnticipations", "Predictions"),
)

#: Horizon suffixes tolerated on prediction stems (driver.out_stem()).
_HORIZON_SUFFIXES = ("", "_early", "_mid", "_late")

#: Slots of an interaction tuple, in narration order (global_schema.py).
INTERACTION_SLOTS = (
    "verb", "primary_object", "tool_object", "destination",
    "state_change_type", "final_state",
)


# ---------------------------------------------------------------------------
# Prediction discovery / loading
# ---------------------------------------------------------------------------

def prediction_stems(video_id: str, segment_id: int) -> List[str]:
    """Candidate filename stems for a segment's GlobalPrediction JSON.

    ``driver.out_stem()`` writes ``{video_id}`` for segment 0 and
    ``{video_id}_seg{N}`` otherwise, with an optional horizon suffix when
    several horizons were run.
    """
    bases = []
    if int(segment_id) == 0:
        bases.append(video_id)
    bases.append(f"{video_id}_seg{segment_id}")
    return [b + h for b in bases for h in _HORIZON_SUFFIXES]


def find_prediction_path(
    output_dir: str,
    dataset: str,
    video_id: str,
    segment_id: int,
    method: str = "agent",
    model: Optional[str] = None,
    predictions_root: Optional[str] = None,
    textual_only: bool = False,
) -> Optional[str]:
    """Locate a segment's GlobalPrediction JSON.

    Searched layouts (first hit wins)::

        {predictions_root}/{method}/{model}/{dataset}/{stem}.json
        {output_dir}/TextualAnticipations/Predictions/{method}/{model}/{dataset}/{stem}.json
        {output_dir}/anticipation/{method}/{model}/{dataset}/{stem}.json          # cache
        {output_dir}/api_anticipation/{method}/{model}/{dataset}/{stem}.json      # cache

    Parameters
    ----------
    method : str
        ``"agent"`` or ``"zero_shot"``.
    model : str, optional
        VLM key (e.g. ``"qwen25_vl_7b"``).  ``None`` matches any model
        directory (first alphabetical hit).
    predictions_root : str, optional
        Explicit root containing ``{method}/{model}/{dataset}`` trees; when
        given it is searched before (not instead of) the defaults.
    textual_only : bool
        When ``True``, restrict the ``output_dir`` search to
        ``TextualAnticipations/Predictions`` and skip the local
        ``anticipation`` / ``api_anticipation`` cache trees — so generation
        consumes only the finalized (synced) predictions, never the cache.
    """
    trees = _TEXTUAL_ONLY_TREES if textual_only else _PREDICTION_TREES
    roots = []
    if predictions_root:
        roots.append(predictions_root)
    roots.extend(os.path.join(output_dir, t) for t in trees)

    model_part = model if model else "*"
    for root in roots:
        for stem in prediction_stems(video_id, segment_id):
            pattern = os.path.join(
                root, method, model_part, dataset, f"{stem}.json",
            )
            hits = sorted(glob.glob(pattern))
            if hits:
                return hits[0]
    return None


def load_global_prediction(path: str) -> Optional[Dict[str, Any]]:
    """Read a GlobalPrediction JSON; ``None`` on missing/corrupt file."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

def get_event_text(
    pred: Dict[str, Any],
    include_mishap: bool = True,
) -> str:
    """The Level-1 final event prediction sentence (optionally + mishap)."""
    event = ((pred.get("event_prediction") or {}).get("event") or "").strip()
    parts = [event] if event else []
    if include_mishap:
        mishap = pred.get("mishap") or {}
        desc = (mishap.get("mishap_description") or "").strip()
        if desc and mishap.get("will_fail"):
            parts.append(desc)
    return " ".join(parts)


def get_detection_text(
    pred: Dict[str, Any],
    min_confidence: float = 0.0,
) -> str:
    """Early-Detection ``mishap`` sub-object → a continuation clause.

    The mishap description is used only when the model committed to a
    failure (``will_fail``) at or above ``min_confidence``; otherwise the
    clause describes an uneventful completion, so the "no mishap detected"
    signal still conditions the generator.  (Same wording as
    ``scripts/compile_closed_prompts.py`` so open- and closed-model runs
    stay comparable.)
    """
    mishap = pred.get("mishap") or {}
    desc = " ".join(str(mishap.get("mishap_description") or "").split())
    try:
        conf = float(mishap.get("confidence"))
    except (TypeError, ValueError):
        conf = 0.0
    if mishap.get("will_fail") and desc and conf >= min_confidence:
        if desc[-1] not in ".!?":
            desc += "."
        return f"As the video continues, the action goes wrong: {desc}"
    return ("As the video continues, the person completes the ongoing "
            "action smoothly, without mistakes or accidents.")


def interaction_frames(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Timestamped interaction rollout frames, sorted by time."""
    frames = (pred.get("interaction_anticipation") or {}).get("frames") or []
    return sorted(
        [f for f in frames if isinstance(f, dict)],
        key=lambda f: float(f.get("timestamp_sec", 0.0)),
    )


def scene_graph_frames(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Timestamped scene-graph rollout frames, sorted by time."""
    frames = (pred.get("scene_graph_anticipation") or {}).get("frames") or []
    return sorted(
        [f for f in frames if isinstance(f, dict)],
        key=lambda f: float(f.get("timestamp_sec", 0.0)),
    )


def frame_interactions(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All interactions of one rollout frame (primary first).

    Newer predictions carry a nested ``interactions`` list (primary +
    concurrent/unintended); older ones only the flat mirror fields — in
    that case a single-interaction list is synthesized from the mirrors.
    """
    nested = frame.get("interactions")
    if isinstance(nested, list) and nested:
        return [i for i in nested if isinstance(i, dict)]
    flat = {k: frame.get(k, "") for k in INTERACTION_SLOTS}
    return [flat] if any(str(v).strip() for v in flat.values()) else []


# ---------------------------------------------------------------------------
# Narration helpers
# ---------------------------------------------------------------------------

_GERUND_EXCEPTIONS = {
    "cut": "cutting", "put": "putting", "set": "setting", "sit": "sitting",
    "stir": "stirring", "chop": "chopping", "dip": "dipping",
    "rub": "rubbing", "grab": "grabbing", "wrap": "wrapping",
    "flip": "flipping", "drop": "dropping", "slip": "slipping",
    "tap": "tapping", "pat": "patting", "spin": "spinning",
    "tip": "tipping",
    "run": "running", "step": "stepping", "stop": "stopping",
    "swim": "swimming", "hit": "hitting", "get": "getting",
}


def gerund(verb: str) -> str:
    """Best-effort present participle of a taxonomy verb."""
    v = (verb or "").strip().lower()
    if not v:
        return ""
    v = v.split()[0]  # multi-word verbs: conjugate the head
    rest = (verb or "").strip().lower().split()[1:]
    if v in _GERUND_EXCEPTIONS:
        g = _GERUND_EXCEPTIONS[v]
    elif v.endswith("ie"):
        g = v[:-2] + "ying"
    elif v.endswith("e") and not v.endswith("ee"):
        g = v[:-1] + "ing"
    else:
        g = v + "ing"
    return " ".join([g] + rest)


def _the(noun: str) -> str:
    noun = (noun or "").strip()
    if not noun:
        return ""
    low = noun.lower()
    if low.startswith(("the ", "a ", "an ", "his ", "her ", "their ")):
        return noun
    return f"the {noun}"


def interaction_clause(inter: Dict[str, Any]) -> str:
    """One interaction tuple → a compact verb clause.

    ``{verb: pour, primary_object: water, tool_object: pot,
    destination: bowl}`` → ``"pouring the water with the pot toward the
    bowl"``.  Kept simple and template-driven — the fields are themselves
    VLM-generated free text.
    """
    verb = gerund(str(inter.get("verb", "")))
    if not verb:
        return ""
    parts = [verb]
    primary = _the(str(inter.get("primary_object", "")))
    if primary:
        parts.append(primary)
    tool = str(inter.get("tool_object", "")).strip()
    primary_raw = str(inter.get("primary_object", "")).strip().lower()
    if tool and tool.lower() not in ("", "none", "hand", "hands",
                                     primary_raw):
        parts.append(f"with {_the(tool)}")
    dest = str(inter.get("destination", "")).strip()
    if dest and dest.lower() not in ("", "none"):
        parts.append(f"toward {_the(dest)}")
    return " ".join(parts)


def interaction_sentence(frames_in_window: List[Dict[str, Any]]) -> str:
    """Interaction rollout frames of one chunk window → one sentence.

    Deduplicates repeated clauses (consecutive rollout frames usually
    describe the same ongoing action), sequences distinct primary phases
    with "then", lists concurrent/unintended interactions after
    "meanwhile", and closes with the LAST frame's ``final_state`` (the
    state the chunk should end in).
    """
    primary_seq: List[str] = []
    concurrent: List[str] = []
    last_final = ""
    for fr in frames_in_window:
        inters = frame_interactions(fr)
        if not inters:
            continue
        pc = interaction_clause(inters[0])
        if pc and pc not in primary_seq:
            primary_seq.append(pc)
            if pc in concurrent:  # promoted from concurrent to primary
                concurrent.remove(pc)
        for i in inters[1:]:
            c = interaction_clause(i)
            if c and c not in concurrent and c not in primary_seq:
                concurrent.append(c)
        f = str(inters[0].get("final_state", "")).strip()
        if f:
            last_final = f
    if not primary_seq and not concurrent:
        return ""
    if primary_seq:
        sent = "The person is " + ", then ".join(primary_seq)
    else:
        sent = "Meanwhile " + " and ".join(concurrent)
        concurrent = []
    if concurrent:
        sent += "; meanwhile " + " and ".join(concurrent)
    sent += "."
    if last_final:
        final = last_final[0].upper() + last_final[1:]
        if not final.endswith("."):
            final += "."
        sent += f" {final}"
    return sent


def _humanize_predicate(pred: str) -> str:
    return (pred or "").strip().replace("_", " ")


def _node_labels(sg_frame: Dict[str, Any]) -> Dict[str, str]:
    return {
        str(n.get("id")): str(n.get("label", n.get("id", "object")))
        for n in (sg_frame.get("nodes") or [])
        if isinstance(n, dict)
    }


def edge_clause(edge: Dict[str, Any], labels: Dict[str, str]) -> str:
    """One scene-graph edge → ``"the water is pouring from the pot"``."""
    subj = labels.get(str(edge.get("subject")), str(edge.get("subject", "")))
    obj = labels.get(str(edge.get("object")), str(edge.get("object", "")))
    predicate = _humanize_predicate(str(edge.get("predicate", "")))
    if not (subj and obj and predicate):
        return ""
    return f"{_the(subj)} is {predicate} {_the(obj)}"


def delta_clause(delta: Dict[str, Any], labels: Dict[str, str]) -> str:
    """One edge delta → an appearing/disappearing relation clause."""
    subj = labels.get(str(delta.get("subject")),
                      str(delta.get("subject", "")))
    obj = labels.get(str(delta.get("object")), str(delta.get("object", "")))
    predicate = _humanize_predicate(str(delta.get("predicate", "")))
    if not (subj and obj and predicate):
        return ""
    change = str(delta.get("change", "")).lower()
    if change == "removed":
        return f"{_the(subj)} is no longer {predicate} {_the(obj)}"
    return f"{_the(subj)} is now {predicate} {_the(obj)}"


def scene_graph_sentence(
    sg_frames_in_window: List[Dict[str, Any]],
    all_sg_frames: Optional[List[Dict[str, Any]]] = None,
    max_objects: int = 8,
    max_relations: int = 6,
    max_changes: int = 4,
) -> str:
    """Scene-graph frames of one chunk window → a narration fragment.

    Uses the LAST graph in the window for the end-of-chunk relational
    state, the union of node labels for the visible-object inventory,
    and the union of ``edge_deltas`` for what changes during the chunk.

    ``all_sg_frames`` (the full rollout) seeds the id→label map so edge
    deltas that reference nodes absent from the window's graphs (e.g. a
    ``removed`` relation to an object that just left the frame) still
    resolve to labels instead of raw node ids.
    """
    if not sg_frames_in_window:
        return ""
    labels: Dict[str, str] = {}
    for fr in (all_sg_frames or []):
        labels.update(_node_labels(fr))
    objects: List[str] = []
    changes: List[str] = []
    for fr in sg_frames_in_window:
        labels.update(_node_labels(fr))
        for n in (fr.get("nodes") or []):
            lab = str(n.get("label", "")).strip() if isinstance(n, dict) \
                else ""
            if lab and lab not in objects:
                objects.append(lab)
        for d in (fr.get("edge_deltas") or []):
            if isinstance(d, dict):
                c = delta_clause(d, labels)
                if c and c not in changes:
                    changes.append(c)

    last = sg_frames_in_window[-1]
    relations: List[str] = []
    for e in (last.get("edges") or []):
        if isinstance(e, dict):
            c = edge_clause(e, labels)
            if c and c not in relations:
                relations.append(c)

    parts = []
    if objects:
        parts.append("In view: " + ", ".join(objects[:max_objects]) + ".")
    if changes:
        parts.append("; ".join(changes[:max_changes]).capitalize() + ".")
    if relations:
        parts.append(
            "By the end of this moment "
            + "; ".join(relations[:max_relations]) + "."
        )
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Chunk planning
# ---------------------------------------------------------------------------

def plan_fixed_chunks(num_gen_frames: int, gen_per_chunk: int) -> List[int]:
    """Equal-size chunk plan (last chunk takes the remainder)."""
    sizes = []
    remaining = int(num_gen_frames)
    while remaining > 0:
        take = min(int(gen_per_chunk), remaining)
        sizes.append(take)
        remaining -= take
    return sizes


def _phase_change_times(
    inter_frames: List[Dict[str, Any]],
) -> List[float]:
    """Post-PNR times where the primary interaction phase changes.

    A phase is the (verb, primary_object) pair of the PRIMARY interaction
    (the flat mirror fields / ``interactions[0]``).
    """
    times: List[float] = []
    prev_key = None
    for fr in inter_frames:
        inters = frame_interactions(fr)
        primary = inters[0] if inters else {}
        key = (
            str(primary.get("verb", "")).strip().lower(),
            str(primary.get("primary_object", "")).strip().lower(),
        )
        if prev_key is not None and key != prev_key and any(key):
            times.append(float(fr.get("timestamp_sec", 0.0)))
        if any(key):
            prev_key = key
    return times


def plan_interaction_chunks(
    pred: Dict[str, Any],
    num_gen_frames: int,
    fps: float,
    gen_per_chunk: int,
    min_chunk_frames: int = 16,
    frame_quantum: int = 8,
) -> List[int]:
    """Chunk plan whose boundaries align to interaction phase changes.

    Boundary times come from ``_phase_change_times``; each is converted
    to a generated-frame index and snapped to a multiple of
    ``frame_quantum``.  With a 41-frame context (≡ 1 mod 4) a gen count
    that is a multiple of 8 keeps the total at a valid 8k+1 frame count,
    so the VACE wrapper does no internal snapping and every chunk
    boundary stays on a latent-frame boundary.

    Chunks longer than ``gen_per_chunk`` are split; chunks shorter than
    ``min_chunk_frames`` are merged into the previous one.  Falls back to
    ``plan_fixed_chunks`` when no phase change lands inside the horizon.
    """
    num_gen_frames = int(num_gen_frames)
    if num_gen_frames <= gen_per_chunk:
        return [num_gen_frames]

    horizon_s = num_gen_frames / float(fps)
    cut_frames = []
    for t in _phase_change_times(interaction_frames(pred)):
        if not (0.0 < t < horizon_s):
            continue
        f = int(round(t * fps / frame_quantum)) * frame_quantum
        if min_chunk_frames <= f <= num_gen_frames - min_chunk_frames:
            cut_frames.append(f)
    cut_frames = sorted(set(cut_frames))

    if not cut_frames:
        return plan_fixed_chunks(num_gen_frames, gen_per_chunk)

    # Boundaries → raw sizes.
    edges = [0] + cut_frames + [num_gen_frames]
    sizes = [b - a for a, b in zip(edges[:-1], edges[1:]) if b > a]

    # Split oversize chunks into quantum-aligned pieces.
    split: List[int] = []
    for s in sizes:
        while s > gen_per_chunk:
            split.append(gen_per_chunk)
            s -= gen_per_chunk
        if s > 0:
            split.append(s)

    # Merge undersize chunks into their predecessor.
    merged: List[int] = []
    for s in split:
        if merged and s < min_chunk_frames:
            merged[-1] += s
        else:
            merged.append(s)
    # An undersized head chunk gets folded forward instead.
    if len(merged) > 1 and merged[0] < min_chunk_frames:
        merged[1] += merged[0]
        merged = merged[1:]
    # Merging may have re-created oversize chunks; re-split them.
    final: List[int] = []
    for s in merged:
        while s > gen_per_chunk:
            final.append(gen_per_chunk)
            s -= gen_per_chunk
        if s > 0:
            final.append(s)

    assert sum(final) == num_gen_frames, (final, num_gen_frames)
    return final


def chunk_bounds_seconds(
    chunk_sizes: Sequence[int],
    fps: float,
) -> List[Tuple[float, float]]:
    """Cumulative post-PNR ``(start_s, end_s)`` window per chunk."""
    bounds = []
    start = 0
    for s in chunk_sizes:
        bounds.append((start / float(fps), (start + s) / float(fps)))
        start += s
    return bounds


def _frames_in_window(
    frames: List[Dict[str, Any]],
    start_s: float,
    end_s: float,
) -> List[Dict[str, Any]]:
    hit = [
        f for f in frames
        if start_s <= float(f.get("timestamp_sec", 0.0)) < end_s
    ]
    if hit:
        return hit
    # Nothing inside the window (sparse rollout / beyond horizon):
    # carry the last frame at or before the window start.
    before = [
        f for f in frames
        if float(f.get("timestamp_sec", 0.0)) < start_s
    ]
    return before[-1:]


def _events_for_window(
    inter_frames_in_window: List[Dict[str, Any]],
    start_s: float,
    end_s: float,
) -> List[Dict[str, Any]]:
    """IntentAlign events for one chunk: chunk-local fraction windows.

    Each event phrase is the primary interaction clause — a verbatim
    substring of the chunk narration, which is what IntentAlign's token
    matching needs.
    """
    dur = max(end_s - start_s, 1e-6)
    events = []
    seen = set()
    for fr in inter_frames_in_window:
        inters = frame_interactions(fr)
        if not inters:
            continue
        phrase = interaction_clause(inters[0])
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        t = float(fr.get("timestamp_sec", start_s))
        center = min(max((t - start_s) / dur, 0.0), 1.0)
        events.append({
            "phrase": phrase,
            "start": round(max(0.0, center - 0.25), 3),
            "end": round(min(1.0, center + 0.25), 3),
        })
    return events


# ---------------------------------------------------------------------------
# Prompt builders (the three conditioning settings)
# ---------------------------------------------------------------------------

def _compose(*sentences: str) -> str:
    return " ".join(s.strip() for s in sentences if s and s.strip())


def build_event_prompt(
    pred: Dict[str, Any],
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    include_mishap: bool = True,
    negative_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Setting 1 — single prompt from the final event prediction text."""
    event = get_event_text(pred, include_mishap=include_mishap)
    positive = _compose(
        "The video continues past this moment.",
        event,
        style_suffix,
    )
    entry: Dict[str, Any] = {"positive_prompt": positive}
    if negative_prompt:
        entry["negative_prompt"] = negative_prompt
    return entry


def build_detection_prompt(
    pred: Dict[str, Any],
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    negative_prompt: Optional[str] = None,
    min_confidence: float = 0.0,
) -> Dict[str, Any]:
    """Detection setting — single prompt from the Early-Detection mishap.

    Deliberately uses ONLY the ``mishap`` sub-object (no L1 event
    sentence), so the arm isolates what detection-pipeline text alone
    buys the generator.  Point ``predictions_root`` at a detection tree
    (e.g. ``<root>/detection``) when the detection and anticipation runs
    live in separate trees.
    """
    positive = _compose(
        get_detection_text(pred, min_confidence=min_confidence),
        style_suffix,
    )
    entry: Dict[str, Any] = {"positive_prompt": positive}
    if negative_prompt:
        entry["negative_prompt"] = negative_prompt
    return entry


def get_anticipation_text(pred: Dict[str, Any]) -> str:
    """Level 1-3 predictions → one condensed whole-horizon narrative.

    Event sentence + mishap (when predicted) as separately terminated
    sentences, then the deduped interaction sequence over the FULL
    rollout, then the scene-graph summary.  Same composition as
    ``scripts/compile_closed_prompts.py`` (``build_anticipation_text``)
    so open- and closed-model anticipation runs stay comparable.
    """
    parts: List[str] = []
    event = get_event_text(pred, include_mishap=False)
    if event:
        parts.append(event if event[-1] in ".!?" else event + ".")
    mishap = pred.get("mishap") or {}
    desc = " ".join(str(mishap.get("mishap_description") or "").split())
    if desc and mishap.get("will_fail"):
        desc = desc[0].upper() + desc[1:]
        parts.append(desc if desc[-1] in ".!?" else desc + ".")
    inter = interaction_frames(pred)
    if inter:
        sent = interaction_sentence(inter)
        if sent:
            parts.append(sent)
    sg = scene_graph_frames(pred)
    if sg:
        sent = scene_graph_sentence(sg, all_sg_frames=sg)
        if sent:
            parts.append(sent)
    if not parts:
        parts.append("The action continues to its natural outcome.")
    return " ".join(parts)


def build_anticipation_text_prompt(
    pred: Dict[str, Any],
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    negative_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Anticipation setting — single condensed L1+L2+L3 narrative prompt.

    The whole-horizon counterpart of the chunked settings: one prompt
    carrying the event, mishap, interaction rollout and scene-graph
    summary, mirroring the closed-model "anticipation" compile setting.
    """
    positive = _compose(
        "The video continues past this moment.",
        get_anticipation_text(pred),
        style_suffix,
    )
    entry: Dict[str, Any] = {"positive_prompt": positive}
    if negative_prompt:
        entry["negative_prompt"] = negative_prompt
    return entry


def build_interaction_chunk_prompts(
    pred: Dict[str, Any],
    bounds_s: List[Tuple[float, float]],
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    include_mishap: bool = True,
    negative_prompt: Optional[str] = None,
    include_event_context: bool = True,
) -> List[Dict[str, Any]]:
    """Setting 2 — per-chunk prompts from interaction anticipations.

    Every chunk narrates the interactions whose ``timestamp_sec`` falls in
    its window (carrying the last known interaction into empty windows),
    prefixed with the overall event so each fresh text conditioning keeps
    global context.  ``events`` entries feed IntentAlign when enabled.
    """
    inter = interaction_frames(pred)
    event = get_event_text(pred, include_mishap=include_mishap)
    entries = []
    for start_s, end_s in bounds_s:
        window = _frames_in_window(inter, start_s, end_s)
        narration = interaction_sentence(window)
        if not narration:
            narration = "The action continues to its natural outcome."
        positive = _compose(
            "The video continues past this moment.",
            f"Overall: {event}" if (include_event_context and event) else "",
            narration,
            style_suffix,
        )
        entry: Dict[str, Any] = {"positive_prompt": positive}
        if negative_prompt:
            entry["negative_prompt"] = negative_prompt
        events = _events_for_window(window, start_s, end_s)
        if events:
            entry["events"] = events
        entries.append(entry)
    return entries


def build_scenegraph_chunk_prompts(
    pred: Dict[str, Any],
    bounds_s: List[Tuple[float, float]],
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    include_mishap: bool = True,
    negative_prompt: Optional[str] = None,
    include_event_context: bool = True,
) -> List[Dict[str, Any]]:
    """Setting 3 — chunk narration from interactions + scene graphs.

    Builds on the interaction chunk prompts and appends, per chunk, the
    scene-graph narration (visible objects, relation changes, end-of-chunk
    relational state) from the Level-3 rollout frames in the same window.
    """
    entries = build_interaction_chunk_prompts(
        pred, bounds_s,
        style_suffix="",  # style appended after the SG fragment instead
        include_mishap=include_mishap,
        negative_prompt=negative_prompt,
        include_event_context=include_event_context,
    )
    sg = scene_graph_frames(pred)
    for entry, (start_s, end_s) in zip(entries, bounds_s):
        fragment = scene_graph_sentence(
            _frames_in_window(sg, start_s, end_s), all_sg_frames=sg,
        )
        entry["positive_prompt"] = _compose(
            entry["positive_prompt"], fragment, style_suffix,
        )
    return entries
