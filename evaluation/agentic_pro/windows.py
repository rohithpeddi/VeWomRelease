"""
Layer 2 — interaction detection over 1 s sliding windows (§4).

Windows are laid over the **video's own clock** from the first annotatable frame to
``Timeline.n_frames``; the last window is clipped, never padded.  A generated video is windowed
on ITS clock: the mapping to the original's clock is Layer 5's business, not Layer 2's.  A slowed
generation has more windows, and that is a fact the comparison must handle rather than a problem
the windowing hides (§15 q3 records the alternative and why it was rejected — windowing on the
warped clock would make the windows depend on the tempo estimate, and therefore on CLIP).

A window needs ``min_sampled_frames`` frames with ``frame_status == processed`` for the extent
tools; otherwise it is ``unobservable`` and listed.  The distinction between that and a processed
window with no tuple (``known_empty``) is what §8.2 needs: the first carries unknown mass counted
from the timeline, the second carries none.

Code lists what the caches say started, ended or changed inside each window and turns it into a
**skeleton tuple** the model completes or rejects.  A window with no tool proposals still goes to
the model — cache blind spots are exactly where the tools are silent — but a tuple the model
produces with no supporting eid is ``ungrounded`` and is dropped from scoring, kept in the record.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic_pro.anomaly_rules import (
    _contact_onsets, _relations_at, _speeds, _tracks, RuleContext,
)
from evaluation.agentic_pro.mllm import CallSpec, ProModel
from evaluation.agentic_pro.participants import non_participant
from evaluation.agentic_pro.records import (
    ABSENT, IDENTITY_CLASS, KIND_TRACK, OBSERVED, PRESENT, UNOBSERVABLE, UNRESOLVED, EntityRef,
    InteractionSpan, InteractionTuple, Span, WindowRecord, families_of, merge_lineage,
    worst_status,
)
from evaluation.agentic_pro.taxonomy import TrackInventory, canonical_verb, load_vocabulary
from evaluation.agentic_pro.video import VideoView

logger = logging.getLogger(__name__)

WINDOWS_VERSION = "agentic_pro_windows_v1"

EXTENT_TOOLS = ("object_tracker", "contact_detector", "spatial_relation")


# ------------------------------------------------------------------------------------------
# §4.1 Windowing
# ------------------------------------------------------------------------------------------


@dataclass
class WindowSpec:
    """One window's identity and extent on the video's own clock."""

    window_id: str
    index: int
    lo: int
    hi: int
    frames: List[int] = field(default_factory=list)
    processed: bool = True
    reason: str = ""

    @property
    def span(self) -> Tuple[int, int]:
        return (self.lo, self.hi)


def lay_windows(view: VideoView, *, window_s: float = 1.0, stride_s: float = 0.5,
                min_sampled_frames: int = 3,
                extent_tools: Sequence[str] = EXTENT_TOOLS) -> List[WindowSpec]:
    """Windows over ``Timeline.n_frames`` — never over ``metadata.total_frames`` (§0.2 rule 5).

    The last window is CLIPPED rather than padded: a padded window would claim frames the video
    does not have, and the exposure would then count cells that cannot exist.
    """
    lo0, hi0 = view.annotatable
    if hi0 < lo0:
        return []
    w = max(1, view.f(window_s))
    s = max(1, view.f(stride_s))
    out: List[WindowSpec] = []
    k = 0
    start = lo0
    while start <= hi0:
        end = min(hi0, start + w - 1)
        frames = list(range(start, end + 1))
        spec = WindowSpec(f"W-{view.video_id}-{k:02d}", k, start, end, frames)
        n_ok = min((sum(1 for f in frames if view.processed(tool, f)) for tool in extent_tools),
                   default=0)
        if n_ok < int(min_sampled_frames):
            spec.processed = False
            spec.reason = f"only {n_ok} processed frames for the extent tools (need {min_sampled_frames})"
        out.append(spec)
        if end >= hi0:
            break
        start += s
        k += 1
    return out


# ------------------------------------------------------------------------------------------
# §4.3 Tool proposals
# ------------------------------------------------------------------------------------------


@dataclass
class ToolProposal:
    """What a cache says changed inside a window, and the skeleton tuple it becomes."""

    kind: str                      # contact_onset | contact_offset | relation_gained | ...
    objects: List[str] = field(default_factory=list)
    frame: int = 0
    detail: Dict[str, Any] = field(default_factory=dict)
    lineage: List[str] = field(default_factory=list)

    def skeleton(self, inventory: TrackInventory) -> Dict[str, Any]:
        """A fixed rule: ``contact onset hand->X`` ⇒ ``verb: ?, primary_object: X, tool_object: hand``.

        The skeleton carries no verb.  Inventing one here would put a code guess in front of the
        model and make its answer a correction rather than an observation.
        """
        labels = [inventory.labels.get(o, o) for o in self.objects]
        primary = self.objects[0] if self.objects else ""
        tool = self.objects[1] if len(self.objects) > 1 else ""
        if len(self.objects) > 1 and "hand" in labels[1].lower():
            primary, tool = self.objects[0], self.objects[1]
        elif len(self.objects) > 1 and "hand" in labels[0].lower():
            primary, tool = self.objects[1], self.objects[0]
        return {"kind": self.kind, "verb": "?", "primary_object": primary, "tool_object": tool,
                "frame": self.frame, "detail": dict(self.detail)}

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "objects": list(self.objects), "frame": self.frame,
                "detail": dict(self.detail), "lineage": list(self.lineage)}


def tool_proposals(view: VideoView, ctx: RuleContext, lo: int, hi: int) -> List[ToolProposal]:
    """The §4.3 table: contact onsets/offsets, relation transitions, motion onsets/stops,
    hand-object proximity and material label changes."""
    out: List[ToolProposal] = []

    for (a, b), s, e in _contact_onsets(view, lo, hi):
        if lo <= s <= hi:
            out.append(ToolProposal("contact_onset", [a, b], s, {"end_frame": e},
                                    families_of(["contact_detector"])))
        if lo <= e <= hi and e != s:
            out.append(ToolProposal("contact_offset", [a, b], e, {"start_frame": s},
                                    families_of(["contact_detector"])))

    prev: Set[Tuple[str, str, str]] = set()
    for f in range(lo, hi + 1):
        if not view.processed("spatial_relation", f):
            continue
        cur = _relations_at(view, f)
        if f > lo:
            for edge in cur - prev:
                out.append(ToolProposal("relation_gained", [edge[0], edge[2]], f, {"relation": edge[1]},
                                        families_of(["spatial_relation"])))
            for edge in prev - cur:
                out.append(ToolProposal("relation_lost", [edge[0], edge[2]], f, {"relation": edge[1]},
                                        families_of(["spatial_relation"])))
        prev = cur

    w, _h = view.geometry()
    moving = float(ctx.p("moving_speed", 0.01))
    persist = int(ctx.p("persist_frames", 3))
    for t in _tracks(view, lo, hi):
        sp = _speeds(t, w, view.fps)
        state = None
        run = 0
        for f, v in sp:
            now = v >= moving
            if now == state:
                run += 1
                continue
            if state is not None and run >= persist:
                out.append(ToolProposal("motion_onset" if now else "motion_stop", [t.tid], f,
                                        {"speed": round(v, 5)}, families_of(["object_tracker"])))
            state, run = now, 1

    return [p for p in out if lo <= p.frame <= hi]


_KIND_RANK = {"contact_onset": 0, "contact_offset": 0, "motion_onset": 1, "motion_stop": 1,
              "relation_gained": 2, "relation_lost": 2}


def condense_proposals(proposals: Sequence[ToolProposal], participants: Set[str],
                       limit: int) -> Tuple[List[ToolProposal], int, int]:
    """``(shown, n_distinct, n_omitted)`` — the skeletons one window prompt actually carries.

    ``tool_proposals`` reports every frame-to-frame change, and `spatial_relation` flickers: on a
    busy clip (Oops 8714, 57 tracked objects) ONE 1-second window produced 729-2 354 proposals,
    80-280 k characters, 20-70 k tokens of prompt.  That overflowed a 32 k context on vLLM and is
    what the transformers backend was being asked to prefill when it ran out of memory.  Nothing
    in that list is new information after the first occurrence, so:

    1. the SAME change (kind, objects, relation) is ONE entry at its first frame, with the number
       of times it recurred in ``detail['n']`` — flicker is reported, not repeated;
    2. entries touching a frozen PARTICIPANT rank first, then contacts before motion before
       relations, then time;
    3. at most ``limit`` are shown.  The rest are ``omitted`` and the caller books them on the cap
       ledger (``l2.max_skeletons``), so the report says the window was read with less than every
       tool proposal — the same bookkeeping as every other cap (§9.3).
    """
    distinct: Dict[Tuple[str, Tuple[str, ...], str], ToolProposal] = {}
    for p in sorted(proposals, key=lambda p: p.frame):
        key = (p.kind, tuple(p.objects), str(p.detail.get("relation", "")))
        if key in distinct:
            distinct[key].detail["n"] = int(distinct[key].detail.get("n", 1)) + 1
            continue
        distinct[key] = ToolProposal(p.kind, list(p.objects), p.frame, {**p.detail, "n": 1},
                                     list(p.lineage))
    ranked = sorted(distinct.values(),
                    key=lambda p: (0 if any(o in participants for o in p.objects) else 1,
                                   _KIND_RANK.get(p.kind, 3), p.frame))
    if limit is None or limit < 0 or len(ranked) <= limit:
        return ranked, len(ranked), 0
    return ranked[:limit], len(ranked), len(ranked) - limit


def render_proposals(proposals: Sequence[ToolProposal], inventory: TrackInventory,
                     view: VideoView) -> str:
    if not proposals:
        return "(the tools report no change inside this window)"
    rows = []
    for p in proposals:
        sk = p.skeleton(inventory)
        names = " + ".join(f"{o} ({inventory.labels.get(o, o)})" for o in p.objects)
        rel = f" [{p.detail['relation']}]" if p.detail.get("relation") else ""
        rep = f" (x{int(p.detail['n'])})" if int(p.detail.get("n", 1) or 1) > 1 else ""
        rows.append(f"- {p.kind}{rel} at {view.t(p.frame):.2f}s{rep}: {names}"
                    f"  => skeleton: verb=?, primary={sk['primary_object']}, tool={sk['tool_object']}")
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------
# §4.2 Parsing a window's tuples
# ------------------------------------------------------------------------------------------


def _entity(raw: Any, inventory: TrackInventory, role: str, *, allow_visual: bool) -> Optional[EntityRef]:
    """Ground one slot.  A PRIMARY object may never be a provisional visual entity (§3.4): an
    object-sensitive comparison on an entity the detector never tracked is not a comparison."""
    from evaluation.agentic_pro.taxonomy import ground_entity
    if not isinstance(raw, dict):
        return None
    ref = ground_entity(raw, inventory, role=role)
    if ref is None:
        return None
    if ref.kind != KIND_TRACK and not allow_visual:
        return None
    if ref.kind == KIND_TRACK and not ref.participant:
        ref = non_participant(ref)                 # named but outside the frozen set (§4.2)
    return ref


def parse_window(payload: Dict[str, Any], inventory: TrackInventory, shown: Set[str],
                 *, vocab: Optional[Dict[str, Any]] = None,
                 model: Optional[ProModel] = None,
                 proposals_sink: Optional[List[Dict[str, Any]]] = None) -> Tuple[List[InteractionTuple], bool]:
    """``(tuples, no_interaction)``.

    An out-of-vocabulary verb is kept verbatim under ``verb_raw`` and mapped to its family by a
    one-token follow-up, then recorded as a vocabulary proposal (§12) — never silently adopted,
    because adopting a verb changes what the comparison can match and that is an evaluator change.
    """
    v = vocab if vocab is not None else load_vocabulary()
    out: List[InteractionTuple] = []
    for raw in payload.get("interactions") or []:
        if not isinstance(raw, dict):
            continue
        verb_raw = str(raw.get("verb") or "").strip()
        verb, sct = canonical_verb(verb_raw, v)
        if not verb:
            family = _ask_family(model, verb_raw, v)
            sct = f"{family}/{verb_raw.lower().replace(' ', '_')}" if family else ""
            if proposals_sink is not None and verb_raw:
                proposals_sink.append({"kind": "verb", "verb": verb_raw, "family": family})
        primary = _entity(raw.get("primary_object"), inventory, "patient", allow_visual=False)
        tup = InteractionTuple(
            verb=verb, verb_raw="" if verb else verb_raw, primary_object=primary,
            tool_object=_entity(raw.get("tool_object"), inventory, "tool", allow_visual=True),
            destination=_entity(raw.get("destination"), inventory, "destination", allow_visual=True),
            actor=_entity(raw.get("actor"), inventory, "subject", allow_visual=False),
            state_change_type=sct, final_state=str(raw.get("final_state") or ""),
            evidence=[str(c) for c in raw.get("cites") or [] if str(c) in shown],
            lineage=merge_lineage(["mllm"]), proposed_by=["mllm"],
            confidence=_num(raw.get("confidence")))
        tup.grounded = bool(tup.evidence) and tup.primary_object is not None
        if not tup.grounded:
            tup.evidence_status = UNOBSERVABLE     # kept in the record, dropped from scoring
        out.append(tup)
    return out, bool(payload.get("no_interaction")) and not out


def _ask_family(model: Optional[ProModel], verb: str, vocab: Dict[str, Any]) -> str:
    families = [str(f) for f in vocab.get("state_change_families") or []]
    if model is None or not verb or not families:
        return ""
    raw = model.call("l1_scan", "verb_family", verb=verb, families=", ".join(families))
    guess = str(raw.get("family") or raw.get("answer") or "").strip().lower()
    return guess if guess in families else ""


def _num(x: Any) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


def detect_interactions(model: Optional[ProModel], view: VideoView, ctx: RuleContext,
                        specs: Sequence[WindowSpec], inventory: TrackInventory,
                        grids: Optional[Dict[str, Path]] = None,
                        facts: Optional[Dict[str, str]] = None,
                        shown: Optional[Dict[str, Set[str]]] = None,
                        proposals_sink: Optional[List[Dict[str, Any]]] = None, *,
                        max_skeletons: Optional[int] = None,
                        ledger: Optional[Any] = None) -> List[WindowRecord]:
    """One :class:`WindowRecord` per window, processed or not.

    ``max_skeletons`` (profile ``caps.l2.max_skeletons``) bounds the tool proposals ONE prompt
    carries, after repeats are collapsed (:func:`condense_proposals`); ``None`` shows them all,
    which is the pre-r0.8 behaviour."""
    vocab = load_vocabulary()
    out: List[WindowRecord] = []
    # PASS 1 — every record is built and every tool proposal collected before a single window is
    # sent to the model, so the windows that DO need a call can go in one batch.  `out` is still
    # appended in `specs` order, and a window that needs no call is finished here.
    pending: List[Tuple[WindowRecord, WindowSpec, List[Any]]] = []
    for spec in specs:
        rec = WindowRecord(spec.window_id, Span(spec.lo, spec.hi, view.t(spec.lo), view.t(spec.hi)),
                           list(spec.frames))
        out.append(rec)
        if not spec.processed:
            rec.evidence_status, rec.outcome = UNOBSERVABLE, PRESENT
            rec.unobservable_reason = spec.reason
            continue
        props = tool_proposals(view, ctx, spec.lo, spec.hi)
        if max_skeletons is not None:
            props, n_distinct, n_omitted = condense_proposals(
                props, set((ctx.participants or {}).keys()), int(max_skeletons))
            if ledger is not None:
                ledger.note("l2.max_skeletons", n_omitted, n_considered=n_distinct)
        rec.tool_proposals = [p.to_dict() for p in props]

        if model is None:
            # the judge was never asked. That is not an empty window: it is an UNREAD one, and
            # `known_empty` would turn "we did not look" into "nothing happened" — the exact
            # confusion §8.2 exists to prevent.
            rec.evidence_status = UNRESOLVED
            rec.unobservable_reason = "no model: the window was not read"
            continue
        pending.append((rec, spec, props))

    payloads = model.call_many([
        CallSpec("l2_window", "window", image=(grids or {}).get(spec.window_id),
                 kw={"window_id": spec.window_id, "start_s": f"{view.t(spec.lo):.2f}",
                     "end_s": f"{view.t(spec.hi):.2f}", "n": len(spec.frames),
                     "facts": (facts or {}).get(spec.window_id, ""),
                     "inventory": inventory.render(),
                     "proposals": render_proposals(props, inventory, view)})
        for _rec, spec, props in pending]) if pending else []

    # PASS 2 — parse.  `parse_window` may itself ask the model (`verb_family` on an unknown verb);
    # that stays sequential because it is conditioned on what came back.
    for (rec, spec, props), payload in zip(pending, payloads):
        answered, n_declared, why = _answered(payload)
        if not answered:
            # an unparseable, empty or out-of-schema response is a judge that did not answer
            rec.evidence_status = UNRESOLVED
            rec.unobservable_reason = f"the model did not answer for this window: {why}"
            continue

        tuples, none = parse_window(payload, inventory, (shown or {}).get(spec.window_id, set()),
                                    vocab=vocab, model=model, proposals_sink=proposals_sink)
        rec.interactions = tuples
        rec.no_interaction = none
        if n_declared and not tuples:
            # the model DECLARED interactions and the parser could use none of them. That is a
            # rejected answer, not an empty second; recording it as `known_empty` would credit the
            # window with an observation nobody made.
            rec.evidence_status = UNRESOLVED
            rec.unobservable_reason = (
                f"{n_declared} interactions were declared and none could be parsed")
            continue
        for tup in rec.interactions:
            tup.lineage = merge_lineage(tup.lineage, *[p.lineage for p in props])
            if props:
                tup.proposed_by = sorted(set(tup.proposed_by) | {"tool"})
        # a processed window the judge ANSWERED with no tuple is `known_empty`: it carries no
        # unknown mass (§8.2). That is a successful empty observation, not a failed one.
        rec.evidence_status = OBSERVED
        rec.outcome = PRESENT if rec.interactions else ABSENT
    return out


def _answered(payload: Dict[str, Any]) -> Tuple[bool, int, str]:
    """``(answered, n_declared, why)`` — did the model answer the window question IN SCHEMA?

    Checking only that a key exists is not enough.  ``{"no_interaction": false}`` asserts nothing
    at all, and ``{"interactions": [42]}`` is a list of things that are not interactions; both
    passed the key test, parsed into zero tuples and were recorded as ``observed / absent`` —
    "the model looked and there was nothing", which is the one reading the evidence does not
    support.

    An explicit empty observation is ``no_interaction: true`` or ``interactions: []``.
    """
    if not isinstance(payload, dict) or not payload:
        return False, 0, "no response"

    raw = payload.get("interactions", None)
    none_flag = payload.get("no_interaction", None)

    if raw is not None and not isinstance(raw, list):
        return False, 0, "`interactions` is not a list"
    declared = [r for r in (raw or []) if isinstance(r, dict)]
    malformed = len(raw or []) - len(declared)
    if malformed:
        return False, len(declared), f"{malformed} entries of `interactions` are not objects"

    if raw is not None and declared:
        return True, len(declared), ""
    if raw == []:
        return True, 0, ""                        # an explicit empty list IS an observation
    if none_flag is True:
        return True, 0, ""
    if none_flag is False:
        # "there were interactions" with no list is an assertion the model did not support
        return False, 0, "`no_interaction: false` with no interactions listed"
    return False, 0, "the response names neither `interactions` nor `no_interaction`"


# ------------------------------------------------------------------------------------------
# §4.4 Merging windows into spans
# ------------------------------------------------------------------------------------------


def merge_spans(view: VideoView, records: Sequence[WindowRecord]) -> List[InteractionSpan]:
    """Adjacent windows carrying the same canonical tuple become one span.

    Overlapping windows are what make the boundaries half-window accurate.  A tuple seen in
    exactly ONE window keeps ``single_window: true`` and half weight in Layer 5 — it is half the
    evidence of one seen in three, and pretending otherwise would let a single flickering
    detection outweigh a sustained interaction.  A tuple that recurs after a gap (pour, pause,
    pour) is two spans with an ``occurrence`` index, which §7.1 ties in order.
    """
    by_key: Dict[Tuple[str, str, str], List[Tuple[int, WindowRecord, InteractionTuple]]] = defaultdict(list)
    index = {r.window_id: i for i, r in enumerate(records)}
    for rec in records:
        for tup in rec.interactions:
            by_key[tup.canonical_key()].append((index[rec.window_id], rec, tup))

    out: List[InteractionSpan] = []
    n = 0
    for key, rows in sorted(by_key.items()):
        rows.sort(key=lambda r: r[0])
        groups: List[List[Tuple[int, WindowRecord, InteractionTuple]]] = [[rows[0]]]
        for row in rows[1:]:
            if row[0] - groups[-1][-1][0] <= 1:          # adjacent or overlapping windows
                groups[-1].append(row)
            else:
                groups.append([row])                     # a gap: a new occurrence
        for occ, group in enumerate(groups):
            n += 1
            first, last = group[0][1], group[-1][1]
            tup = group[0][2]
            merged = InteractionTuple(
                verb=tup.verb, verb_raw=tup.verb_raw, primary_object=tup.primary_object,
                tool_object=tup.tool_object, destination=tup.destination, actor=tup.actor,
                state_change_type=tup.state_change_type, final_state=tup.final_state,
                evidence=sorted({e for _i, _r, t in group for e in t.evidence}),
                lineage=merge_lineage(*[t.lineage for _i, _r, t in group]),
                proposed_by=sorted({p for _i, _r, t in group for p in t.proposed_by}),
                evidence_status=worst_status(t.evidence_status for _i, _r, t in group),
                confidence=min(t.confidence for _i, _r, t in group))
            span = InteractionSpan(
                span_id=f"I-{view.video_id}-{n:02d}", tuple=merged,
                span=Span(first.span.start_frame, last.span.end_frame,
                          first.span.start_s, last.span.end_s),
                windows=[r.window_id for _i, r, _t in group], occurrence=occ,
                single_window=len(group) == 1, confidence=merged.confidence,
                evidence=list(merged.evidence), lineage=list(merged.lineage),
                evidence_status=merged.evidence_status)
            out.append(span)
    out.sort(key=lambda s: (s.span.start_frame, s.span_id))
    return out


def density(records: Sequence[WindowRecord], items: Sequence[Any], rho_min: float = 0.25) -> float:
    """``ρ`` — items per OBSERVED window, floored (§8.2).

    Used for interactions, events and causal links alike: each component's unknown-window mass is
    that component's own density times the number of windows nobody read.

    The floor exists because a quiet original still carries mass: a generated window that was
    never observed could have held an interaction whether or not the original's own windows were
    busy, and a zero density would let an unread generation escape its unknown mass entirely.
    """
    observed = sum(1 for r in records if r.processed)
    if observed <= 0:
        return float(rho_min)
    return max(float(rho_min), len(items) / observed)


def interaction_density(records: Sequence[WindowRecord], spans: Sequence[InteractionSpan],
                        rho_min: float = 0.25) -> float:
    """``ρ_o`` for the interaction component (§8.2)."""
    return density(records, spans, rho_min)


def coverage(records: Sequence[WindowRecord]) -> float:
    return (sum(1 for r in records if r.processed) / len(records)) if records else 0.0


def unobserved_windows(records: Sequence[WindowRecord]) -> int:
    """Windows that produced no reading — whether the TOOLS never looked (``unobservable``) or the
    JUDGE never answered (``unresolved``).  Both are unknown mass; neither is an empty window."""
    return sum(1 for r in records if not r.processed)


#: the pre-r0.4 name; it now counts every UNOBSERVED window, not only unprocessed ones
unprocessed_windows = unobserved_windows
