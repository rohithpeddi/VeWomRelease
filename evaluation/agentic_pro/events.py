"""
Layer 3 — event detection and causal links (§5).

An event is a maximal span over which the interaction structure is stable.  Boundaries are placed
by CODE at change points — a change in the set of active interaction spans, a relation transition
involving a participant, a contact onset between two participants — thinned to ``min_event_s``;
the whole future is the fallback for a clip with no change point.  The model confirms or moves
each boundary by at most one window and may merge two adjacent events with a stated reason.

**Causal links are mechanism hypotheses, and that is the fix r0.2 made.**  r0.1 discarded links
whose effect preceded their cause, and §6.2 then had nothing to detect ``effect_before_cause``
with — the evaluator threw away exactly the evidence it needed.  Links are now kept whenever both
endpoints are grounded, and the evidence for the hypothesis is carried separately from its
temporal validity:

* ``latency_s`` is SIGNED and computed by code from the two onsets (effect − cause).  The model
  never supplies it; a model that could state the latency could state the verdict.
* ``temporal_order`` is ``inverted`` when the effect precedes the cause by more than the
  stride-aware tolerance, ``simultaneous`` inside it, ``unresolved`` when either onset is
  ``unobservable``.
* ``mechanism_support`` is ``observed`` when the mechanism's own SIGNATURE is in the evidence,
  ``assumed`` when only the order and the mechanism's plausibility support it — in which case
  ``assumptions[]`` names what was taken for granted — and ``unknown`` when the signature's
  channel could not be read.

Predicates reuse the r4.0 outcome vocabulary and derivation (``evaluation.agentic.outcome``), so
an event's preconditions and outcome are derived from caches FIRST and the model may only add
predicates the vocabulary already contains.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic import outcome as rf_outcome
from evaluation.agentic.identity import ActorSpec
from evaluation.agentic_pro.mllm import CallSpec, ProModel
from evaluation.agentic_pro.participants import ParticipantSet
from evaluation.agentic_pro.records import (
    OBSERVED, ORDER_INVERTED, ORDER_SIMULTANEOUS, ORDER_UNRESOLVED, ORDER_VALID, PRESENT,
    SUPPORT_ASSUMED, SUPPORT_OBSERVED, SUPPORT_UNKNOWN, UNOBSERVABLE, AnomalyAnnotation,
    CausalLink, EventRecord, InteractionSpan, Span, WindowRecord, merge_lineage, worst_status,
)
from evaluation.agentic_pro.taxonomy import load_mechanisms
from evaluation.agentic_pro.video import VideoView

logger = logging.getLogger(__name__)

EVENTS_VERSION = "agentic_pro_events_v1"


# ------------------------------------------------------------------------------------------
# §5.1 Boundaries
# ------------------------------------------------------------------------------------------


def change_points(view: VideoView, spans: Sequence[InteractionSpan],
                  records: Sequence[WindowRecord]) -> List[int]:
    """Frames at which the interaction structure changes.

    Every span's start and end is a change point; so is any window whose ACTIVE SET differs from
    its predecessor's.  Both are computed from records, not from the model, so two runs on the
    same records place the same boundaries.
    """
    points: Set[int] = set()
    for s in spans:
        points.add(int(s.span.start_frame))
        points.add(int(s.span.end_frame))
    active_prev: Optional[Set[str]] = None
    for rec in records:
        active = {s.span_id for s in spans if s.span.overlaps(rec.span)}
        if active_prev is not None and active != active_prev:
            points.add(int(rec.span.start_frame))
        active_prev = active
    lo, hi = view.annotatable
    return sorted(p for p in points if lo <= p <= hi)


def thin_boundaries(view: VideoView, points: Sequence[int], min_event_s: float = 1.0) -> List[int]:
    """Drop boundaries closer than ``min_event_s``, keeping the first of each cluster.

    Without the thinning a busy second produces five one-frame "events", and an event structure
    whose granularity depends on the detector's noise is not an event structure.
    """
    min_frames = max(1, view.f(min_event_s))
    out: List[int] = []
    for p in sorted(points):
        if not out or p - out[-1] >= min_frames:
            out.append(int(p))
    return out


def segment_events(view: VideoView, spans: Sequence[InteractionSpan],
                   records: Sequence[WindowRecord], *, min_event_s: float = 1.0) -> List[Span]:
    """The event spans, before the model confirms their boundaries.

    A clip with no change point gets ONE event covering the whole future — the fallback matters
    because a static generation has no change points at all, and an evaluator that produced zero
    events for it would report no event structure rather than a frozen one.
    """
    lo, hi = view.annotatable
    if hi < lo:
        return []
    cuts = thin_boundaries(view, change_points(view, spans, records), min_event_s)
    edges = sorted({lo, *cuts, hi})
    if len(edges) < 2:
        return [Span(lo, hi, view.t(lo), view.t(hi))]
    out: List[Span] = []
    for a, b in zip(edges, edges[1:]):
        if b - a + 1 < max(1, view.f(min_event_s)) and out:
            out[-1] = Span(out[-1].start_frame, b, out[-1].start_s, view.t(b))
            continue
        out.append(Span(a, b, view.t(a), view.t(b)))
    return out or [Span(lo, hi, view.t(lo), view.t(hi))]


# ------------------------------------------------------------------------------------------
# §5.2 The event record
# ------------------------------------------------------------------------------------------


def _predicates_for(view: VideoView, span: Span, actor: ActorSpec,
                    segment: str = "") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """``(preconditions, outcome, status)`` from the r4.0 outcome deriver over the event's span.

    The predicates are derived from CACHES.  ``side_evidence`` reports which channels were
    available; a predicate whose channel was not is ``unobservable`` in the record rather than
    absent from it, so the event's outcome carries its own unknown mass.
    """
    graphs = view.cache("scene_graph_builder")
    contacts = view.cache("contact_detector")
    try:
        evidence = rf_outcome.side_evidence(
            graphs, contacts, (int(span.start_frame), int(span.end_frame) + 1),
            actor.cues.cls, actor_matched=actor.resolved, posture=actor.end_posture)
    except Exception:                             # noqa: BLE001 — a channel that cannot be read is unknown
        logger.exception("outcome.side_evidence failed on %s %s", view.video_id, span.to_dict())
        return [], [], UNOBSERVABLE
    try:
        spec = rf_outcome.derive_spec(evidence, actor, segment=segment)
    except Exception:                             # noqa: BLE001
        logger.exception("outcome.derive_spec failed on %s %s", view.video_id, span.to_dict())
        return [], [], UNOBSERVABLE
    pre = [{**p.to_dict(), "evidence_status": OBSERVED}
           for p in spec.of_stage(rf_outcome.STAGE_INITIAL)]
    post = [{**p.to_dict(), "evidence_status": OBSERVED}
            for p in spec.of_stage(rf_outcome.STAGE_RESULTING)]
    for kind in rf_outcome.KINDS:
        if not evidence.channel_available(kind):
            for row in pre + post:
                if row.get("kind") == kind:
                    row["evidence_status"] = UNOBSERVABLE
    return pre, post, OBSERVED


def build_events(view: VideoView, event_spans: Sequence[Span], spans: Sequence[InteractionSpan],
                 annotations: Sequence[AnomalyAnnotation], pset: ParticipantSet,
                 actor: ActorSpec, *, segment: str = "") -> List[EventRecord]:
    out: List[EventRecord] = []
    for i, es in enumerate(event_spans, start=1):
        members = [s for s in spans if s.span.overlaps(es)]
        pre, post, status = _predicates_for(view, es, actor, segment)
        roles: List[Dict[str, str]] = []
        seen: Set[str] = set()
        for s in members:
            for slot, role in (("actor", "actor"), ("primary_object", "patient"),
                               ("tool_object", "tool"), ("destination", "destination")):
                e = getattr(s.tuple, slot)
                if e is not None and e.participant and e.participant not in seen:
                    roles.append({"participant": e.participant, "role": role})
                    seen.add(e.participant)
        rec = EventRecord(
            event_id=f"E-{view.video_id}-{i:02d}", span=es,
            participants=roles, interactions=[s.span_id for s in members],
            preconditions=pre, outcome_predicates=post,
            anomalies_in_span=[a.anomaly_id for a in annotations if a.span.overlaps(es)],
            lineage=merge_lineage(*[s.lineage for s in members], ["relation", "contact"]),
            evidence_status=worst_status([status] + [s.evidence_status for s in members]),
            outcome=PRESENT if members else "absent")
        out.append(rec)
    return out


def describe_events(model: Optional[ProModel], view: VideoView, events: Sequence[EventRecord],
                    spans: Sequence[InteractionSpan], grids: Optional[Dict[str, Path]] = None,
                    facts: Optional[Dict[str, str]] = None,
                    shown: Optional[Dict[str, Set[str]]] = None,
                    mechanisms_cfg: Optional[Dict[str, Any]] = None,
                    boundary_move_windows: int = 1, window_s: float = 1.0,
                    proposals_sink: Optional[List[Dict[str, Any]]] = None
                    ) -> Tuple[List[EventRecord], List[CausalLink]]:
    """One call per event: description, boundary confirmation, and the link hypotheses.

    A boundary the model moves by more than ``boundary_move_windows`` is REFUSED and the code
    boundary stands — the model confirms or nudges, it does not re-segment.
    """
    mech = mechanisms_cfg if mechanisms_cfg is not None else load_mechanisms()
    by_id = {s.span_id: s for s in spans}
    links: List[CausalLink] = []
    n_link = 0
    # One batch for the events that need the model.  Each event's question depends only on its
    # own spans and boundaries, never on another event's answer, so nothing here is sequential.
    pending: List[Tuple[EventRecord, List[InteractionSpan]]] = []
    for ev in events:
        members = [by_id[i] for i in ev.interactions if i in by_id]
        if model is None:
            ev.description = ev.description or "(no model: description not produced)"
            continue
        pending.append((ev, members))
    payloads = model.call_many([
        CallSpec("l3_event", "event", image=(grids or {}).get(ev.event_id),
                 kw={"spans": "\n".join(_render_span(s) for s in members) or "(none)",
                     "event_span_s": f"{ev.span.duration_s:.2f}",
                     "boundary_frames": ", ".join(str(f) for f in
                                                  (ev.span.start_frame, ev.span.end_frame)),
                     "facts": (facts or {}).get(ev.event_id, ""),
                     "mechanisms": ", ".join(sorted((mech.get("mechanisms") or {}).keys()))})
        for ev, members in pending]) if pending else []
    for (ev, _members), payload in zip(pending, payloads):
        ev.description = str(payload.get("description") or "").strip()
        _apply_boundaries(view, ev, payload.get("boundaries") or [], boundary_move_windows, window_s)
        for raw in payload.get("links") or []:
            n_link += 1
            link = _parse_link(view, raw, by_id, mech, (shown or {}).get(ev.event_id, set()),
                               link_id=f"L-{view.video_id}-{n_link:02d}",
                               proposals_sink=proposals_sink)
            if link is not None:
                links.append(link)
                ev.causal_links.append(link.link_id)
        ev.lineage = merge_lineage(ev.lineage, ["mllm"])
    return list(events), links


def _render_span(s: InteractionSpan) -> str:
    t = s.tuple
    parts = [f"{s.span_id} [{s.span.start_s:.2f}-{s.span.end_s:.2f}s]", t.verb or t.verb_raw or "?"]
    for name, e in (("on", t.primary_object), ("with", t.tool_object), ("into", t.destination)):
        if e is not None:
            parts.append(f"{name} {e.label} ({e.id})")
    if s.occurrence:
        parts.append(f"(occurrence {s.occurrence + 1})")
    return "  ".join(parts)


def _apply_boundaries(view: VideoView, ev: EventRecord, boundaries: Sequence[Any],
                      max_windows: int, window_s: float) -> None:
    limit = max(1, view.f(window_s)) * max(0, int(max_windows))
    for b in boundaries:
        if not isinstance(b, dict) or str(b.get("action")) != "move":
            continue
        try:
            frm, to = int(b.get("frame")), int(b.get("to_frame"))
        except (TypeError, ValueError):
            continue
        if abs(to - frm) > limit:
            logger.info("event %s: boundary move of %d frames refused (limit %d)",
                        ev.event_id, abs(to - frm), limit)
            continue
        if frm == ev.span.start_frame:
            ev.span = Span(to, ev.span.end_frame, view.t(to), ev.span.end_s)
        elif frm == ev.span.end_frame:
            ev.span = Span(ev.span.start_frame, to, ev.span.start_s, view.t(to))


# ------------------------------------------------------------------------------------------
# §5.3 Causal links
# ------------------------------------------------------------------------------------------


def _parse_link(view: VideoView, raw: Any, by_id: Dict[str, InteractionSpan],
                mech_cfg: Dict[str, Any], shown: Set[str], *, link_id: str,
                proposals_sink: Optional[List[Dict[str, Any]]] = None) -> Optional[CausalLink]:
    """A model link proposal -> a :class:`CausalLink` whose validity fields are CODE's."""
    if not isinstance(raw, dict):
        return None
    cause = by_id.get(str(raw.get("cause") or ""))
    effect = by_id.get(str(raw.get("effect") or ""))
    if cause is None or effect is None:
        return None                                # an ungrounded endpoint is not a hypothesis
    mech_name = str(raw.get("mechanism") or "").strip()
    key = mech_name.lower().replace(" ", "_")
    spec = (mech_cfg.get("mechanisms") or {}).get(key)
    if spec is None and proposals_sink is not None and mech_name:
        proposals_sink.append({"kind": "mechanism", "mechanism": mech_name,
                               "video": view.video_id})
    family = str((spec or {}).get("family") or "unknown")

    link = CausalLink(
        link_id=link_id, cause_kind="interaction", cause_id=cause.span_id,
        effect_kind="interaction", effect_id=effect.span_id,
        mechanism=mech_name, mechanism_id=f"{family}:{key}" if key else "",
        evidence_cause=[str(c) for c in raw.get("cause_cites") or [] if str(c) in shown],
        evidence_effect=[str(c) for c in raw.get("effect_cites") or [] if str(c) in shown],
        lineage=merge_lineage(cause.lineage, effect.lineage, ["mllm"]))

    # -- the three validity fields, all computed here, none read from the model -----------------
    link.latency_s = float(effect.span.start_s - cause.span.start_s)
    link.temporal_order = temporal_order(view, cause, effect)
    link.mechanism_support, link.assumptions = mechanism_support(link, spec)
    link.evidence_status = worst_status([cause.evidence_status, effect.evidence_status])
    return link


def temporal_order(view: VideoView, cause: InteractionSpan, effect: InteractionSpan,
                   tolerance_s: float = 0.15) -> str:
    """``valid`` | ``inverted`` | ``simultaneous`` | ``unresolved``.

    The tolerance is stride-aware: two onsets a single sample apart at a stride of 4 are not
    evidence of an order, and calling them ``inverted`` would report the sampling as a physics
    violation.
    """
    if cause.evidence_status != OBSERVED or effect.evidence_status != OBSERVED:
        return ORDER_UNRESOLVED
    from evaluation.scoring import artefact_corroboration as corr
    tol = tolerance_s * max(1.0, corr.sampling_scale(view.interval("contact_detector"), None))
    dt = float(effect.span.start_s - cause.span.start_s)
    if abs(dt) <= tol:
        return ORDER_SIMULTANEOUS
    return ORDER_VALID if dt > 0 else ORDER_INVERTED


def mechanism_support(link: CausalLink, spec: Optional[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """``observed`` when the mechanism's signature is in the evidence, ``assumed`` when only the
    order supports it (and then ``assumptions[]`` names what was taken for granted), ``unknown``
    when the signature's channel could not be read.

    The distinction is what keeps an ``assumed`` link from binding an ``implausible`` verdict in
    §6.2: a hypothesis supported only by "it happened afterwards" is not evidence of a mechanism.
    """
    if spec is None:
        return SUPPORT_UNKNOWN, ["the mechanism is outside the frozen list"]
    signature = spec.get("signature") or {}
    if not signature:
        return SUPPORT_ASSUMED, [str(a) for a in spec.get("default_assumptions") or []]
    evidence = " ".join(link.evidence_cause + link.evidence_effect).lower()
    hits = sum(1 for k in signature if str(k).split("_")[0] in evidence)
    if hits >= max(1, len(signature) // 2):
        return SUPPORT_OBSERVED, []
    if not link.evidence_cause and not link.evidence_effect:
        return SUPPORT_UNKNOWN, ["neither endpoint carries evidence"]
    return SUPPORT_ASSUMED, [str(a) for a in spec.get("default_assumptions") or []]


def latency_by_family(links: Sequence[CausalLink]) -> Dict[str, List[float]]:
    """What the bank contributes to the §6.2 ``latency`` ceiling: real links' latencies per family."""
    out: Dict[str, List[float]] = {}
    for l in links:
        if l.latency_s is None or l.temporal_order not in (ORDER_VALID, ORDER_SIMULTANEOUS):
            continue
        out.setdefault(l.family or "unknown", []).append(abs(float(l.latency_s)))
    return out
