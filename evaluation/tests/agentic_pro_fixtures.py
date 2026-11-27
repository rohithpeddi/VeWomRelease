"""
Fixtures for the agentic_pro tests.

Everything here is synthetic and cache-free: a :class:`VideoView` whose timeline is constructed
directly, tracker data built from boxes, and records built by hand.  The point is that the
invariants of §13.5 can be asserted without a GPU, without decoded frames and without the
perception caches — an invariant that only holds on real data is not an invariant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.agentic_pro.records import (
    KIND_TRACK, OBSERVED, PRESENT, STATUS_CONFIRMED, UNOBSERVABLE, AnomalyAnnotation, CausalLink,
    EntityRef, EventRecord, InteractionSpan, InteractionTuple, Look, Span, WindowRecord,
)
from evaluation.agentic_pro.scores import Exposure
from evaluation.agentic_pro.video import KIND_GENERATED, KIND_ORIGINAL, VideoView
from evaluation.scoring.timeline import Timeline, ToolTimeline

TOOLS = ("object_tracker", "object_detector", "contact_detector", "spatial_relation",
         "depth_estimator", "instance_appearance", "optical_flow_estimator", "vitpose_poses",
         "scene_graph_builder", "motion_estimator")


def make_timeline(n_frames: int, *, fps: float = 30.0, processed: Optional[Dict[str, Iterable[int]]] = None,
                  tools: Sequence[str] = TOOLS, video_id: str = "v", kind: str = "original",
                  pnr_frame: int = 0) -> Timeline:
    """A timeline where every tool covers every frame unless ``processed`` says otherwise."""
    tl = Timeline(video_id=video_id, kind=kind, fps=fps, n_frames=int(n_frames),
                  claimed_frames=int(n_frames), pnr_frame=pnr_frame, source="decoded")
    for tool in tools:
        frames = list(processed[tool]) if processed and tool in processed else list(range(n_frames))
        tl.tools[tool] = ToolTimeline(tool=tool, present=True, frames=[int(f) for f in frames],
                                      interval=1)
    return tl


def make_view(video_id: str = "v", *, n_frames: int = 60, fps: float = 30.0,
              kind: str = KIND_ORIGINAL, pnr_frame: int = 0, seam_s: float = 0.0,
              processed: Optional[Dict[str, Iterable[int]]] = None,
              caches: Optional[Dict[str, Dict[str, Any]]] = None) -> VideoView:
    """A :class:`VideoView` with an in-memory timeline and in-memory caches."""
    view = VideoView(stem="seg", video_id=video_id, cache_dir=Path("."), kind=kind, fps=fps,
                     pnr_frame=pnr_frame, seam_s=seam_s)
    view.timeline = make_timeline(n_frames, fps=fps, processed=processed, video_id=video_id,
                                  kind=kind, pnr_frame=pnr_frame)
    view._cache.update({t: {} for t in TOOLS})
    view._cache.update(caches or {})
    view._meta.update({t: {"frame_interval": 1, "width": 640, "height": 480} for t in TOOLS})
    return view


def tracker(tracks: Dict[str, Tuple[str, Dict[int, Sequence[float]]]]) -> Dict[str, Any]:
    """``{track_id: (label, {frame: bbox})}`` -> an ``object_tracker`` cache."""
    return {"tracks": {tid: {"label": label,
                             "trajectory": [{"frame": int(f), "bbox": [float(v) for v in b],
                                             "visible": True} for f, b in sorted(boxes.items())]}
                       for tid, (label, boxes) in tracks.items()},
            "num_frames": max((max(b) for _l, b in tracks.values() if b), default=0) + 1,
            "num_frames_sampled": max((len(b) for _l, b in tracks.values()), default=0)}


def contacts(events: Sequence[Tuple[str, str, int, int]]) -> Dict[str, Any]:
    return {"contact_events": [{"pair": [a, b], "start_frame": int(s), "end_frame": int(e)}
                               for a, b, s, e in events]}


def relations(per_frame: Dict[int, Sequence[Tuple[str, str, str]]]) -> Dict[str, Any]:
    return {"frame_relations": {int(f): [{"source_label": s, "relation": r, "target_label": t}
                                         for s, r, t in rows]
                                for f, rows in per_frame.items()}}


def entity(tid: str = "cup_1", label: str = "cup", participant: str = "P2",
           identity: str = "matched", role: str = "subject") -> EntityRef:
    return EntityRef(KIND_TRACK, tid, label, role, identity, participant, [10.0, 10.0, 40.0, 60.0])


def annotation(anomaly_id: str = "A-1", category: str = "C4", mechanism: str = "hover",
               start: int = 0, end: int = 10, fps: float = 30.0, *, entities=None,
               status: str = STATUS_CONFIRMED, evidence_status: str = OBSERVED,
               extent: int = 2, impact: Optional[str] = "none",
               evidence: Optional[Sequence[str]] = None, proposer_check: str = "rule",
               looks: int = 2) -> AnomalyAnnotation:
    return AnomalyAnnotation(
        anomaly_id=anomaly_id, category=category, mechanism=mechanism, region="future",
        span=Span(start, end, start / fps, end / fps),
        entities=list(entities) if entities is not None else [entity()],
        description="synthetic", evidence=list(evidence or ["B:contact_detector:cup_1@0.00s"]),
        lineage=["contact", "tracker"], proposer_check=proposer_check,
        looks=[Look(reading=mechanism, confidence=0.8) for _ in range(looks)],
        extent=extent, impact=impact, evidence_status=evidence_status, status=status)


def tuple_(verb: str = "pour", primary: Optional[EntityRef] = None,
           destination: Optional[EntityRef] = None, sct: str = "transfer/pour",
           status: str = OBSERVED) -> InteractionTuple:
    return InteractionTuple(verb=verb, primary_object=primary if primary is not None else entity(),
                            destination=destination, state_change_type=sct,
                            evidence=["B:contact_detector:cup_1@0.00s"],
                            lineage=["contact", "mllm"], proposed_by=["tool", "mllm"],
                            evidence_status=status, confidence=0.8)


def span(span_id: str = "I-o-01", start: int = 0, end: int = 30, fps: float = 30.0,
         tup: Optional[InteractionTuple] = None, occurrence: int = 0,
         single_window: bool = False, status: str = OBSERVED,
         windows: Optional[Sequence[str]] = None) -> InteractionSpan:
    return InteractionSpan(span_id=span_id, tuple=tup if tup is not None else tuple_(),
                           span=Span(start, end, start / fps, end / fps),
                           windows=list(windows or ["W-0"]), occurrence=occurrence,
                           single_window=single_window, confidence=0.8,
                           evidence=["B:contact_detector:cup_1@0.00s"],
                           lineage=["contact", "mllm"], evidence_status=status)


def window(window_id: str = "W-0", start: int = 0, end: int = 29, fps: float = 30.0,
           interactions: Optional[Sequence[InteractionTuple]] = None,
           processed: bool = True) -> WindowRecord:
    rec = WindowRecord(window_id, Span(start, end, start / fps, end / fps),
                       list(range(start, end + 1)), list(interactions or []))
    if not processed:
        rec.evidence_status = UNOBSERVABLE
        rec.unobservable_reason = "synthetic: not processed"
    else:
        rec.evidence_status = OBSERVED
        rec.outcome = PRESENT if rec.interactions else "absent"
    return rec


def event(event_id: str = "E-o-01", start: int = 0, end: int = 60, fps: float = 30.0,
          interactions: Optional[Sequence[str]] = None,
          outcome: Optional[Sequence[Dict[str, Any]]] = None) -> EventRecord:
    return EventRecord(event_id=event_id, span=Span(start, end, start / fps, end / fps),
                       description="synthetic event", interactions=list(interactions or ["I-o-01"]),
                       outcome_predicates=list(outcome or []), lineage=["contact", "relation"],
                       evidence_status=OBSERVED)


def link(link_id: str = "L-o-01", cause: str = "I-o-01", effect: str = "I-o-02",
         latency_s: float = 0.4, order: str = "valid", family: str = "transfer",
         status: str = OBSERVED) -> CausalLink:
    return CausalLink(link_id=link_id, cause_id=cause, effect_id=effect,
                      mechanism="tilt releases liquid", mechanism_id=f"{family}:tilt_releases_liquid",
                      latency_s=latency_s, temporal_order=order, mechanism_support="observed",
                      evidence_cause=["B:spatial_relation:a@0.10s"],
                      evidence_effect=["B:contact_detector:b@0.50s"],
                      lineage=["relation", "contact", "mllm"], evidence_status=status)


def exposure(entities: Optional[Dict[str, float]] = None, n_frames: int = 30,
             unprocessed: Optional[Iterable[int]] = None) -> Exposure:
    """A fixed exposure; ``unprocessed`` frames are unknown mass for EVERY entity."""
    weights = dict(entities or {"cup_1": 0.5, "table_1": 0.8})
    bad = set(int(f) for f in (unprocessed or ()))
    return Exposure.build(list(range(n_frames)), weights, status_of=lambda _e, f: f not in bad)
