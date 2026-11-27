"""
Records, evidence status and the bounds algebra (setup/AGENTIC_EVALUATION_PRO.md §0.2, §0.3).

Everything PRO produces is a typed record, and every score is a function of records computed by
code — so a score can always be traced to the annotations that produced it, and an annotation can
be audited by a human without reading a number (§0.3 rule 7).

The module's real job is the two mechanisms that r0.2 turned from sentences into code:

**Missing evidence never raises a score.**  Every entry a score reads carries an
``evidence_status`` from exactly four values:

===============  ==========================================================================
``observed``     the channel looked; ``outcome`` says whether it found the thing (``present``)
                 or looked and found nothing (``absent`` — ``known_empty``).  Enters the point
                 estimate AND both bounds.
``unobservable`` the channel never looked: ``not_processed`` / ``past_end`` on the timeline, a
                 missing cache, an unmatched participant, an object outside the detection
                 vocabulary, a rule's ``requires`` unmet, a ``perception_gap``.  Enters the
                 OPTIMISTIC bound only.
``unresolved``   the channel looked and the interpretation did not settle (looks disagree,
                 precedence ambiguous, rubric split).  Optimistic bound only.
``omitted``      a budget cap stopped the work (§9.3).  Optimistic bound only, and the cap is
                 named in the report.
===============  ==========================================================================

``not_applicable`` is NOT one of them: it is the answer of a rule whose ``applies_when`` failed
or whose exception held, and it carries no mass in either direction (§0.3 rule 12).  The two are
never conflated because only ``unobservable`` is unknown mass.

**The headline is the conservative endpoint.**  :class:`Bounds` is a triple plus a direction.
For a higher-is-better score the conservative endpoint is the lower bound; for a lower-is-better
one (every rate, every residual) it is the UPPER bound.  "Headline = conservative", never
"headline = lower".

**Lineage records dependency; it is not a vote.**  Every derived record carries the evidence
families it descends from, propagated through every layer.  A judgement votes ONCE, in its single
``primary_family`` (§7.4) — lineage is used only to recognise two judgements as the same evidence.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

RECORDS_VERSION = "agentic_pro_records_v1"

# -- evidence status --------------------------------------------------------------------------

OBSERVED = "observed"
UNOBSERVABLE = "unobservable"
UNRESOLVED = "unresolved"
OMITTED = "omitted"
STATUSES = (OBSERVED, UNOBSERVABLE, UNRESOLVED, OMITTED)

#: the ``outcome`` sub-field of ``observed`` (§0.2 rule 2)
PRESENT = "present"
ABSENT = "absent"

#: the answer of a rule that had nothing to say. Carries NO mass either way, so it is not a status.
NOT_APPLICABLE = "not_applicable"

#: statuses that contribute unknown mass — everything the channel did not settle
UNKNOWN_STATUSES = (UNOBSERVABLE, UNRESOLVED, OMITTED)


def is_known(status: str) -> bool:
    """Did the channel look AND settle it? (the only statuses that enter the point estimate)"""
    return status == OBSERVED


def worst_status(statuses: Iterable[str]) -> str:
    """The status a record inherits from its inputs: any unknown input makes the record unknown.

    Order of severity: ``omitted`` (a cap we chose) < ``unresolved`` (we looked, it did not
    settle) < ``unobservable`` (we never looked).  The most informative label wins so the report
    can say *why* the mass is unknown; ``observed`` only survives when every input is observed.
    """
    seen = [s for s in statuses if s in STATUSES]
    if not seen:
        return UNOBSERVABLE
    for s in (UNOBSERVABLE, UNRESOLVED, OMITTED):
        if s in seen:
            return s
    return OBSERVED


# -- lineage ----------------------------------------------------------------------------------

#: the evidence FAMILIES a record may descend from (§0.3 rule 11). A layer is never a new source.
LINEAGE_FAMILIES: Tuple[str, ...] = (
    "tracker", "depth", "contact", "relation", "flow", "appearance", "pose",
    "clip", "vjepa", "caption", "material", "mllm",
)

#: which family a cache belongs to — used to turn a rule's `requires` into lineage
CACHE_FAMILY: Dict[str, str] = {
    "object_tracker": "tracker",
    "object_detector": "tracker",
    "depth_estimator": "depth",
    "contact_detector": "contact",
    "spatial_relation": "relation",
    "scene_graph_builder": "relation",
    "optical_flow_estimator": "flow",
    "instance_appearance": "appearance",
    "vitpose_poses": "pose",
    "clip_extractor": "clip",
    "vbench_consistency": "clip",
    "vjepa2_extractor": "vjepa",
    "material_classifier": "material",
    "material_classifier_windows": "material",
    "motion_estimator": "tracker",
    "point_tracker": "tracker",
}


def families_of(caches: Iterable[str]) -> List[str]:
    """Cache names -> sorted lineage families (unknown caches are dropped, never invented)."""
    return sorted({CACHE_FAMILY[c] for c in caches if c in CACHE_FAMILY})


def merge_lineage(*lineages: Iterable[str]) -> List[str]:
    out: Set[str] = set()
    for lin in lineages:
        out.update(f for f in (lin or ()) if f in LINEAGE_FAMILIES)
    return sorted(out)


# -- bounds -----------------------------------------------------------------------------------

UP = "up"       # higher is better: the conservative endpoint is the LOWER bound
DOWN = "down"   # lower is better: the conservative endpoint is the UPPER bound


@dataclass
class Bounds:
    """``(conservative, point, optimistic)`` plus coverage — every PRO score is one of these.

    ``point`` is computed over ``observed`` entries only and is a DIAGNOSTIC printed beside the
    headline with its coverage; it is never the number a model is ranked on.

    ``lower`` / ``upper`` are the interval endpoints; ``headline`` picks the conservative one
    according to ``direction``.  A comparison between two models is made on their headlines and
    abstains when the intervals overlap (§8).
    """

    lower: float
    point: Optional[float]
    upper: float
    coverage: float = 1.0
    direction: str = UP
    applicable: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if self.lower > self.upper:                      # a bound that crossed is a bug, not a number
            self.lower, self.upper = self.upper, self.lower
            self.note = (self.note + "; " if self.note else "") + "bounds_crossed_swapped"

    @property
    def headline(self) -> float:
        """The conservative endpoint: lower for a higher-is-better score, upper for lower-is-better."""
        return self.lower if self.direction == UP else self.upper

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def clamped(self, lo: float = 0.0, hi: float = 1.0) -> "Bounds":
        return Bounds(min(hi, max(lo, self.lower)), None if self.point is None else min(hi, max(lo, self.point)),
                      min(hi, max(lo, self.upper)), self.coverage, self.direction, self.applicable, self.note)

    def to_dict(self) -> Dict[str, Any]:
        return {"lower": _r(self.lower), "point": _r(self.point), "upper": _r(self.upper),
                "headline": _r(self.headline), "coverage": _r(self.coverage),
                "direction": self.direction, "applicable": self.applicable, "note": self.note}

    @classmethod
    def not_applicable(cls, direction: str = UP, note: str = "") -> "Bounds":
        return cls(0.0, None, 1.0, 0.0, direction, False, note or NOT_APPLICABLE)

    @classmethod
    def exact(cls, value: float, direction: str = UP, coverage: float = 1.0) -> "Bounds":
        return cls(value, value, value, coverage, direction)


def _r(x: Optional[float], nd: int = 6) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


def combine_weighted(parts: Dict[str, Tuple[Bounds, float]], direction: str = UP) -> Bounds:
    """Fixed-weight combination with renormalisation over the APPLICABLE parts only (§8.2).

    A part drops out only when it is structurally ``not_applicable``; unknown mass never removes
    one, because removing a component would move weight onto a better-performing one and let
    deleting evidence raise the headline.
    """
    usable = {k: (b, w) for k, (b, w) in parts.items() if b.applicable and w > 0}
    total = sum(w for _b, w in usable.values())
    if total <= 0:
        return Bounds.not_applicable(direction, "no_applicable_components")
    lower = sum(b.lower * w for b, w in usable.values()) / total
    upper = sum(b.upper * w for b, w in usable.values()) / total
    pts = [(b.point, w) for b, w in usable.values() if b.point is not None]
    point = (sum(p * w for p, w in pts) / sum(w for _p, w in pts)) if pts else None
    cov = sum(b.coverage * w for b, w in usable.values()) / total
    note = "" if len(usable) == len(parts) else "renormalised:" + ",".join(sorted(set(parts) - set(usable)))
    return Bounds(lower, point, upper, cov, direction, True, note)


# -- shared record pieces ---------------------------------------------------------------------


@dataclass
class Span:
    """A frame span on ONE video's own clock, with its seconds. Frames are NATIVE indices."""

    start_frame: int
    end_frame: int
    start_s: float = 0.0
    end_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    @property
    def n_frames(self) -> int:
        return max(0, int(self.end_frame) - int(self.start_frame) + 1)

    def frames(self) -> range:
        return range(int(self.start_frame), int(self.end_frame) + 1)

    def overlaps(self, other: "Span") -> bool:
        return not (self.end_frame < other.start_frame or other.end_frame < self.start_frame)

    def iou(self, other: "Span") -> float:
        lo = max(self.start_frame, other.start_frame)
        hi = min(self.end_frame, other.end_frame)
        inter = max(0, hi - lo + 1)
        union = self.n_frames + other.n_frames - inter
        return (inter / union) if union > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"start_frame": int(self.start_frame), "end_frame": int(self.end_frame),
                "start_s": _r(self.start_s, 3), "end_s": _r(self.end_s, 3)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Span":
        return cls(int(d.get("start_frame", 0)), int(d.get("end_frame", 0)),
                   float(d.get("start_s", 0.0)), float(d.get("end_s", 0.0)))


#: how an entity was grounded (§3.4)
KIND_TRACK = "track"
KIND_VISUAL = "visual"        # provisional: a label + box the detector never tracked

IDENTITY_MATCHED = "matched"
IDENTITY_AMBIGUOUS = "ambiguous"
IDENTITY_ABSENT = "absent"
IDENTITY_PROVISIONAL = "provisional"
IDENTITY_CLASS = "class"      # a non-participant named by the final L2 pass: class identity only


@dataclass
class EntityRef:
    """A grounded entity.  A ``visual`` entity is a detector blind spot made visible as such:
    it may carry an L1 annotation (with ``identity_uncertain``), may be an L2 tool object or
    destination, and may NEVER be a primary object or an object-sensitive L5 match (§3.4)."""

    kind: str = KIND_TRACK
    id: str = ""
    label: str = ""
    role: str = "subject"
    identity: str = IDENTITY_MATCHED
    participant: str = ""                       # "P1".. when the entity is a frozen participant
    box_at_start: Optional[List[float]] = None
    frame: Optional[int] = None                 # the named grid frame a visual box was given on

    @property
    def identity_uncertain(self) -> bool:
        return self.kind == KIND_VISUAL or self.identity in (IDENTITY_PROVISIONAL, IDENTITY_AMBIGUOUS)

    @property
    def may_be_primary(self) -> bool:
        return self.kind == KIND_TRACK

    def key(self) -> str:
        """What ``shared participant`` in the defect-identity test compares (§2.2)."""
        return self.participant or self.id or f"{self.kind}:{self.label}"

    def to_dict(self) -> Dict[str, Any]:
        d = {"kind": self.kind, "id": self.id, "label": self.label, "role": self.role,
             "identity": self.identity}
        if self.participant:
            d["participant"] = self.participant
        if self.box_at_start is not None:
            d["box_at_start"] = [round(float(v), 2) for v in self.box_at_start]
        if self.frame is not None:
            d["frame"] = int(self.frame)
        if self.identity_uncertain:
            d["identity_uncertain"] = True
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EntityRef":
        return cls(str(d.get("kind", KIND_TRACK)), str(d.get("id", "")), str(d.get("label", "")),
                   str(d.get("role", "subject")), str(d.get("identity", IDENTITY_MATCHED)),
                   str(d.get("participant", "")), d.get("box_at_start"), d.get("frame"))


@dataclass
class Look:
    """One confirmation look.  Two agreeing looks are a CONSISTENCY CHECK on one judge, never a
    verification and never two votes (§0.2 rule 3, §3.5)."""

    grid: str = ""
    reading: str = ""           # a mechanism from the closed list, or "none"
    entities: List[str] = field(default_factory=list)
    confidence: float = 0.0
    seed: Optional[int] = None
    observation: str = ""
    cites: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"grid": self.grid, "reading": self.reading, "entities": list(self.entities),
                "confidence": _r(self.confidence, 3), "seed": self.seed,
                "observation": self.observation, "cites": list(self.cites)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Look":
        return cls(str(d.get("grid", "")), str(d.get("reading", "")),
                   [str(x) for x in d.get("entities") or []], float(d.get("confidence") or 0.0),
                   d.get("seed"), str(d.get("observation", "")),
                   [str(x) for x in d.get("cites") or []])


# -- L1 ---------------------------------------------------------------------------------------

REGION_CONTEXT = "context"      # before the PNR (originals only)
REGION_SEAM = "seam"            # the first `seam_s` after the PNR (generations only)
REGION_FUTURE = "future"
REGION_NOT_REACHED = "not_reached"
REGIONS = (REGION_CONTEXT, REGION_SEAM, REGION_FUTURE, REGION_NOT_REACHED)

STATUS_CONFIRMED = "confirmed"
STATUS_REJECTED = "rejected"
STATUS_UNGROUNDED = "ungrounded"
STATUS_UNRESOLVED = "unresolved"
STATUS_OMITTED = "omitted"
ANNOTATION_STATUSES = (STATUS_CONFIRMED, STATUS_REJECTED, STATUS_UNGROUNDED,
                       STATUS_UNRESOLVED, STATUS_OMITTED)

PROPOSER_TOOL = "tool_triggered"
PROPOSER_MLLM = "mllm_proposed"
PROPOSER_BOTH = "both"
PROPOSER_PRECHECK = "causal_precheck"
PROPOSER_RUBRIC = "rubric"

IMPACT_NONE = "none"
IMPACT_INTERACTION = "interaction"
IMPACT_EVENT = "event"


@dataclass
class AnomalyAnnotation:
    """§3.2.  The unit of Layer 1: what a human annotation protocol produces, so agreement can be
    measured per category.

    ``status`` is the annotation's own resolution; ``evidence_status`` is what the SCORE reads.
    Only ``confirmed`` annotations enter the point estimate; ``unresolved`` and ``omitted``
    candidates carry their weight into the upper bound of the anomaly rate as ``U_c`` (§8.1);
    ``rejected`` and ``ungrounded`` are kept for the agreement study and the proposer audit.
    """

    anomaly_id: str
    category: str
    mechanism: str
    region: str
    span: Span
    entities: List[EntityRef] = field(default_factory=list)
    description: str = ""
    evidence: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    proposer: str = PROPOSER_TOOL
    proposer_check: str = ""
    mllm_category: str = ""                 # the model's own category: recorded, never used (§3.4)
    mechanism_raw: str = ""                 # a C8 free-text mechanism, verbatim
    corroboration: str = "suspected"        # confirmed | suspected | explained
    corroboration_detail: Dict[str, Any] = field(default_factory=dict)
    looks: List[Look] = field(default_factory=list)
    extent: int = 2
    impact: Optional[str] = None            # L1 leaves it empty; L4 stamps it (§2.3)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT
    status: str = STATUS_UNRESOLVED
    unobservable_reason: str = ""

    # -- derived ------------------------------------------------------------------------------
    @property
    def looks_agree(self) -> bool:
        """The record stores *this*, not "verified" (§3.5)."""
        readings = [l.reading for l in self.looks if l.reading]
        return len(readings) >= 2 and len(set(readings)) == 1

    @property
    def identity_uncertain(self) -> bool:
        return any(e.identity_uncertain for e in self.entities)

    @property
    def participants(self) -> Set[str]:
        return {e.key() for e in self.entities if e.key()}

    @property
    def counts_in_point(self) -> bool:
        return self.status == STATUS_CONFIRMED and self.evidence_status == OBSERVED

    @property
    def counts_in_unknown(self) -> bool:
        """``unresolved`` / ``omitted`` candidates are the ``U_c`` mass of §8.1."""
        return self.status in (STATUS_UNRESOLVED, STATUS_OMITTED)

    def severity_multiplier(self, w_extent: Dict[Any, float], w_impact: Dict[str, float]) -> float:
        """``w_extent[extent] x w_impact[impact]`` — every factor <= 1 by construction (§2.3)."""
        we = float(w_extent.get(self.extent, w_extent.get(str(self.extent), 1.0)))
        wi = float(w_impact.get(self.impact or IMPACT_NONE, 1.0))
        return max(0.0, min(1.0, we)) * max(0.0, min(1.0, wi))

    def to_dict(self) -> Dict[str, Any]:
        d = {"anomaly_id": self.anomaly_id, "category": self.category, "mechanism": self.mechanism,
             "region": self.region, "span": self.span.to_dict(),
             "entities": [e.to_dict() for e in self.entities], "description": self.description,
             "evidence": list(self.evidence), "lineage": list(self.lineage),
             "proposer": self.proposer, "proposer_check": self.proposer_check,
             "corroboration": self.corroboration, "corroboration_detail": dict(self.corroboration_detail),
             "looks": [l.to_dict() for l in self.looks], "looks_agree": self.looks_agree,
             "extent": self.extent, "impact": self.impact,
             "evidence_status": self.evidence_status, "outcome": self.outcome, "status": self.status}
        if self.mllm_category:
            d["mllm_category"] = self.mllm_category
        if self.mechanism_raw:
            d["mechanism_raw"] = self.mechanism_raw
        if self.unobservable_reason:
            d["unobservable_reason"] = self.unobservable_reason
        if self.identity_uncertain:
            d["identity_uncertain"] = True
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnomalyAnnotation":
        return cls(
            str(d.get("anomaly_id", "")), str(d.get("category", "C8")), str(d.get("mechanism", "other")),
            str(d.get("region", REGION_FUTURE)), Span.from_dict(d.get("span") or {}),
            [EntityRef.from_dict(e) for e in d.get("entities") or []], str(d.get("description", "")),
            [str(x) for x in d.get("evidence") or []], [str(x) for x in d.get("lineage") or []],
            str(d.get("proposer", PROPOSER_TOOL)), str(d.get("proposer_check", "")),
            str(d.get("mllm_category", "")), str(d.get("mechanism_raw", "")),
            str(d.get("corroboration", "suspected")), dict(d.get("corroboration_detail") or {}),
            [Look.from_dict(l) for l in d.get("looks") or []], int(d.get("extent", 2)),
            d.get("impact"), str(d.get("evidence_status", OBSERVED)), str(d.get("outcome", PRESENT)),
            str(d.get("status", STATUS_UNRESOLVED)), str(d.get("unobservable_reason", "")))


# -- L2 ---------------------------------------------------------------------------------------


@dataclass
class InteractionTuple:
    """§4.2.  The tuple the anticipation pipeline already uses, with grounding added — so a PRO
    interaction span and a textual anticipation prediction are the same kind of object."""

    verb: str = ""
    verb_raw: str = ""                       # an out-of-vocabulary verb, verbatim (§12 proposal)
    primary_object: Optional[EntityRef] = None
    tool_object: Optional[EntityRef] = None
    destination: Optional[EntityRef] = None
    actor: Optional[EntityRef] = None
    state_change_type: str = ""
    final_state: str = ""
    evidence: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    proposed_by: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT
    confidence: float = 0.0
    grounded: bool = True

    @property
    def verb_family(self) -> str:
        return self.state_change_type.split("/")[0] if "/" in self.state_change_type else self.state_change_type

    def canonical_key(self) -> Tuple[str, str, str]:
        """What §4.4 merges adjacent windows on: verb family, primary and destination participants."""
        return (self.verb or self.verb_raw,
                self.primary_object.key() if self.primary_object else "",
                self.destination.key() if self.destination else "")

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"verb": self.verb, "state_change_type": self.state_change_type,
                             "final_state": self.final_state, "evidence": list(self.evidence),
                             "lineage": list(self.lineage), "proposed_by": list(self.proposed_by),
                             "evidence_status": self.evidence_status, "outcome": self.outcome,
                             "confidence": _r(self.confidence, 3), "grounded": self.grounded}
        if self.verb_raw:
            d["verb_raw"] = self.verb_raw
        for name in ("primary_object", "tool_object", "destination", "actor"):
            e = getattr(self, name)
            d[name] = e.to_dict() if e is not None else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InteractionTuple":
        def _e(k: str) -> Optional[EntityRef]:
            v = d.get(k)
            return EntityRef.from_dict(v) if isinstance(v, dict) else None
        return cls(str(d.get("verb", "")), str(d.get("verb_raw", "")), _e("primary_object"),
                   _e("tool_object"), _e("destination"), _e("actor"),
                   str(d.get("state_change_type", "")), str(d.get("final_state", "")),
                   [str(x) for x in d.get("evidence") or []], [str(x) for x in d.get("lineage") or []],
                   [str(x) for x in d.get("proposed_by") or []],
                   str(d.get("evidence_status", OBSERVED)), str(d.get("outcome", PRESENT)),
                   float(d.get("confidence") or 0.0), bool(d.get("grounded", True)))


@dataclass
class WindowRecord:
    """One 1 s window of one video (§4.1).  A processed window with no tuple is ``known_empty``
    and carries NO unknown mass; an unprocessed one produced nothing to mark, so its mass is
    counted from the timeline instead (§8.2)."""

    window_id: str
    span: Span
    frames: List[int] = field(default_factory=list)
    interactions: List[InteractionTuple] = field(default_factory=list)
    no_interaction: bool = False
    evidence_status: str = OBSERVED
    outcome: str = PRESENT
    unobservable_reason: str = ""
    tool_proposals: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def known_empty(self) -> bool:
        """Processed, and nothing happened.  Distinct from ``not_observed`` (§8.2)."""
        return self.evidence_status == OBSERVED and not self.interactions

    @property
    def processed(self) -> bool:
        return self.evidence_status == OBSERVED

    def to_dict(self) -> Dict[str, Any]:
        return {"window_id": self.window_id, "span": self.span.to_dict(), "frames": list(self.frames),
                "interactions": [i.to_dict() for i in self.interactions],
                "no_interaction": self.no_interaction, "known_empty": self.known_empty,
                "evidence_status": self.evidence_status, "outcome": self.outcome,
                "unobservable_reason": self.unobservable_reason,
                "tool_proposals": list(self.tool_proposals)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WindowRecord":
        return cls(str(d.get("window_id", "")), Span.from_dict(d.get("span") or {}),
                   [int(f) for f in d.get("frames") or []],
                   [InteractionTuple.from_dict(i) for i in d.get("interactions") or []],
                   bool(d.get("no_interaction", False)), str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome", PRESENT)), str(d.get("unobservable_reason", "")),
                   list(d.get("tool_proposals") or []))


@dataclass
class InteractionSpan:
    """Adjacent windows carrying the same canonical tuple, merged (§4.4).

    ``single_window`` is kept because a tuple seen in exactly one window is half the evidence of
    one seen in three, and §8.2 weights it accordingly.  ``occurrence`` ties repeated
    interactions (pour, pause, pour) in order within their tuple class, which §7.1 needs.
    """

    span_id: str
    tuple: InteractionTuple
    span: Span
    windows: List[str] = field(default_factory=list)
    occurrence: int = 0
    single_window: bool = False
    confidence: float = 0.0
    evidence: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT

    def to_dict(self) -> Dict[str, Any]:
        return {"span_id": self.span_id, "tuple": self.tuple.to_dict(), "span": self.span.to_dict(),
                "windows": list(self.windows), "occurrence": self.occurrence,
                "single_window": self.single_window, "confidence": _r(self.confidence, 3),
                "evidence": list(self.evidence), "lineage": list(self.lineage),
                "evidence_status": self.evidence_status, "outcome": self.outcome}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InteractionSpan":
        return cls(str(d.get("span_id", "")), InteractionTuple.from_dict(d.get("tuple") or {}),
                   Span.from_dict(d.get("span") or {}), [str(w) for w in d.get("windows") or []],
                   int(d.get("occurrence", 0)), bool(d.get("single_window", False)),
                   float(d.get("confidence") or 0.0), [str(x) for x in d.get("evidence") or []],
                   [str(x) for x in d.get("lineage") or []], str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome", PRESENT)))


# -- L3 ---------------------------------------------------------------------------------------

ORDER_VALID = "valid"
ORDER_INVERTED = "inverted"
ORDER_SIMULTANEOUS = "simultaneous"
ORDER_UNRESOLVED = "unresolved"

SUPPORT_OBSERVED = "observed"
SUPPORT_ASSUMED = "assumed"
SUPPORT_UNKNOWN = "unknown"


@dataclass
class CausalLink:
    """§5.3.  A link is a MECHANISM HYPOTHESIS, not a claim about order.

    r0.1 discarded links whose effect preceded their cause, and §6.2 then had nothing to detect
    ``effect_before_cause`` with.  Links are therefore kept whenever both endpoints are grounded,
    and the evidence for the hypothesis is carried separately from its temporal validity:
    ``latency_s`` is SIGNED and computed by code from the two onsets, never read from the MLLM.
    """

    link_id: str
    cause_kind: str = "interaction"
    cause_id: str = ""
    effect_kind: str = "interaction"
    effect_id: str = ""
    mechanism: str = ""
    mechanism_id: str = ""
    latency_s: Optional[float] = None
    temporal_order: str = ORDER_UNRESOLVED
    mechanism_support: str = SUPPORT_UNKNOWN
    assumptions: List[str] = field(default_factory=list)
    evidence_cause: List[str] = field(default_factory=list)
    evidence_effect: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT

    @property
    def family(self) -> str:
        return self.mechanism_id.split(":")[0] if ":" in self.mechanism_id else ""

    def to_dict(self) -> Dict[str, Any]:
        return {"link_id": self.link_id,
                "cause": {"kind": self.cause_kind, "id": self.cause_id},
                "effect": {"kind": self.effect_kind, "id": self.effect_id},
                "mechanism": self.mechanism, "mechanism_id": self.mechanism_id,
                "latency_s": _r(self.latency_s, 3), "temporal_order": self.temporal_order,
                "mechanism_support": self.mechanism_support, "assumptions": list(self.assumptions),
                "evidence": {"cause": list(self.evidence_cause), "effect": list(self.evidence_effect)},
                "lineage": list(self.lineage), "evidence_status": self.evidence_status,
                "outcome": self.outcome}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CausalLink":
        c, e = d.get("cause") or {}, d.get("effect") or {}
        ev = d.get("evidence") or {}
        return cls(str(d.get("link_id", "")), str(c.get("kind", "interaction")), str(c.get("id", "")),
                   str(e.get("kind", "interaction")), str(e.get("id", "")),
                   str(d.get("mechanism", "")), str(d.get("mechanism_id", "")),
                   d.get("latency_s"), str(d.get("temporal_order", ORDER_UNRESOLVED)),
                   str(d.get("mechanism_support", SUPPORT_UNKNOWN)),
                   [str(x) for x in d.get("assumptions") or []],
                   [str(x) for x in ev.get("cause") or []], [str(x) for x in ev.get("effect") or []],
                   [str(x) for x in d.get("lineage") or []], str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome", PRESENT)))


@dataclass
class EventRecord:
    """§5.2.  A maximal span over which the interaction structure is stable.

    ``preconditions`` and ``outcome_predicates`` reuse the r4.0 outcome vocabulary and derivation
    (``evaluation.agentic.outcome``), so an event's predicates are derived from caches FIRST and
    the MLLM may only add predicates the vocabulary already contains.
    """

    event_id: str
    span: Span
    description: str = ""
    participants: List[Dict[str, str]] = field(default_factory=list)
    interactions: List[str] = field(default_factory=list)
    preconditions: List[Dict[str, Any]] = field(default_factory=list)
    outcome_predicates: List[Dict[str, Any]] = field(default_factory=list)
    causal_links: List[str] = field(default_factory=list)
    anomalies_in_span: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT

    def to_dict(self) -> Dict[str, Any]:
        return {"event_id": self.event_id, "span": self.span.to_dict(), "description": self.description,
                "participants": list(self.participants), "interactions": list(self.interactions),
                "preconditions": list(self.preconditions), "outcome": list(self.outcome_predicates),
                "causal_links": list(self.causal_links),
                "anomalies_in_span": list(self.anomalies_in_span), "lineage": list(self.lineage),
                "evidence_status": self.evidence_status, "outcome_status": self.outcome}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EventRecord":
        return cls(str(d.get("event_id", "")), Span.from_dict(d.get("span") or {}),
                   str(d.get("description", "")), list(d.get("participants") or []),
                   [str(x) for x in d.get("interactions") or []], list(d.get("preconditions") or []),
                   list(d.get("outcome") or []), [str(x) for x in d.get("causal_links") or []],
                   [str(x) for x in d.get("anomalies_in_span") or []],
                   [str(x) for x in d.get("lineage") or []], str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome_status", PRESENT)))


# -- L4 ---------------------------------------------------------------------------------------

VERDICT_PLAUSIBLE = "plausible"
VERDICT_IMPLAUSIBLE = "implausible"
VERDICT_UNDETERMINED = "undetermined"
VERDICT_NOT_APPLICABLE = NOT_APPLICABLE
VERDICTS = (VERDICT_PLAUSIBLE, VERDICT_IMPLAUSIBLE, VERDICT_UNDETERMINED, VERDICT_NOT_APPLICABLE)


@dataclass
class PlausibilityVerdict:
    """§6.4.  Only ``plausible`` and ``implausible`` are decisions.

    ``applicability`` keeps each rule's header outcome so a reader can see WHY a rule did or did
    not fire — an unmet ``requires`` (the rule could not look) and a present exception (the rule
    does not apply) look identical in the verdict and are opposite in the bounds.
    """

    verdict_id: str
    target_kind: str            # interaction | link
    target_id: str
    verdict: str = VERDICT_UNDETERMINED
    source: str = "rubric"      # precheck:<name> | rubric | evidence
    rubric: str = ""
    applicability: Dict[str, str] = field(default_factory=dict)
    answers: List[Dict[str, Any]] = field(default_factory=list)
    mechanism: str = ""
    anomaly_ids: List[str] = field(default_factory=list)
    explanation: str = ""
    lineage: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT
    confidence: float = 0.0

    @property
    def decided(self) -> bool:
        return self.verdict in (VERDICT_PLAUSIBLE, VERDICT_IMPLAUSIBLE)

    def to_dict(self) -> Dict[str, Any]:
        return {"verdict_id": self.verdict_id,
                "target": {"kind": self.target_kind, "id": self.target_id},
                "verdict": self.verdict, "source": self.source, "rubric": self.rubric,
                "applicability": dict(self.applicability), "answers": list(self.answers),
                "mechanism": self.mechanism, "anomaly_ids": list(self.anomaly_ids),
                "explanation": self.explanation, "lineage": list(self.lineage),
                "evidence_status": self.evidence_status, "outcome": self.outcome,
                "confidence": _r(self.confidence, 3)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlausibilityVerdict":
        t = d.get("target") or {}
        return cls(str(d.get("verdict_id", "")), str(t.get("kind", "interaction")), str(t.get("id", "")),
                   str(d.get("verdict", VERDICT_UNDETERMINED)), str(d.get("source", "rubric")),
                   str(d.get("rubric", "")), dict(d.get("applicability") or {}),
                   list(d.get("answers") or []), str(d.get("mechanism", "")),
                   [str(x) for x in d.get("anomaly_ids") or []], str(d.get("explanation", "")),
                   [str(x) for x in d.get("lineage") or []], str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome", PRESENT)), float(d.get("confidence") or 0.0))


# -- L5 ---------------------------------------------------------------------------------------

ENTRY_MATCHED = "matched"
ENTRY_SUBSTITUTED = "substituted"
ENTRY_MISSING = "missing"
ENTRY_HALLUCINATED = "hallucinated"
ENTRY_UNOBSERVABLE = "unobservable"
ENTRY_TYPES = (ENTRY_MATCHED, ENTRY_SUBSTITUTED, ENTRY_MISSING, ENTRY_HALLUCINATED, ENTRY_UNOBSERVABLE)

REASON_NOT_REACHED = "not_reached"
REASON_PERCEPTION_GAP = "perception_gap"


@dataclass
class DiffEntry:
    """One row of the §7.2 comparison.  ``reason`` is from the closed list of §7.3.

    ``not_reached`` and ``unobservable`` are never confused: ``not_reached`` is decided by the
    timeline's END (the generation stopped before this; an OBSERVED absence, and a fact about the
    generation), ``unobservable`` by ``frame_status`` INSIDE the clip (the channel never looked).
    """

    entry_type: str
    orig_id: str = ""
    gen_id: str = ""
    d: Optional[float] = None
    match_level: Dict[str, str] = field(default_factory=dict)
    what_differs: List[str] = field(default_factory=list)
    onset_residual_s: Optional[float] = None
    reason: str = ""
    explanation: str = ""
    cites: List[str] = field(default_factory=list)
    evidence_status: str = OBSERVED
    outcome: str = PRESENT
    side: str = ""                  # which side is unobservable, when it is
    why: str = ""
    single_window: bool = False

    @property
    def soft_score(self) -> float:
        """``s = 1 - d`` for a substituted pair; 1 for a match; 0 otherwise (§8.2)."""
        if self.entry_type == ENTRY_MATCHED:
            return 1.0
        if self.entry_type == ENTRY_SUBSTITUTED and self.d is not None:
            return max(0.0, min(1.0, 1.0 - float(self.d)))
        return 0.0

    @property
    def weight(self) -> float:
        return 0.5 if self.single_window else 1.0

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"entry_type": self.entry_type, "evidence_status": self.evidence_status,
                             "outcome": self.outcome}
        if self.orig_id:
            d["orig"] = self.orig_id
        if self.gen_id:
            d["gen"] = self.gen_id
        if self.d is not None:
            d["d"] = _r(self.d, 4)
        if self.match_level:
            d["match_level"] = dict(self.match_level)
        if self.what_differs:
            d["what_differs"] = list(self.what_differs)
        if self.onset_residual_s is not None:
            d["onset_residual_s"] = _r(self.onset_residual_s, 3)
        for k in ("reason", "explanation", "side", "why"):
            v = getattr(self, k)
            if v:
                d[k] = v
        if self.cites:
            d["cites"] = list(self.cites)
        if self.single_window:
            d["single_window"] = True
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DiffEntry":
        return cls(str(d.get("entry_type", ENTRY_MATCHED)), str(d.get("orig", "")), str(d.get("gen", "")),
                   d.get("d"), dict(d.get("match_level") or {}),
                   [str(x) for x in d.get("what_differs") or []], d.get("onset_residual_s"),
                   str(d.get("reason", "")), str(d.get("explanation", "")),
                   [str(x) for x in d.get("cites") or []], str(d.get("evidence_status", OBSERVED)),
                   str(d.get("outcome", PRESENT)), str(d.get("side", "")), str(d.get("why", "")),
                   bool(d.get("single_window", False)))


@dataclass
class Judgement:
    """One thing the pair verdict may vote with (§7.4).

    A judgement votes ONCE, in its single ``primary_family`` — the family whose evidence DECIDED
    it (``mllm`` for anything an MLLM reading decided, whatever caches it was shown).  ``lineage``
    records dependency and is used only to recognise two judgements as the same evidence.
    """

    name: str
    vote: str = "none"              # same | different | none
    primary_family: str = "mllm"
    lineage: List[str] = field(default_factory=list)
    value: Optional[float] = None
    evidence_status: str = OBSERVED

    @property
    def base(self) -> Set[str]:
        """The EVIDENCE the judgement rests on: its lineage without the judging act itself."""
        return {f for f in self.lineage if f != "mllm"}

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "vote": self.vote, "primary_family": self.primary_family,
                "lineage": list(self.lineage), "value": _r(self.value),
                "evidence_status": self.evidence_status}


@dataclass
class SemanticDiff:
    """§7.2.  The whole comparison of one (original, generated) pair."""

    orig_id: str
    gen_id: str
    tempo: Dict[str, Any] = field(default_factory=dict)
    interactions: List[DiffEntry] = field(default_factory=list)
    events: List[DiffEntry] = field(default_factory=list)
    causal_links: List[DiffEntry] = field(default_factory=list)
    reordered: List[Tuple[str, str]] = field(default_factory=list)
    order_agreement: Optional[float] = None
    timing: Dict[str, Any] = field(default_factory=dict)
    outcome: Dict[str, Any] = field(default_factory=dict)
    plausibility: Dict[str, int] = field(default_factory=dict)
    unknown_windows: Dict[str, float] = field(default_factory=dict)
    verdict: Dict[str, Any] = field(default_factory=dict)
    lineage: List[str] = field(default_factory=list)
    explanation: str = ""

    def entries_of(self, kind: str) -> List[DiffEntry]:
        return {"interactions": self.interactions, "events": self.events,
                "causal_links": self.causal_links}.get(kind, [])

    def to_dict(self) -> Dict[str, Any]:
        def _group(entries: Sequence[DiffEntry]) -> Dict[str, List[Dict[str, Any]]]:
            out: Dict[str, List[Dict[str, Any]]] = {t: [] for t in ENTRY_TYPES}
            for e in entries:
                out[e.entry_type if e.entry_type in out else ENTRY_UNOBSERVABLE].append(e.to_dict())
            return out
        return {"pair": {"orig": self.orig_id, "gen": self.gen_id}, "tempo": dict(self.tempo),
                "interactions": {**_group(self.interactions),
                                 "reordered": [list(p) for p in self.reordered],
                                 "order_agreement": _r(self.order_agreement, 4),
                                 "timing": dict(self.timing)},
                "events": _group(self.events), "causal_links": _group(self.causal_links),
                "outcome": dict(self.outcome), "plausibility": dict(self.plausibility),
                "unknown_windows": {k: _r(v, 4) for k, v in self.unknown_windows.items()},
                "verdict": dict(self.verdict), "lineage": list(self.lineage),
                "explanation": self.explanation}


def dumps(obj: Any) -> Any:
    """``to_dict()`` when the object has one, ``asdict`` for a plain dataclass, else the value."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, (list, tuple)):
        return [dumps(x) for x in obj]
    if isinstance(obj, dict):
        return {k: dumps(v) for k, v in obj.items()}
    try:
        return asdict(obj)
    except TypeError:
        return obj
