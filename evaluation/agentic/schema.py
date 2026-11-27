"""
Data contracts for the agentic evaluator (setup/AGENTIC_EVALUATION.md §3, §5, §7).

Every object here is a plain dataclass with ``to_dict`` / ``from_dict`` so
agendas, calibration records, results and reports round-trip through the
JSON layout of §7. Hashes are SHA-256 over canonical JSON.

Deterministic ``CheckResult`` and VLM-authored ``CheckFinding`` are
separate types on purpose (§6.2): a finding never carries a score.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "agentic-1.0"

# --------------------------------------------------------------------------
# Constructs (§5.3)
# --------------------------------------------------------------------------

RF = "reference_fidelity"
PP = "physical_plausibility"
VQ = "visual_quality"
CA = "conditioning_adherence"
CONSTRUCTS: Tuple[str, ...] = (RF, PP, VQ, CA)
CONSTRUCT_ALIASES: Dict[str, str] = {
    "RF": RF, "PP": PP, "VQ": VQ, "CA": CA,
    RF: RF, PP: PP, VQ: VQ, CA: CA,
    "fidelity": RF, "plausibility": PP, "quality": VQ, "conditioning": CA,
    "visual_temporal_quality": VQ,
}


def norm_construct(value: Any) -> Optional[str]:
    """Map a construct name / alias onto the canonical constant (None if unknown)."""
    if value is None:
        return None
    return CONSTRUCT_ALIASES.get(str(value).strip())


# --------------------------------------------------------------------------
# Status vocabularies
# --------------------------------------------------------------------------

# calibration statuses (Phase A, §3.3)
CAL_DISCRIMINATES = "discriminates"
CAL_CEILING_VALIDATED = "ceiling_validated"
CAL_DEFERRED = "deferred_calibration"
CAL_NOT_APPLICABLE = "not_applicable"
CAL_UNMEASURABLE = "unmeasurable"
CALIBRATION_STATUSES = (
    CAL_DISCRIMINATES, CAL_CEILING_VALIDATED, CAL_DEFERRED,
    CAL_NOT_APPLICABLE, CAL_UNMEASURABLE,
)


def is_usable(status: str) -> bool:
    """The single ``usable`` predicate (§3.3): refinement, freeze and Phase B."""
    return status in (CAL_DISCRIMINATES, CAL_CEILING_VALIDATED)


def is_deferred(status: str) -> bool:
    return status == CAL_DEFERRED


# Phase-B statuses (§3.3, §5.6.4)
ST_NOT_APPLICABLE = "not_applicable"
ST_UNAVAILABLE = "unavailable"
ST_OBSERVED = "observed"
ST_UNRESOLVED = "unresolved"
ST_NOT_COMPARABLE = "not_comparable"   # RF detail check forfeited by a different_outcome verdict
PHASE_B_STATUSES = (ST_NOT_APPLICABLE, ST_UNAVAILABLE, ST_OBSERVED, ST_UNRESOLVED, ST_NOT_COMPARABLE)

# check levels (§5.6): semantics first, then dynamics, then appearance
LEVEL_SEMANTIC = "semantic"
LEVEL_DYNAMICS = "dynamics"
LEVEL_APPEARANCE = "appearance"
LEVELS = (LEVEL_SEMANTIC, LEVEL_DYNAMICS, LEVEL_APPEARANCE)

# semantic verdicts (§5.6.1)
SEM_SAME_EVENT = "same_event"
SEM_DIFFERENT_OUTCOME = "different_outcome"
SEM_UNDECIDABLE = "undecidable"
SEMANTIC_VERDICTS = (SEM_SAME_EVENT, SEM_DIFFERENT_OUTCOME, SEM_UNDECIDABLE)

# tempo estimate statuses (§5.6.2)
TEMPO_ESTIMATED = "estimated"
TEMPO_OUT_OF_RANGE = "out_of_range"
TEMPO_NONE = "none"

# instance matching outcomes (§5.2)
MATCH_MATCHED = "matched"
MATCH_UNMATCHED_GEN = "unmatched_gen"
MATCH_UNMATCHED_ORIG = "unmatched_orig"
MATCH_AMBIGUOUS = "ambiguous"
MATCH_LABEL_LEVEL = "label_level"
MATCH_NONE = "none"                    # matching not required by the check's scope
MATCH_NOT_PERFORMED = "not_performed"  # required, but no tracker evidence to perform it (§3.3)

# skill modes (§3.3 evidence table)
SKILL_MODE_AGREEMENT = "agreement"          # RF, axis I
SKILL_MODE_CANDIDATE = "candidate_verdict"  # PP, axis G
SKILL_MODE_FOR_CONSTRUCT = {RF: SKILL_MODE_AGREEMENT, PP: SKILL_MODE_CANDIDATE}

# verdict thresholds on the (anchored or raw) score
VERDICT_PASS_T = 0.66
VERDICT_PARTIAL_T = 0.33

# feedback item types (§3.2)
FEEDBACK_TYPES_PHASE_A = (
    "missing_phenomenon", "window_shift", "object_fix", "collapsed_span",
    "unavailable_on_original", "weight_evidence",
)
FEEDBACK_TYPES_PHASE_B = ("contested_result",)
FEEDBACK_TYPES_PHASE_C = (
    "missing_phenomenon", "window_shift", "object_fix", "contested_result",
    "candidate_observation",
)
FEEDBACK_TYPES = tuple(sorted(set(
    FEEDBACK_TYPES_PHASE_A + FEEDBACK_TYPES_PHASE_B + FEEDBACK_TYPES_PHASE_C
)))
SCOPES = ("instance", "instance_pair", "label", "label_pair", "set", "global")
SIDES = ("both", "candidate", "seam")
TEMPORAL_SUPPORTS = ("window", "window_with_context", "whole_clip")
# frame = strict fps-ratio pairs; warp / event / dtw = tempo-warped pairs when a warp exists (§5.6.3);
# set = whole-future set comparison (tempo-free)
ALIGNMENT_POLICIES = ("frame", "event", "dtw", "warp", "set")
WARPABLE_POLICIES = ("warp", "event", "dtw")
CHANGES = ("kept", "added", "dropped", "reweighted", "rewindowed", "rescoped")


# --------------------------------------------------------------------------
# Hash helpers
# --------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str,
                      ensure_ascii=False)


def sha256_of(obj: Any, n: Optional[int] = None) -> str:
    digest = hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
    return digest[:n] if n else digest


def _from(cls, data: Any):
    """Build ``cls`` from a dict, ignoring unknown keys (forward-compatible)."""
    if data is None:
        return None
    if isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__}.from_dict expects a dict, got {type(data).__name__}")
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def _dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    return obj


# --------------------------------------------------------------------------
# Agenda
# --------------------------------------------------------------------------


@dataclass
class Window:
    """Scored window in seconds relative to the PNR on the original clock (§3.1)."""

    start_s: Optional[float] = 0.0
    end_s: Optional[float] = None       # None = to the end of the compared window
    ref: str = "pnr"
    full: bool = False                  # whole compared clip (whole_clip metrics)
    seam: bool = False                  # the PNR seam only (J boundary metrics)
    clipped: bool = False               # set by the parser when clipped to the compared window

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "Window":
        if d is None:
            return cls()
        w = _from(cls, d)
        if w.full or w.seam:
            w.start_s = None if w.full else w.start_s
        return w

    def key(self) -> Tuple[Any, ...]:
        return (self.full, self.seam, self.start_s, self.end_s, self.ref)


@dataclass
class Phenomenon:
    id: str
    type: str
    construct: str
    subjects: List[str] = field(default_factory=list)
    onset_s: float = 0.0
    duration_s: Optional[float] = None
    weight: float = 0.0                 # Planner weight within construct (or fixed relative weight)
    essential: bool = False
    fixed: bool = False
    effective_weight: Optional[float] = None   # W_p after fixed-mass reservation (set at freeze)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "Phenomenon":
        p = _from(cls, d)
        p.construct = norm_construct(p.construct) or p.construct
        return p


@dataclass
class Check:
    id: str
    phenomenon: str
    construct: str
    kind: str = "metric"                # metric | skill
    axis: str = ""
    metric: str = ""
    skill: str = ""
    skill_mode: str = ""                # agreement | candidate_verdict (skills only)
    scope: str = "global"
    objects: List[List[str]] = field(default_factory=list)   # instance ids or labels
    params: Dict[str, Any] = field(default_factory=dict)
    window: Window = field(default_factory=Window)
    temporal_support: str = "window"
    context_before_s: float = 0.0
    context_after_s: float = 0.0
    min_samples: int = 1
    alignment_policy: str = "frame"
    level: str = LEVEL_DYNAMICS         # semantic | dynamics | appearance (authoritative from the manifest, §5.6)
    tools: List[str] = field(default_factory=list)          # cache names
    sides: str = "both"
    calibration: str = "anchored"       # anchored | deferred
    dependency_group: str = ""
    group_weight: float = 1.0
    member_weight: float = 1.0
    rationale: str = ""
    fixed: bool = False
    presence_check: bool = False
    requires_actor: bool = False        # §5a.2: scored only when the actor is resolved AND matched
    change: str = ""
    change_reason: str = ""
    role: str = "primary"               # primary | fallback (§5.8: mass 0 unless the ++ inquiry promotes it)
    fallback_for: str = ""              # fallback: the primary check id it may stand in for

    # -- derived ---------------------------------------------------------
    @property
    def name(self) -> str:
        return self.metric if self.kind == "metric" else self.skill

    @property
    def weight_in_phenomenon(self) -> float:
        """Effective check weight inside its phenomenon: v_i = u_g · m_i (§5.3)."""
        return float(self.group_weight) * float(self.member_weight)

    @property
    def requires_instance_match(self) -> bool:
        """Cross-video instance matching is required only for instance-scoped RF checks."""
        return self.construct == RF and self.scope in ("instance", "instance_pair")

    @property
    def is_semantic(self) -> bool:
        return self.level == LEVEL_SEMANTIC

    @property
    def is_fallback(self) -> bool:
        return self.role == "fallback"

    @property
    def gated_by_semantics(self) -> bool:
        """RF checks below the semantic level are executed only under the semantic gate (§5.6.4)."""
        return self.construct == RF and self.level != LEVEL_SEMANTIC

    @property
    def warpable(self) -> bool:
        """Runs under the tempo warp when one exists (never semantic checks, never PP/VQ)."""
        return self.gated_by_semantics and self.alignment_policy in WARPABLE_POLICIES

    def spec_dict(self) -> Dict[str, Any]:
        """Execution-relevant fields (weights excluded: a re-weight needs no re-execution)."""
        return {
            "kind": self.kind, "axis": self.axis, "metric": self.metric,
            "skill": self.skill, "skill_mode": self.skill_mode, "scope": self.scope,
            "objects": self.objects, "params": self.params, "window": self.window.to_dict(),
            "temporal_support": self.temporal_support,
            "context_before_s": self.context_before_s, "context_after_s": self.context_after_s,
            "min_samples": self.min_samples, "alignment_policy": self.alignment_policy,
            "level": self.level, "requires_actor": self.requires_actor,
            "sides": self.sides, "calibration": self.calibration, "construct": self.construct,
        }

    @property
    def hash(self) -> str:
        return sha256_of(self.spec_dict(), 16)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hash"] = self.hash
        return d

    @classmethod
    def from_dict(cls, d: Any) -> "Check":
        d = dict(d)
        d.pop("hash", None)
        window = d.pop("window", None)
        c = _from(cls, d)
        c.window = Window.from_dict(window)
        c.construct = norm_construct(c.construct) or c.construct
        c.objects = [list(o) if isinstance(o, (list, tuple)) else [o] for o in (c.objects or [])]
        return c


@dataclass
class EvaluationAgenda:
    segment: str
    revision: int = 0
    based_on: Optional[str] = None
    frozen: bool = False
    comparison_mode: str = "future_only"
    focus: Dict[str, Any] = field(default_factory=dict)
    phenomena: List[Phenomenon] = field(default_factory=list)
    checks: List[Check] = field(default_factory=list)
    planner_confidence: float = 0.0
    warnings: List[str] = field(default_factory=list)
    valid: bool = True                   # False when weights / structure were rejected
    evaluator_version: str = ""
    agenda_sha256: str = ""

    # -- navigation ------------------------------------------------------
    def phenomenon_by_id(self, pid: str) -> Optional[Phenomenon]:
        for p in self.phenomena:
            if p.id == pid:
                return p
        return None

    def check_by_id(self, cid: str) -> Optional[Check]:
        for c in self.checks:
            if c.id == cid:
                return c
        return None

    def checks_of(self, pid: str) -> List[Check]:
        return [c for c in self.checks if c.phenomenon == pid]

    def phenomena_of(self, construct: str, fixed: Optional[bool] = None) -> List[Phenomenon]:
        return [p for p in self.phenomena
                if p.construct == construct and (fixed is None or p.fixed == fixed)]

    @property
    def n_valid(self) -> int:
        """Number of non-fixed checks that survived validation (0 if the agenda was rejected)."""
        if not self.valid:
            return 0
        return sum(1 for c in self.checks if not c.fixed)

    def compute_sha(self) -> str:
        payload = {
            "segment": self.segment, "revision": self.revision,
            "comparison_mode": self.comparison_mode,
            "phenomena": [p.to_dict() for p in self.phenomena],
            "checks": [c.to_dict() for c in self.checks],
        }
        return sha256_of(payload)

    def substantially_equal(self, other: "EvaluationAgenda", weight_tol: float = 0.05) -> bool:
        """Same check set, and phenomenon AND check weights within an L1 tolerance (§3.3)."""
        if {c.hash for c in self.checks} != {c.hash for c in other.checks}:
            return False
        mine = {p.id: p.weight for p in self.phenomena}
        theirs = {p.id: p.weight for p in other.phenomena}
        if set(mine) != set(theirs):
            return False
        if sum(abs(mine[k] - theirs[k]) for k in mine) >= weight_tol:
            return False
        my_v = {c.hash: c.weight_in_phenomenon for c in self.checks}
        their_v = {c.hash: c.weight_in_phenomenon for c in other.checks}
        return sum(abs(my_v[h] - their_v[h]) for h in my_v) < weight_tol

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "segment": self.segment, "revision": self.revision, "based_on": self.based_on,
            "frozen": self.frozen, "comparison_mode": self.comparison_mode,
            "focus": self.focus,
            "phenomena": [p.to_dict() for p in self.phenomena],
            "checks": [c.to_dict() for c in self.checks],
            "planner_confidence": self.planner_confidence,
            "warnings": list(self.warnings), "valid": self.valid,
            "evaluator_version": self.evaluator_version,
            "agenda_sha256": self.agenda_sha256,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvaluationAgenda":
        d = dict(d)
        d.pop("schema_version", None)
        phenomena = [Phenomenon.from_dict(p) for p in d.pop("phenomena", []) or []]
        checks = [Check.from_dict(c) for c in d.pop("checks", []) or []]
        a = _from(cls, d)
        a.phenomena, a.checks = phenomena, checks
        return a


# --------------------------------------------------------------------------
# Calibration (Phase A) and freeze
# --------------------------------------------------------------------------


@dataclass
class CalibrationRecord:
    check_id: str
    check_hash: str
    status: str
    reason: str = ""
    ceiling: Optional[float] = None
    floors: Dict[str, Optional[float]] = field(default_factory=dict)
    selected_floor: Optional[str] = None
    floor_value: Optional[float] = None
    span: Optional[float] = None
    samples_ok: bool = True
    match_outcome: str = MATCH_NONE
    floor_responses: Dict[str, Optional[float]] = field(default_factory=dict)
    floor_reasons: Dict[str, str] = field(default_factory=dict)     # floors whose evidence failed the eligibility gate
    deferred_policy: Dict[str, Any] = field(default_factory=dict)
    provisional: bool = False

    @property
    def deferred(self) -> bool:
        return is_deferred(self.status)

    @property
    def usable(self) -> bool:
        return is_usable(self.status)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "CalibrationRecord":
        return _from(cls, d)


@dataclass
class ConstructMasses:
    construct: str
    fixed_mass: float = 0.0
    planned: float = 0.0
    not_applicable: float = 0.0
    unmeasurable: float = 0.0
    essential_unmeasurable: bool = False
    provisional: bool = False
    floors_missing: bool = False
    absent: bool = False             # no phenomenon at all in the construct

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "ConstructMasses":
        return _from(cls, d)


@dataclass
class FrozenAgenda:
    agenda: EvaluationAgenda
    calibration: Dict[str, CalibrationRecord] = field(default_factory=dict)   # by check id
    evaluator_version: str = ""
    agenda_sha256: str = ""
    scored_check_ids: List[str] = field(default_factory=list)
    masses: Dict[str, ConstructMasses] = field(default_factory=dict)
    failed: bool = False
    reason: str = ""
    # inputs the agenda was built from (validated before reuse, §6.1 / review finding 9)
    fingerprints: Dict[str, Any] = field(default_factory=dict)
    # what the agenda can score: has_ca, comparison_mode, planning_mode, evaluator_version
    capabilities: Dict[str, Any] = field(default_factory=dict)

    def scored_checks(self) -> List[Check]:
        ids = set(self.scored_check_ids)
        return [c for c in self.agenda.checks if c.id in ids]

    def record(self, check: Check) -> Optional[CalibrationRecord]:
        return self.calibration.get(check.id)

    @classmethod
    def failed_for(cls, segment: str, reason: str, evaluator_version: str = "") -> "FrozenAgenda":
        return cls(agenda=EvaluationAgenda(segment=segment, valid=False),
                   evaluator_version=evaluator_version, failed=True, reason=reason)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "agenda": self.agenda.to_dict(),
            "calibration": {k: v.to_dict() for k, v in self.calibration.items()},
            "evaluator_version": self.evaluator_version,
            "agenda_sha256": self.agenda_sha256,
            "scored_check_ids": list(self.scored_check_ids),
            "masses": {k: v.to_dict() for k, v in self.masses.items()},
            "failed": self.failed, "reason": self.reason,
            "fingerprints": dict(self.fingerprints), "capabilities": dict(self.capabilities),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FrozenAgenda":
        return cls(
            agenda=EvaluationAgenda.from_dict(d["agenda"]),
            calibration={k: CalibrationRecord.from_dict(v) for k, v in (d.get("calibration") or {}).items()},
            evaluator_version=d.get("evaluator_version", ""),
            agenda_sha256=d.get("agenda_sha256", ""),
            scored_check_ids=list(d.get("scored_check_ids", [])),
            masses={k: ConstructMasses.from_dict(v) for k, v in (d.get("masses") or {}).items()},
            failed=bool(d.get("failed", False)), reason=d.get("reason", ""),
            fingerprints=dict(d.get("fingerprints") or {}), capabilities=dict(d.get("capabilities") or {}),
        )


# --------------------------------------------------------------------------
# Phase B — deterministic result and VLM finding (kept separate, §6.2)
# --------------------------------------------------------------------------


@dataclass
class CheckResult:
    check_id: str
    check_hash: str = ""
    value: Optional[float] = None          # raw metric value / skill value
    anchored: Optional[float] = None       # after floor/ceiling renormalisation
    floor: Optional[float] = None
    ceiling: Optional[float] = None
    status: str = ST_UNAVAILABLE
    reason: str = ""
    verdict: str = ""                      # pass | partial | fail | ""
    timing_error_s: Optional[float] = None
    order_reversed: Optional[bool] = None
    tempo_gap: Optional[float] = None
    samples: int = 0
    samples_source: str = ""               # metric field the usable-sample count came from
    match_outcome: str = MATCH_NONE
    scope_level: str = ""                  # instance | label | global — how the scope was actually enforced
    provisional: bool = False
    raw: bool = False                      # diagnostic / uncalibrated raw value (never a benchmark number)
    sides_present: Dict[str, bool] = field(default_factory=dict)
    detail: Dict[str, Any] = field(default_factory=dict)
    evidence_eids: List[str] = field(default_factory=list)
    adjudicated: bool = False
    # §5.6: level-ordered execution under the semantic gate and the tempo warp
    level: str = ""                        # semantic | dynamics | appearance
    warped: bool = False                   # executed under the tempo warp (pairs are warp-matched)
    tempo_ratio: Optional[float] = None    # the warp's ratio this result was computed under
    semantic_undecided: bool = False       # detail check executed while the verdict was undecidable

    @property
    def score(self) -> Optional[float]:
        """The value that enters the score: anchored, or raw when provisional / diagnostic."""
        if self.anchored is not None:
            return self.anchored
        if (self.provisional or self.raw) and self.value is not None:
            return self.value
        return None

    @classmethod
    def unavailable(cls, check: Check, reason: str) -> "CheckResult":
        return cls(check_id=check.id, check_hash=check.hash, status=ST_UNAVAILABLE, reason=reason)

    @classmethod
    def unresolved(cls, check: Check, reason: str, **kw: Any) -> "CheckResult":
        return cls(check_id=check.id, check_hash=check.hash, status=ST_UNRESOLVED, reason=reason, **kw)

    @classmethod
    def not_comparable(cls, check: Check, reason: str = SEM_DIFFERENT_OUTCOME) -> "CheckResult":
        """Forfeited, not missing (§5.6.4): counts as 0 in both bounds."""
        return cls(check_id=check.id, check_hash=check.hash, status=ST_NOT_COMPARABLE, reason=reason,
                   level=check.level)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["score"] = self.score
        return d

    @classmethod
    def from_dict(cls, d: Any) -> "CheckResult":
        d = dict(d)
        d.pop("score", None)
        return _from(cls, d)


@dataclass
class Observation:
    """Stage-1 blind observation (§3.2), stored after A/B was mapped back."""

    check_id: str
    display_order: str = ""                      # gen_left | orig_left
    sides: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # orig / gen -> {summary, cites}
    instance_match: str = ""
    confidence_stage1: Optional[float] = None
    outcome: str = ""                            # semantic checks: same | different | stalled | unclear (§5.6.5)
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "Observation":
        return _from(cls, d)


@dataclass
class FeedbackItem:
    id: str
    type: str
    scope: str = "task"                          # task | candidate
    claim: str = ""
    evidence: List[str] = field(default_factory=list)
    suggest: Dict[str, Any] = field(default_factory=dict)
    severity: float = 0.0
    check_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "FeedbackItem":
        return _from(cls, d)


@dataclass
class CheckFinding:
    """VLM-authored, advisory. Carries no score (§3.2, §6.2)."""

    check_id: str
    display_order: str = ""
    observation: Optional[Observation] = None
    reconciliation: Dict[str, Any] = field(default_factory=dict)   # agreement, mechanism, note
    verdict_reading: str = ""
    confidence_stage2: Optional[float] = None
    feedback: List[FeedbackItem] = field(default_factory=list)
    raw: str = ""

    @property
    def contested(self) -> bool:
        return self.reconciliation.get("agreement") == "disagree"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id, "display_order": self.display_order,
            "observation": self.observation.to_dict() if self.observation else None,
            "reconciliation": dict(self.reconciliation),
            "verdict_reading": self.verdict_reading,
            "confidence_stage2": self.confidence_stage2,
            "feedback": [f.to_dict() for f in self.feedback],
            "raw": self.raw,
        }

    @classmethod
    def from_dict(cls, d: Any) -> "CheckFinding":
        d = dict(d)
        obs = d.pop("observation", None)
        fb = d.pop("feedback", []) or []
        f = _from(cls, d)
        f.observation = Observation.from_dict(obs) if obs else None
        f.feedback = [FeedbackItem.from_dict(x) for x in fb]
        return f


# --------------------------------------------------------------------------
# Scores and reports (§5.3, §7)
# --------------------------------------------------------------------------


@dataclass
class ConstructScore:
    construct: str
    planned: float = 0.0
    S: float = 0.0
    U: float = 0.0
    V: float = 0.0
    N: float = 0.0                          # not-comparable mass (§5.6.4): 0 in both bounds, covered
    lower: Optional[float] = None
    upper: Optional[float] = None
    coverage: Optional[float] = None
    unresolved_mass: float = 0.0
    unavailable_mass: float = 0.0
    not_comparable_mass: float = 0.0
    not_applicable_mass: float = 0.0
    unmeasurable_mass: float = 0.0
    levels: Dict[str, Any] = field(default_factory=dict)   # per-level roll-ups (RF): semantic / dynamics / appearance
    essential_unmeasurable: bool = False
    pass_blocked: bool = False
    no_evidence: bool = False
    provisional: bool = False
    floors_missing: bool = False
    absent: bool = False
    presence_untested: List[str] = field(default_factory=list)

    @property
    def interval(self) -> Optional[Tuple[float, float]]:
        if self.lower is None or self.upper is None:
            return None
        return (self.lower, self.upper)

    @property
    def width(self) -> Optional[float]:
        iv = self.interval
        return None if iv is None else iv[1] - iv[0]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["interval"] = list(self.interval) if self.interval else None
        return d

    @classmethod
    def from_dict(cls, d: Any) -> "ConstructScore":
        d = dict(d)
        d.pop("interval", None)
        return _from(cls, d)


@dataclass
class AgenticReport:
    segment: str
    gen_video_id: str
    evaluator_version: str = ""
    agenda_sha256: str = ""
    anchors_sha256: Optional[str] = None
    adjudications_sha256: Optional[str] = None
    ca_calibration_sha: Optional[str] = None
    comparison_mode: str = "future_only"
    alignment: Dict[str, Any] = field(default_factory=dict)
    checks: List[Dict[str, Any]] = field(default_factory=list)
    phenomena: Dict[str, Any] = field(default_factory=dict)
    groups: Dict[str, Any] = field(default_factory=dict)
    constructs: Dict[str, ConstructScore] = field(default_factory=dict)
    verifier_confidence_stage1_mean: Optional[float] = None
    contested_count: int = 0
    outcome_conflicts: int = 0              # Verifier's blind outcome reading contradicts the code verdict (advisory)
    adjudicated_count: int = 0
    budget_used: Dict[str, Any] = field(default_factory=dict)
    mode: str = "benchmark"
    cell: str = ""                          # experimental cell: setting | generator | method
    generator: str = ""
    replicate: str = ""                     # e.g. gen_0 / gen_1 — several generations of one cell on one segment
    visual_evidence: bool = False           # did the Verifier receive frames (review finding 6)
    semantic: Dict[str, Any] = field(default_factory=dict)   # SemanticVerdict.to_dict() (§5.6.1)
    tempo: Dict[str, Any] = field(default_factory=dict)      # TempoEstimate.to_dict() (§5.6.2)
    # -- r4.0 reliability layer (§5a) ------------------------------------------------------
    timeline: Dict[str, Any] = field(default_factory=dict)   # TimelinePair.to_dict(): the clip both sides were really scored over
    actor: Dict[str, Any] = field(default_factory=dict)      # frozen ActorSpec digest + this candidate's ActorMatch
    outcome: Dict[str, Any] = field(default_factory=dict)    # OutcomeReport.to_dict() — descriptive, never a score
    inquiry: Dict[str, Any] = field(default_factory=dict)    # InquiryRecord.to_dict() (§5.8, ++ variant)
    variants: Dict[str, Any] = field(default_factory=dict)   # "pp": constructs / levels / semantic of the ++ variant
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["constructs"] = {k: v.to_dict() for k, v in self.constructs.items()}
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgenticReport":
        d = dict(d)
        cons = d.pop("constructs", {}) or {}
        r = _from(cls, d)
        r.constructs = {k: ConstructScore.from_dict(v) for k, v in cons.items()}
        return r


@dataclass
class SemanticVerdict:
    """Code-owned verdict over the level-S checks (§5.6.1). Never authored by the VLM."""

    verdict: str = SEM_UNDECIDABLE
    rules_version: str = ""
    reason: str = ""
    scores: Dict[str, Optional[float]] = field(default_factory=dict)   # check id -> score (None if not observed)
    n_observed: int = 0
    n_same: int = 0
    n_different: int = 0
    thresholds: Dict[str, float] = field(default_factory=dict)
    check_thresholds: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # per check (v2): tau_same/tau_diff/source
    gate_calibrated: bool = True            # False: the gate could not be trusted on this segment; never gates
    forced_by_tempo: bool = False           # a same_event reading overridden by an out-of-range tempo
    # §5a.6 (semantic_rules_v3): votes folded per EVIDENCE SOURCE, so correlated checks reading
    # one cache cannot count as independent confirmation
    source_votes: Dict[str, str] = field(default_factory=dict)      # evidence source -> same | different | none
    n_sources_observed: int = 0
    n_sources_same: int = 0
    n_sources_different: int = 0

    @property
    def gates(self) -> bool:
        return self.gate_calibrated and self.verdict == SEM_DIFFERENT_OUTCOME

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "SemanticVerdict":
        return _from(cls, d)


@dataclass
class TempoEstimate:
    """The candidate's tempo relative to the original (§5.6.2); deterministic from caches."""

    status: str = TEMPO_NONE                # estimated | out_of_range | none
    ratio: Optional[float] = None           # duration_gen / duration_orig over the matched span
    gap_s: Optional[float] = None           # mean |w(t) − r·t| in seconds (residual non-linearity)
    cost: Optional[float] = None            # mean path cost (1 − cosine)
    knots: List[List[float]] = field(default_factory=list)   # [[t_orig_s, t_gen_s], ...] seconds after the PNR
    anchors: List[List[float]] = field(default_factory=list)  # matched event onsets the path was forced through
    source: str = ""                        # clip_extractor | vjepa2_extractor | events
    reason: str = ""
    sha256: str = ""
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.status == TEMPO_ESTIMATED and len(self.knots) >= 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> "TempoEstimate":
        return _from(cls, d)


@dataclass
class FallbackReport:
    """Full-axes scoring for a segment whose Phase A failed (§6.4). Never mixed with agentic scores."""

    segment: str
    gen_video_id: str
    evaluator_version: str = ""
    reason: str = ""
    baseline: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    fallback: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticReport:
    segment: str
    gen_video_id: str
    agenda_sha256: str = ""
    feedback: List[Dict[str, Any]] = field(default_factory=list)
    checks: List[Dict[str, Any]] = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)
    findings: Dict[str, Any] = field(default_factory=dict)
    proposals: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    mode: str = "diagnostic"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
