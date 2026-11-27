"""
Scores — code only, bounds first (§8).

Every score is a triple ``(conservative, point, optimistic)`` plus ``coverage``.  ``point`` is
computed over ``observed`` entries only and is a DIAGNOSTIC printed beside the headline.  The
**headline is the conservative endpoint**: the lower bound of a higher-is-better score, the upper
bound of a lower-is-better one.  A comparison between two models is made on their headlines and
abstains when the intervals overlap.

Two constructions carry the weight of §0.2 rule 2, and both were wrong before r0.3.

**Unknown mass comes from the TIMELINE, never from the records.**  A cache that was deleted
produced no records to mark ``unobservable``; counting unknown mass from records would therefore
make deleting evidence look like clean footage.  Here the exposure is a fixed set of
(entity, frame) cells whose weights are frozen in Phase 0, and ``frame_status`` alone decides the
observed / unknown split.  ``E_total`` does not move when a cache goes missing — only the split
does — which is exactly what makes the monotonicity invariant hold.

**Rates are bounded by construction.**  A cell contributes at most ONCE, with the largest severity
multiplier touching it, every multiplier is <= 1, and pending mass is only placed on processed
cells that carry no confirmed mass.  Hence ``M_c + U_c <= E_observed`` and every rate lies in
[0, 1] — asserted on random fixtures with overlapping defects at maximum severity.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evaluation.agentic_pro.records import (
    DOWN, ENTRY_HALLUCINATED, ENTRY_MATCHED, ENTRY_MISSING, ENTRY_SUBSTITUTED,
    ENTRY_UNOBSERVABLE, IMPACT_EVENT, OBSERVED, UP, AnomalyAnnotation, Bounds, DiffEntry,
    PlausibilityVerdict, combine_weighted,
)
from evaluation.agentic_pro.records import (
    VERDICT_IMPLAUSIBLE, VERDICT_NOT_APPLICABLE, VERDICT_PLAUSIBLE, VERDICT_UNDETERMINED,
)
from evaluation.agentic_pro.taxonomy import CATEGORIES
from evaluation.scoring.timeline import STATUS_PROCESSED

logger = logging.getLogger(__name__)

SCORES_VERSION = "agentic_pro_scores_v1"


# ------------------------------------------------------------------------------------------
# §8.1 Exposure
# ------------------------------------------------------------------------------------------


@dataclass
class Exposure:
    """The evaluation exposure of one region: (entity, sampled frame) CELLS, fixed before
    anything is annotated.

    ``entity_weight`` is frozen in Phase 0 (area^¼ fraction, as axis M), so ``E_total`` is a
    property of the region and the entity set — not of which caches happened to be readable.
    ``processed`` is the per-cell timeline status, and it alone decides the observed / unknown
    split.  Deleting a cache therefore raises ``E_unknown`` and lowers ``E_observed`` by exactly
    the same amount, and no score can improve as a result.
    """

    frames: List[int] = field(default_factory=list)
    entity_weight: Dict[str, float] = field(default_factory=dict)
    processed: Dict[Tuple[str, int], bool] = field(default_factory=dict)
    #: LOCAL track id (this video's) -> CANONICAL identity (the key `entity_weight` uses).
    #:
    #: The exposure universe is frozen on the original, so its keys are the original's identities.
    #: A generated video's tracker names the same cup something else, and looking an annotation's
    #: own id up in that map found nothing — every generated annotation landed on zero cells and
    #: its category's mass silently became 0, which reads as a clean generation.
    alias: Dict[str, str] = field(default_factory=dict)
    #: frozen identities this video does NOT hold: their cells are unobservable here, so they
    #: widen the upper bound instead of disappearing from the denominator
    unmatched: Set[str] = field(default_factory=set)
    #: identities this video holds that the frozen universe does not (a generated hallucination).
    #:
    #: Their weights live HERE and not in ``entity_weight``, because ``entity_weight`` is the
    #: DENOMINATOR and the denominator is frozen (§8.1: "fixed for the region, both sides").
    #: r0.5 added them to it so a hallucinated object's defect would not be free, and thereby made
    #: `E_total` candidate-dependent in the worst direction: adding one clean invented track HALVED
    #: an unchanged defect's rate, so a generation could dilute its own penalties by inventing
    #: objects.  They are scored on their own row instead (``rate_additional``).
    additional: Set[str] = field(default_factory=set)
    additional_weight: Dict[str, float] = field(default_factory=dict)

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def build(cls, frames: Sequence[int], entity_weight: Dict[str, float],
              status_of: Optional[Any] = None, alias: Optional[Dict[str, str]] = None,
              unmatched: Optional[Set[str]] = None,
              additional: Optional[Set[str]] = None,
              additional_weight: Optional[Dict[str, float]] = None) -> "Exposure":
        """``status_of(entity, frame) -> bool`` says whether the cell was processed.

        ``alias`` maps this video's local track ids onto the canonical identities the frozen
        weights are keyed by; an identity in ``unmatched`` is not present in this video at all and
        every one of its cells is unobservable here; identities in ``additional`` are this video's
        own and are weighted OUTSIDE the denominator.
        """
        exp = cls(list(frames), dict(entity_weight), alias=dict(alias or {}),
                  unmatched=set(unmatched or ()), additional=set(additional or ()),
                  additional_weight=dict(additional_weight or {}))
        for e in list(exp.entity_weight) + list(exp.additional_weight):
            absent = e in exp.unmatched
            for f in exp.frames:
                ok = False if absent else (True if status_of is None else bool(status_of(e, int(f))))
                exp.processed[(e, int(f))] = ok
        return exp

    def canonical(self, entity_id: str) -> str:
        """This video's name for an entity -> the identity the exposure is keyed by."""
        return self.alias.get(entity_id, entity_id)

    def w(self, entity: str) -> float:
        """The weight of one identity — frozen first, then this video's own additions."""
        if entity in self.entity_weight:
            return max(0.0, float(self.entity_weight[entity]))
        return max(0.0, float(self.additional_weight.get(entity, 0.0)))

    def is_additional(self, entity: str) -> bool:
        return entity in self.additional_weight

    @property
    def E_total(self) -> float:
        """The DENOMINATOR: the frozen universe only, so it cannot move with the candidate."""
        return sum(float(w) for w in self.entity_weight.values()) * len(self.frames)

    @property
    def E_observed(self) -> float:
        return sum(self.w(e) for (e, _f), ok in self.processed.items()
                   if ok and e in self.entity_weight)

    @property
    def E_unknown(self) -> float:
        return max(0.0, self.E_total - self.E_observed)

    @property
    def coverage(self) -> float:
        total = self.E_total
        return (self.E_observed / total) if total > 0 else 0.0

    def cells_of(self, annotation: AnomalyAnnotation) -> Set[Tuple[str, int]]:
        """The cells an annotation covers: its entities x its span, clipped to the exposure.

        Each entity is resolved to its CANONICAL identity first — by participant id when it is a
        frozen participant, otherwise through this video's alias map.  Looking up a local track id
        in a universe frozen on another video finds nothing, and an annotation that lands on no
        cell contributes no mass however severe it is.
        """
        span = set(annotation.span.frames())
        out: Set[Tuple[str, int]] = set()
        for e in annotation.entities:
            key = self._entity_key(e)
            if key is None:
                continue
            out.update((key, f) for f in self.frames if f in span)
        return out

    def _entity_key(self, entity: Any) -> Optional[str]:
        # a frozen participant carries its pid on both sides and needs no alias
        pid = getattr(entity, "participant", "")
        if pid and pid in self.entity_weight:
            return pid
        for candidate in (self.canonical(getattr(entity, "id", "") or ""),
                          getattr(entity, "id", ""), getattr(entity, "key", lambda: "")()):
            if candidate and (candidate in self.entity_weight or candidate in self.additional_weight):
                return candidate
        return None

    @property
    def n_unresolved_entities(self) -> int:
        """Entities an annotation named that the exposure could not place — reported, because a
        non-zero count means mass is being dropped and the reader should know."""
        return len(self.additional)

    def to_dict(self) -> Dict[str, Any]:
        return {"n_frames": len(self.frames), "n_entities": len(self.entity_weight),
                "E_total": round(self.E_total, 6), "E_observed": round(self.E_observed, 6),
                "E_unknown": round(self.E_unknown, 6), "coverage": round(self.coverage, 4),
                "n_unmatched": len(self.unmatched), "n_additional": len(self.additional),
                "additional_mass_excluded_from_denominator": round(
                    sum(self.additional_weight.values()) * len(self.frames), 6)}


def category_channels(category: str) -> Tuple[str, ...]:
    """Every cache the rules that can propose ``category`` need in order to look at all.

    Anomaly coverage has to be CATEGORY-SPECIFIC.  A single exposure keyed on ``object_tracker``
    left the C4 and C7 rates looking fully observed after the contact or depth cache had gone
    missing — the rules that decide those categories could not look, and nothing in the
    denominator said so.
    """
    from evaluation.agentic_pro.anomaly_rules import RULES
    out: Set[str] = set()
    for rule in RULES:
        if rule.category == category:
            out.update(rule.requires)
    return tuple(sorted(out))


def build_exposures(view: Any, frames: Sequence[int], entity_weight: Dict[str, float],
                    alias: Optional[Dict[str, str]] = None,
                    unmatched: Optional[Set[str]] = None,
                    additional: Optional[Set[str]] = None,
                    additional_weight: Optional[Dict[str, float]] = None
                    ) -> Dict[str, "Exposure"]:
    """One :class:`Exposure` per category, sharing FROZEN entity weights (§8.1).

    The weights come from Phase 0 and are the same object on both sides, so ``E_total`` is a
    property of the region and the frozen entity set — never of the candidate's own tracker.  Only
    the observed/unknown split differs between categories and between videos.
    """
    # a cache the timeline cannot KEY (its payload is not a frame-indexed map, as `vitpose_poses`
    # and `motion_estimator` are not) has no per-frame extent. Zeroing the category on that basis
    # would make it permanently unobservable however good the caches are, so the fallback is the
    # only signal that remains: is the cache there at all? The rule layer still reports the
    # uncertainty per instance through its own `requires`.
    keyed = {t: bool(getattr(view.timeline, "tools", {}).get(t)
                     and getattr(view.timeline, "tools", {})[t].frames) for t in set(
        c for cat in CATEGORIES for c in category_channels(cat)) | {"contact_detector",
                                                                    "spatial_relation"}}

    out: Dict[str, Exposure] = {}
    for category in CATEGORIES:
        tools = category_channels(category)
        if not tools:
            # C5 is raised by the L4 pre-checks over L3 links, which read contact and relations
            tools = ("contact_detector", "spatial_relation")

        def _status(_entity: str, frame: int, _tools: Tuple[str, ...] = tools) -> bool:
            for t in _tools:
                if keyed.get(t):
                    if not view.processed(t, int(frame)):
                        return False
                elif not view.has(t):
                    return False
            return True

        out[category] = Exposure.build(frames, entity_weight, status_of=_status, alias=alias,
                                       unmatched=unmatched, additional=additional,
                                       additional_weight=additional_weight)
    return out


def mass(exposure: Exposure, annotations: Sequence[AnomalyAnnotation], category: str,
         w_extent: Dict[Any, float], w_impact: Dict[str, float],
         *, pending: bool = False, exclude: Optional[Set[Tuple[str, int]]] = None,
         scope: str = "frozen") -> Tuple[float, Set[Tuple[str, int]]]:
    """``(M_c, cells)`` — or ``(U_c, cells)`` with ``pending=True``.

    A cell touched by several confirmed annotations of the category contributes ONCE, with the
    largest ``w_extent x w_impact`` among them.  Without that cap a cup that hovers and flickers
    in one second would contribute twice for one second of footage, and a rate could exceed 1.
    """
    exclude = exclude or set()
    best: Dict[Tuple[str, int], float] = {}
    for a in annotations:
        if a.category != category:
            continue
        if pending:
            if not a.counts_in_unknown:
                continue
            # §8.1: pending candidates enter at their PROPOSED extent and impact `event` — the
            # most unfavourable reading of evidence that was never settled
            we = float(w_extent.get(a.extent, w_extent.get(str(a.extent), 1.0)))
            m = min(1.0, max(0.0, we) * min(1.0, float(w_impact.get(IMPACT_EVENT, 1.0))))
        else:
            if not a.counts_in_point:
                continue
            m = a.severity_multiplier(w_extent, w_impact)
        for cell in exposure.cells_of(a):
            if cell in exclude:
                continue
            if not exposure.processed.get(cell, False):
                continue                          # annotations exist only on processed cells
            extra = exposure.is_additional(cell[0])
            if (scope == "frozen") == extra:      # `frozen` skips additions and vice versa
                continue
            best[cell] = max(best.get(cell, 0.0), min(1.0, m))
    total = sum(exposure.w(e) * m for (e, _f), m in best.items())
    return total, set(best)


# ------------------------------------------------------------------------------------------
# §8.1 Per-video scores
# ------------------------------------------------------------------------------------------


def rate(exposure: Exposure, annotations: Sequence[AnomalyAnnotation], category: str,
         w_extent: Dict[Any, float], w_impact: Dict[str, float]) -> Bounds:
    """``rate_gen[c]`` / ``rate_orig[c]`` (lower is better; the headline is the UPPER bound).

    Lower bound = the point (only what was confirmed on processed cells).
    Upper bound = ``(M_c + U_c + E_unknown) / E_total``: every unknown cell may hold the anomaly.
    """
    total = exposure.E_total
    if total <= 0:
        return Bounds.not_applicable(DOWN, "empty exposure")
    m, cells = mass(exposure, annotations, category, w_extent, w_impact)
    u, _ = mass(exposure, annotations, category, w_extent, w_impact, pending=True, exclude=cells)
    point = m / total
    upper = (m + u + exposure.E_unknown) / total
    return Bounds(point, point, min(1.0, upper), exposure.coverage, DOWN)


def rate_additional(exposure: Exposure, annotations: Sequence[AnomalyAnnotation], category: str,
                    w_extent: Dict[Any, float], w_impact: Dict[str, float]) -> Bounds:
    """Defects on entities the FROZEN universe does not contain — their own row (§8.1).

    A generated video can invent objects, and a defect on an invented object must not be free.
    It must also not enter the denominator: the exposure is fixed for the region on both sides,
    and letting a candidate add to it lets the candidate dilute its own penalties.  So the mass
    is measured against the frozen ``E_total`` and reported separately, exactly as
    ``rate_provisional`` reports a detector blind spot rather than folding it into the headline.

    Whether this row enters ``anomaly_quality`` is a weighting decision for the §13 study
    (§15 q2), not something the scorer should assume.
    """
    total = exposure.E_total
    if total <= 0 or not exposure.additional_weight:
        return Bounds.not_applicable(DOWN, "no additional entities")
    m, _cells = mass(exposure, annotations, category, w_extent, w_impact, scope="additional")
    point = min(1.0, m / total)
    return Bounds(point, point, point, exposure.coverage, DOWN)


def rate_provisional(exposure: Exposure, annotations: Sequence[AnomalyAnnotation], category: str,
                     w_extent: Dict[Any, float], w_impact: Dict[str, float]) -> Bounds:
    """The same over annotations with ``identity_uncertain`` — its own row, so a detector blind
    spot is visible as such rather than silently folded into the headline (§3.4)."""
    return rate(exposure, [a for a in annotations if a.identity_uncertain], category,
                w_extent, w_impact)


def excess(gen: Bounds, orig: Bounds) -> Bounds:
    """``rate_excess[c]`` — PAIRED, and labelled so in every table (§0.3 rule 10).

    Both sides' bounds propagate: ``lower = max(0, gen_lower − orig_upper)`` and
    ``upper = max(0, gen_upper − orig_lower)``.  The headline is the upper bound, so unknown mass
    on EITHER side widens the excess rather than shrinking it.
    """
    if not gen.applicable or not orig.applicable:
        return Bounds.not_applicable(DOWN, "a side's exposure is empty")
    lower = max(0.0, gen.lower - orig.upper)
    upper = max(0.0, gen.upper - orig.lower)
    point = None if gen.point is None or orig.point is None else max(0.0, gen.point - orig.point)
    return Bounds(lower, point, upper, min(gen.coverage, orig.coverage), DOWN)


def event_breaking(annotations: Sequence[AnomalyAnnotation], n_event_scale: float = 2.0,
                   event_participants: Optional[Set[str]] = None) -> Bounds:
    """A COUNT of defects with ``impact: event``, divided by a scale and capped at 1.

    Deliberately not an exposure rate: a brief defect that breaks the event is not made small by
    being brief.  The exposure rates are where duration belongs; this is where consequence does.
    """
    confirmed = sum(1 for a in annotations if a.counts_in_point and a.impact == IMPACT_EVENT)
    pending = sum(1 for a in annotations if a.counts_in_unknown
                  and (not event_participants or (a.participants & event_participants)))
    scale = max(1e-6, float(n_event_scale))
    point = min(1.0, confirmed / scale)
    upper = min(1.0, (confirmed + pending) / scale)
    return Bounds(point, point, upper, 1.0, DOWN)


def anomaly_quality(excesses: Dict[str, Bounds], breaking: Bounds, cfg: Dict[str, Any],
                    scorable: Optional[Dict[str, bool]] = None) -> Bounds:
    """``1 − (1 − w_e)·Σ_c w_c·min(1, excess_c / rate_scale_c) − w_e·event_breaking`` (higher is better).

    The LOWER bound is built from the UPPER bound of every input and vice versa, so every widening
    of an input interval lowers the headline.  A category the bank found ``unreliable`` on this
    segment is excluded and the remaining weights renormalised, with the renormalisation reported.

    **A category with ZERO observed exposure on this video is not scorable on this video.**  The
    bank's ``measured`` / ``reliability`` verdicts say whether the ANNOTATOR can be trusted on a
    category; they say nothing about whether THIS video gave it anything to look at.  A live
    CaptainCook cell reported ``coverage: 0.0`` over scorable categories ``C1,C2,C6,C7`` while
    ``exposure_by_category`` was ``{C1: 0.0, C2: 0.0, C6: 0.83, C7: 0.83}``: two categories with no
    observed cell at all dragged the score's coverage — and with it the §13.3 tabulation gate — to
    zero while measuring nothing.  Such a category is dropped from the MEASURED set, but it is NOT
    renormalised away: its weight stays in the denominator and is carried at FULL penalty in the
    conservative bound, which is exactly what it contributed while it was (nominally) scorable.
    Excluding it can therefore never raise the headline — it only stops it from pretending the
    number was measured.
    """
    w_c = dict((cfg.get("scores") or {}).get("w_c") or {})
    scale = dict((cfg.get("scores") or {}).get("rate_scale") or {})
    w_e = float((cfg.get("scores") or {}).get("w_e", 0.3))
    eligible = set((cfg.get("scores") or {}).get("category_eligibility") or CATEGORIES)

    # the categories this score must ACCOUNT FOR: eligible, structurally applicable, and passed by
    # the bank's measured/reliability gates. They set the denominator, whether or not this video
    # turned out to give them anything to look at.
    considered = {c: float(w_c.get(c, 0.0)) for c in CATEGORIES
                  if c in eligible and c in excesses and excesses[c].applicable
                  and (scorable is None or scorable.get(c, True))}
    total_w = sum(considered.values())
    if total_w <= 0:
        return Bounds.not_applicable(UP, "no scorable category")
    # ... and of those, the ones this video actually OBSERVED
    usable = {c: w for c, w in considered.items() if excesses[c].coverage > 0.0}
    unmeasured = {c: w for c, w in considered.items() if c not in usable}
    unknown_share = sum(unmeasured.values()) / total_w
    if unmeasured:
        logger.warning("anomaly_quality: %s have no observed exposure on this video; their weight "
                       "(%.3f of the total) is carried as unknown mass, not renormalised away",
                       ",".join(sorted(unmeasured)), unknown_share)

    def _penalty(pick, unknown: float = 0.0) -> float:
        # `unknown` is the share of the weight whose excess was never observed: it enters the
        # CONSERVATIVE side at full penalty and the optimistic side at none, which is the §5.3
        # convention (unavailable mass is possible credit, never earned credit).
        s = float(unknown)
        for c, w in usable.items():
            sc = max(1e-9, float(scale.get(c, 0.05)))
            s += (w / total_w) * min(1.0, max(0.0, pick(excesses[c])) / sc)
        return s

    lower = 1.0 - (1.0 - w_e) * _penalty(lambda b: b.upper, unknown_share) - w_e * breaking.upper
    upper = 1.0 - (1.0 - w_e) * _penalty(lambda b: b.lower) - w_e * breaking.lower
    pt = None
    if all(excesses[c].point is not None for c in usable) and breaking.point is not None:
        # the point is the OBSERVED-only diagnostic, so an unobserved category contributes nothing
        # to it — and its weight still dilutes, exactly as it does in both bounds
        pt = 1.0 - (1.0 - w_e) * _penalty(lambda b: b.point or 0.0) - w_e * breaking.point
    # coverage is the observed share of everything the score had to account for, so the weight of
    # an unobserved category lowers it rather than being renormalised out of the report
    cov = min([excesses[c].coverage for c in usable] + [breaking.coverage]) * (1.0 - unknown_share)
    notes = []
    if len(considered) != len([c for c in CATEGORIES if c in eligible]):
        notes.append("renormalised over scorable categories: " + ",".join(sorted(considered)))
    if unmeasured:
        notes.append("no observed exposure on this video, carried as unknown mass: "
                     + ",".join(sorted(unmeasured)))
    return Bounds(lower, pt, upper, max(0.0, cov), UP, True, "; ".join(notes)).clamped()


def plausibility_rate(verdicts: Sequence[PlausibilityVerdict], n_unknown: float = 0.0) -> Bounds:
    """``plausible ÷ (plausible + implausible)`` (higher is better).

    ``not_applicable`` is outside EVERY denominator — a rule that does not apply is not a
    judgement.  ``N_unknown`` is the expected number of interactions in the video's unprocessed
    windows, because a window never processed produced no verdicts to count (§8.2).
    """
    p = sum(1 for v in verdicts if v.verdict == VERDICT_PLAUSIBLE)
    i = sum(1 for v in verdicts if v.verdict == VERDICT_IMPLAUSIBLE)
    u = sum(1 for v in verdicts if v.verdict == VERDICT_UNDETERMINED)
    n_unknown = max(0.0, float(n_unknown))
    decided = p + i
    if decided <= 0 and u + n_unknown <= 0:
        return Bounds.not_applicable(UP, "no interaction or link was judged")
    denom = decided + u + n_unknown
    point = (p / decided) if decided > 0 else None
    lower = p / denom if denom > 0 else 0.0
    upper = (p + u + n_unknown) / denom if denom > 0 else 1.0
    coverage = (decided / denom) if denom > 0 else 0.0
    return Bounds(lower, point, upper, coverage, UP)


# ------------------------------------------------------------------------------------------
# §8.2 Per-pair scores
# ------------------------------------------------------------------------------------------


@dataclass
class Counts:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0

    @property
    def total(self) -> float:
        return self.tp + self.fp + self.fn

    @property
    def empty(self) -> bool:
        """Nothing happened on either side — the only state in which a score is undefined."""
        return self.total <= 1e-12

    def precision(self) -> Optional[float]:
        d = self.tp + self.fp
        return (self.tp / d) if d > 0 else None

    def recall(self) -> Optional[float]:
        d = self.tp + self.fn
        return (self.tp / d) if d > 0 else None

    def f1(self) -> Optional[float]:
        """``2TP / (2TP + FP + FN)`` — the DIRECT form, not the harmonic mean of two ratios.

        The harmonic mean is undefined whenever precision or recall is, and the two are undefined
        at exactly the moments a generation fails hardest: a comparison containing only a missing
        interaction has ``TP = FP = 0``, so precision is undefined and the harmonic form returns
        ``None``.  Read as "not applicable", that removed a TOTALLY FAILED component from
        ``semantic_fidelity`` and renormalised its weight onto the components that happened to be
        fine — a generation that reproduced nothing scored 1.0.  The direct form gives 0 there,
        which is what a total failure is.  ``None`` is reserved for ``TP = FP = FN = 0``: nothing
        to score, as opposed to nothing achieved.
        """
        if self.empty:
            return None
        return (2 * self.tp) / (2 * self.tp + self.fp + self.fn)


SCENARIO_POINT = "point"
SCENARIO_CONSERVATIVE = "conservative"
SCENARIO_OPTIMISTIC = "optimistic"


def soft_counts(entries: Sequence[DiffEntry], scenario: str, *, n_unknown_orig: float = 0.0,
                n_unknown_gen: float = 0.0) -> Counts:
    """§8.2's accounting table, in one of the three scenarios.

    ``substituted`` contributes ``s`` to TP and ``1 − s`` to BOTH FP and FN — precision and recall
    both, which r0.1 left incomplete.  A ``single_window`` span contributes at half weight.
    """
    c = Counts()
    for e in entries:
        w = e.weight
        if e.entry_type == ENTRY_MATCHED:
            c.tp += w
        elif e.entry_type == ENTRY_SUBSTITUTED:
            s = e.soft_score
            c.tp += w * s
            c.fn += w * (1 - s)
            c.fp += w * (1 - s)
        elif e.entry_type == ENTRY_MISSING:
            c.fn += w
        elif e.entry_type == ENTRY_HALLUCINATED:
            c.fp += w
        else:                                      # unobservable / unresolved / omitted
            if scenario == SCENARIO_POINT:
                continue
            if scenario == SCENARIO_OPTIMISTIC:
                c.tp += w
            else:                                  # conservative: missing on the original side,
                if e.side == "orig":               # hallucinated on the generated side
                    c.fp += w
                else:
                    c.fn += w
    if scenario == SCENARIO_CONSERVATIVE:
        c.fn += max(0.0, n_unknown_orig)
        c.fp += max(0.0, n_unknown_gen)
    elif scenario == SCENARIO_OPTIMISTIC:
        c.tp += max(0.0, n_unknown_orig) + max(0.0, n_unknown_gen)
    return c


def prf(entries: Sequence[DiffEntry], *, n_unknown_orig: float = 0.0, n_unknown_gen: float = 0.0,
        applicable: bool = True, note: str = "") -> Dict[str, Bounds]:
    """Precision / recall / F1 as three :class:`Bounds` each (higher is better).

    **Only the caller may declare a component inapplicable.**  ``prf`` never decides it from the
    counts: a component whose every entry failed has counts, and calling that "not applicable"
    drops a failure out of the composite and renormalises its weight onto whatever succeeded.
    Structural emptiness is :func:`structurally_inapplicable`'s judgement — it is the one place
    that knows whether BOTH sides were empty UNDER FULL COVERAGE — and it is passed in through
    ``applicable``.

    The single exception is a component with no counts in ANY scenario, which means there were no
    entries and no unknown mass at all; the caller should already have caught that, and the note
    says so if it did not.
    """
    if not applicable:
        return {k: Bounds.not_applicable(UP, note) for k in ("precision", "recall", "f1")}
    scen = {s: soft_counts(entries, s, n_unknown_orig=n_unknown_orig, n_unknown_gen=n_unknown_gen)
            for s in (SCENARIO_POINT, SCENARIO_CONSERVATIVE, SCENARIO_OPTIMISTIC)}
    if all(c.empty for c in scen.values()):
        return {k: Bounds.not_applicable(UP, note or "no entries and no unknown mass")
                for k in ("precision", "recall", "f1")}

    # coverage is the OBSERVED share of everything the score had to account for: the entries the
    # channels settled, out of those entries plus the unknown entries plus the unknown-window mass
    n_unknown_entries = sum(1 for e in entries if e.entry_type == ENTRY_UNOBSERVABLE)
    unknown_mass = n_unknown_entries + max(0.0, n_unknown_orig) + max(0.0, n_unknown_gen)
    accounted = len(entries) + max(0.0, n_unknown_orig) + max(0.0, n_unknown_gen)
    coverage = (1.0 - unknown_mass / accounted) if accounted > 0 else 0.0

    out: Dict[str, Bounds] = {}
    for key, fn in (("precision", Counts.precision), ("recall", Counts.recall), ("f1", Counts.f1)):
        lo = fn(scen[SCENARIO_CONSERVATIVE])
        pt = fn(scen[SCENARIO_POINT])
        hi = fn(scen[SCENARIO_OPTIMISTIC])
        # an undefined endpoint is the WORST admissible value in its direction, never a dropout:
        # the conservative endpoint floors at 0 and the optimistic one ceilings at 1
        out[key] = Bounds(lo if lo is not None else 0.0, pt,
                          hi if hi is not None else 1.0, max(0.0, coverage), UP)
    return out


def structurally_inapplicable(orig_n: int, gen_n: int, orig_full_coverage: bool,
                              gen_full_coverage: bool, unknown_mass: float = 0.0) -> Tuple[bool, str]:
    """§8.2.  A component drops out ONLY when both sides are ``known_empty`` under full coverage.

    If either side has unprocessed windows the component is NOT dropped: it is scored with its
    unknown mass.  Otherwise removing evidence would move weight onto a better-performing
    component, and deleting a cache could raise the headline.

    An empty original with a busy generation is precision over hallucinations with recall
    ``not_applicable``; the F1 is then the precision.
    """
    if unknown_mass > 0:
        return False, ""
    if orig_n == 0 and gen_n == 0 and orig_full_coverage and gen_full_coverage:
        return True, "both sides are known_empty under full coverage"
    return False, ""


def semantic_fidelity(interaction_f1: Bounds, outcome_agreement: Bounds, event_f1: Bounds,
                      causal_f1: Bounds, cfg: Dict[str, Any]) -> Bounds:
    w = dict((cfg.get("scores") or {}).get("semantic_fidelity_weights") or {})
    return combine_weighted({
        "interaction_f1": (interaction_f1, float(w.get("interaction_f1", 0.35))),
        "outcome_agreement": (outcome_agreement, float(w.get("outcome_agreement", 0.35))),
        "event_f1": (event_f1, float(w.get("event_f1", 0.15))),
        "causal_f1": (causal_f1, float(w.get("causal_f1", 0.15))),
    }, UP)


def outcome_agreement(report: Optional[Dict[str, Any]], not_reached_predicates: Sequence[str] = ()
                      ) -> Bounds:
    """``OutcomeReport.agreement`` (matched ÷ decided) with ``unknown`` predicates bounding it.

    A predicate whose end window lies in the ``not_reached`` region is ``failed``, not unknown:
    the generation ended before it, which is an observed absence and a fact about the generation.
    """
    if not report:
        return Bounds.not_applicable(UP, "no outcome spec")
    matched = int(report.get("matched", 0))
    failed = int(report.get("failed", 0)) + len(not_reached_predicates)
    unknown = max(0, int(report.get("unknown", 0)) - len(not_reached_predicates))
    decided = matched + failed
    denom = decided + unknown
    if denom <= 0:
        return Bounds.not_applicable(UP, "no predicate was evaluated")
    point = (matched / decided) if decided > 0 else None
    return Bounds(matched / denom, point, (matched + unknown) / denom,
                  (decided / denom) if denom else 0.0, UP)


def unknown_interactions(rho_o: float, n_unprocessed_windows: int) -> float:
    """``N_unknown = ρ_o · #{windows with frame_status ≠ processed}`` (§8.2).

    Counted from the TIMELINE: a window the caches never processed produced no tuples, so there
    is nothing in the records to mark ``unobservable``, and a bound computed from the records
    would treat it as empty.
    """
    return max(0.0, float(rho_o)) * max(0, int(n_unprocessed_windows))


# ------------------------------------------------------------------------------------------
# Assembly
# ------------------------------------------------------------------------------------------


def _as_map(exposure: Any) -> Dict[str, Exposure]:
    """Accept either one exposure (legacy / tests) or a per-category map."""
    if isinstance(exposure, dict):
        return exposure
    return {c: exposure for c in CATEGORIES}


def per_video(exposure: Any, annotations: Sequence[AnomalyAnnotation],
              verdicts: Sequence[PlausibilityVerdict], cfg: Dict[str, Any], *,
              orig_exposure: Optional[Any] = None,
              orig_annotations: Optional[Sequence[AnomalyAnnotation]] = None,
              scorable: Optional[Dict[str, bool]] = None,
              n_unknown_interactions: float = 0.0,
              event_participants: Optional[Set[str]] = None,
              baseline_width: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """``exposure`` is a per-CATEGORY map (``{"C1": Exposure, ...}``); one Exposure is accepted
    and broadcast, which is what the record-level tests use."""
    tax_cfg = cfg
    from evaluation.agentic_pro.taxonomy import load_taxonomy
    tax = load_taxonomy()
    w_extent, w_impact = tax.w_extent, tax.w_impact

    exp = _as_map(exposure)
    any_exp = next(iter(exp.values())) if exp else Exposure()
    rates = {c: rate(exp.get(c, any_exp), annotations, c, w_extent, w_impact) for c in CATEGORIES}
    prov = {c: rate_provisional(exp.get(c, any_exp), annotations, c, w_extent, w_impact)
            for c in CATEGORIES}
    extra = {c: rate_additional(exp.get(c, any_exp), annotations, c, w_extent, w_impact)
             for c in CATEGORIES}
    orig_rates: Dict[str, Bounds] = {}
    excesses: Dict[str, Bounds] = {}
    if orig_exposure is not None and orig_annotations is not None:
        oexp = _as_map(orig_exposure)
        any_oexp = next(iter(oexp.values())) if oexp else Exposure()
        orig_rates = {c: rate(oexp.get(c, any_oexp), orig_annotations, c, w_extent, w_impact)
                      for c in CATEGORIES}
        excesses = {c: excess(rates[c], orig_rates[c]) for c in CATEGORIES}

    breaking = event_breaking(annotations, float((cfg.get("scores") or {}).get("n_event_scale", 2.0)),
                              event_participants)
    quality = (anomaly_quality(excesses, breaking, tax_cfg, scorable) if excesses
               else Bounds.not_applicable(UP, "no paired baseline: rate_excess is undefined"))
    plaus = plausibility_rate(verdicts, n_unknown_interactions)

    return {
        "exposure": {c: exp[c].to_dict() for c in sorted(exp)},
        "rate_gen": {c: rates[c].to_dict() for c in CATEGORIES},
        "rate_orig": {c: orig_rates[c].to_dict() for c in CATEGORIES} if orig_rates else {},
        "rate_excess": {c: excesses[c].to_dict() for c in CATEGORIES} if excesses else {},
        "rate_excess_paired": bool(excesses),
        "baseline_width": dict(baseline_width or {}),
        "rate_provisional": {c: prov[c].to_dict() for c in CATEGORIES},
        "rate_additional": {c: extra[c].to_dict() for c in CATEGORIES},
        "event_breaking": breaking.to_dict(),
        "anomaly_quality": quality.to_dict(),
        "plausibility_rate": plaus.to_dict(),
        "scorable_categories": dict(scorable or {}),
        "version": SCORES_VERSION,
    }


def per_pair(diff: Any, cfg: Dict[str, Any], *, n_unknown_orig: float = 0.0,
             n_unknown_gen: float = 0.0, orig_full_coverage: bool = True,
             gen_full_coverage: bool = True, outcome_report: Optional[Dict[str, Any]] = None,
             not_reached_predicates: Sequence[str] = (),
             interaction_coverage: Optional[float] = None,
             event_unknown: Tuple[float, float] = (0.0, 0.0),
             link_unknown: Tuple[float, float] = (0.0, 0.0)) -> Dict[str, Any]:
    """§8.2.  Every component carries its OWN window-level unknown mass.

    ``event_unknown`` and ``link_unknown`` are ``(orig, gen)`` expected counts at the EVENT and
    LINK densities (§8.2: "with window-level unknown mass entering as above at the event
    density").  Before r0.4 only the interaction component received them, so an unprocessed
    window widened the interaction interval and left the event and causal ones looking fully
    observed — and an empty causal comparison under partial coverage dropped out entirely.
    """
    # the timing report and the order agreement are computed in `comparison` (they are properties
    # of the diff, not of the weights) and arrive here already folded into `diff`
    inter = prf(diff.interactions, n_unknown_orig=n_unknown_orig, n_unknown_gen=n_unknown_gen)

    ev_o, ev_g = float(event_unknown[0]), float(event_unknown[1])
    ev_na, ev_note = structurally_inapplicable(
        sum(1 for e in diff.events if e.orig_id), sum(1 for e in diff.events if e.gen_id),
        orig_full_coverage, gen_full_coverage, ev_o + ev_g)
    events = prf(diff.events, n_unknown_orig=ev_o, n_unknown_gen=ev_g,
                 applicable=not ev_na, note=ev_note)

    cl_o, cl_g = float(link_unknown[0]), float(link_unknown[1])
    cl_na, cl_note = structurally_inapplicable(
        sum(1 for e in diff.causal_links if e.orig_id), sum(1 for e in diff.causal_links if e.gen_id),
        orig_full_coverage, gen_full_coverage, cl_o + cl_g)
    links = prf(diff.causal_links, n_unknown_orig=cl_o, n_unknown_gen=cl_g,
                applicable=not cl_na, note=cl_note)

    outcome = outcome_agreement(outcome_report, not_reached_predicates)
    fidelity = semantic_fidelity(inter["f1"], outcome, events["f1"], links["f1"], cfg)

    order = (Bounds.exact(float(diff.order_agreement), UP)
             if diff.order_agreement is not None
             else Bounds.not_applicable(UP, "fewer than two matched pairs"))

    return {
        "tempo": dict(diff.tempo),
        "interaction_precision": inter["precision"].to_dict(),
        "interaction_recall": inter["recall"].to_dict(),
        "interaction_f1": inter["f1"].to_dict(),
        "event_precision": events["precision"].to_dict(),
        "event_recall": events["recall"].to_dict(),
        "event_f1": events["f1"].to_dict(),
        "causal_precision": links["precision"].to_dict(),
        "causal_recall": links["recall"].to_dict(),
        "causal_f1": links["f1"].to_dict(),
        "order_agreement": order.to_dict(),
        "timing_residual": dict(diff.timing),
        "outcome_agreement": outcome.to_dict(),
        "semantic_fidelity": fidelity.to_dict(),
        "interaction_coverage": interaction_coverage,
        "unknown_windows": {"interactions": {"orig": n_unknown_orig, "gen": n_unknown_gen},
                            "events": {"orig": ev_o, "gen": ev_g},
                            "causal_links": {"orig": cl_o, "gen": cl_g}},
        "verdict": dict(diff.verdict),
        "version": SCORES_VERSION,
    }


# ------------------------------------------------------------------------------------------
# §8.4 Per model
# ------------------------------------------------------------------------------------------


def bootstrap_ci(values: Sequence[float], groups: Sequence[str], *, resamples: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[Optional[float], Optional[float]]:
    """Bootstrap at the SOURCE-VIDEO level (r4.0 §5a.7): two generations of one source video are
    not two independent observations, and resampling rows would understate the interval."""
    import random
    rows: Dict[str, List[float]] = {}
    for v, g in zip(values, groups):
        if v is None or not math.isfinite(float(v)):
            continue
        rows.setdefault(str(g), []).append(float(v))
    keys = list(rows)
    if len(keys) < 2:
        return None, None
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(int(resamples)):
        pick = [rng.choice(keys) for _ in keys]
        vals = [v for k in pick for v in rows[k]]
        if vals:
            means.append(sum(vals) / len(vals))
    if not means:
        return None, None
    means.sort()
    lo = means[int(alpha / 2 * (len(means) - 1))]
    hi = means[int((1 - alpha / 2) * (len(means) - 1))]
    return lo, hi


def aggregate(rows: Sequence[Dict[str, Any]], cfg: Dict[str, Any], *, cell: str = "",
              execution_profile: str = "", evaluator_version: str = "") -> Dict[str, Any]:
    """Per-model tables: the HEADLINE and the point of each score, plus separate columns for the
    missing-evidence bounds and the statistical CI (r4.0 §5a.7 — they are different uncertainties
    and averaging them together would hide both).

    Rows the timeline gate skipped are LISTED with their measured future, never averaged in.
    """
    from evaluation.agentic_pro.execution import require_same_profile
    profiles = [str(r.get("execution_profile", execution_profile)) for r in rows]
    profile = require_same_profile(profiles) if rows else execution_profile

    scored = [r for r in rows if not r.get("skipped")]
    skipped = [{"video_id": r.get("video_id"), "reason": r.get("skip_reason"),
                "future_s": r.get("future_s")} for r in rows if r.get("skipped")]
    min_cov = float((cfg.get("scores") or {}).get("min_coverage_tabulated", 0.6))
    resamples = int((cfg.get("aggregate") or {}).get("bootstrap_resamples", 2000))

    out: Dict[str, Any] = {"cell": cell, "n_rows": len(scored), "n_skipped": len(skipped),
                           "skipped": skipped, "execution_profile": profile,
                           "evaluator_version": evaluator_version, "table": "benchmark",
                           "version": SCORES_VERSION, "scores": {}}
    names = sorted({k for r in scored for k in (r.get("scores") or {})})
    for name in names:
        heads, points, groups, covs = [], [], [], []
        for r in scored:
            b = (r.get("scores") or {}).get(name)
            if not isinstance(b, dict):
                continue
            heads.append(b.get("headline"))
            points.append(b.get("point"))
            covs.append(b.get("coverage") or 0.0)
            groups.append(str(r.get("source_video") or r.get("video_id") or ""))
        heads_f = [h for h in heads if isinstance(h, (int, float))]
        points_f = [p for p in points if isinstance(p, (int, float))]
        if not heads_f:
            continue
        lo, hi = bootstrap_ci(heads, groups, resamples=resamples)
        coverage = sum(covs) / len(covs) if covs else 0.0
        out["scores"][name] = {
            "headline_mean": round(sum(heads_f) / len(heads_f), 6),
            "point_mean": round(sum(points_f) / len(points_f), 6) if points_f else None,
            "ci_low": None if lo is None else round(lo, 6),
            "ci_high": None if hi is None else round(hi, 6),
            "coverage": round(coverage, 4), "n": len(heads_f),
            "tabulated": coverage >= min_cov,
        }
        if coverage < min_cov:
            logger.warning("cell %s score %s: mean coverage %.2f below %.2f — NOT tabulated",
                           cell, name, coverage, min_cov)
    return out


def compare_cells(a: Dict[str, Any], b: Dict[str, Any], score: str) -> Dict[str, Any]:
    """Two models are compared on their HEADLINES; when the intervals overlap, the comparison
    ABSTAINS.  An abstention is a result and is reported as one."""
    sa = (a.get("scores") or {}).get(score) or {}
    sb = (b.get("scores") or {}).get(score) or {}
    if not sa or not sb:
        return {"outcome": "undecidable", "reason": f"{score} missing on a side"}
    if a.get("execution_profile") != b.get("execution_profile"):
        return {"outcome": "undecidable",
                "reason": "different execution profiles: these are not the same measurement"}
    lo_a, hi_a = sa.get("ci_low"), sa.get("ci_high")
    lo_b, hi_b = sb.get("ci_low"), sb.get("ci_high")
    if None in (lo_a, hi_a, lo_b, hi_b):
        return {"outcome": "undecidable", "reason": "no confidence interval"}
    if hi_a < lo_b:
        return {"outcome": "b_higher", "reason": "intervals are disjoint"}
    if hi_b < lo_a:
        return {"outcome": "a_higher", "reason": "intervals are disjoint"}
    return {"outcome": "abstain", "reason": "the intervals overlap",
            "coverage": [sa.get("coverage"), sb.get("coverage")]}
