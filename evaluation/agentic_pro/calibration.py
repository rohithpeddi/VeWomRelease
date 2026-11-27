"""
Phase 0 — the bootstrap: statistics, then thresholds, then annotations (§3.6, §9.1).

The ordering is the whole point, and r0.2 got it wrong.  A threshold cannot be set from
annotations that needed the threshold, and a rule's *firing rate* on the bank is a consequence of
its threshold, so bank firing rates cannot set thresholds either.  r0.3 makes the dependency
explicit:

    B0.1  the original's timeline and focal actor
    B0.2  PRELIMINARY participant discovery — code only, no MLLM, no thresholds
    B0.3  FREEZE the participant set; hash it into the agenda
    B0.4  resolve the calibration bank partners
    B0.5  bank STATISTICS: every calibrated rule's raw statistic, in declared units, at fixed
          bootstrap settings, with the frozen participant set — no thresholds read, none produced
    B0.6  THRESHOLDS from the bank percentiles; the OutcomeSpec from the original's caches
    B0.7  bank originals ANNOTATED under B0.6 -> the per-category FLOOR DISTRIBUTION
    B0.8  freeze `thresholds.json` and `participants.json`; anything after this is Phase 1

Each step reads only earlier ones.  B0.5 needs B0.3 because a statistic is collected over the
participant set; B0.7 needs B0.6 because an annotation needs a threshold; and nothing in B0.5 or
B0.6 may read B0.7, which is why the floor distribution is a *diagnostic about the annotator*
rather than an input to it.

**The floor distribution is a distribution.**  r0.1 compared a segment against one re-encoded
original.  One sample has no width, and a metric compared against a point estimate cannot say
whether an excess is real.  The bank supplies ``n_bank`` held-out originals, and the width of
their per-category rates is published beside every excess rate as the baseline's uncertainty.
A category whose MEDIAN bank rate exceeds ``noise.max_bank_rate`` fires on real footage: it is
``unreliable`` on that segment and its annotations are reported, not scored.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.agentic_pro.anomaly_rules import (
    CALIBRATED_RULES, RULES, RULES_BY_NAME, RuleContext, _percentile,
)
from evaluation.agentic_pro.records import STATUS_CONFIRMED, AnomalyAnnotation
from evaluation.agentic_pro.taxonomy import CATEGORIES
from evaluation.agentic_pro.video import VideoView

logger = logging.getLogger(__name__)

CALIBRATION_VERSION = "agentic_pro_calibration_v1"

RELIABLE = "reliable"
UNRELIABLE = "unreliable"


@dataclass
class RuleStatistic:
    """One rule's raw statistic over the bank, before any threshold exists (B0.5)."""

    rule: str
    unit: str = ""
    values: List[float] = field(default_factory=list)
    n_videos: int = 0
    #: how many views were OFFERED, so `n_videos` can be read as a fraction rather than a count
    n_offered: int = 0
    #: video_id -> the first unmet requirement, for a view the rule could not look at
    blind: Dict[str, str] = field(default_factory=dict)
    #: views the rule COULD look at and that still produced no value
    silent: List[str] = field(default_factory=list)

    def percentile(self, q: float) -> Optional[float]:
        return _percentile(self.values, q)

    def to_dict(self) -> Dict[str, Any]:
        # `blind` / `silent` exist because the live run's `n_videos: 1 of 9` could not be
        # attributed from the report: a rule that collected nothing because its cache was not
        # processed over the span and one that collected nothing because the footage held no such
        # step are different facts, and only the first is a pipeline problem.
        return {"rule": self.rule, "unit": self.unit, "n": len(self.values),
                "n_videos": self.n_videos, "n_offered": self.n_offered,
                "blind": dict(sorted(self.blind.items())), "silent": sorted(self.silent),
                "p50": _percentile(self.values, 50), "p90": _percentile(self.values, 90),
                "p95": _percentile(self.values, 95), "p10": _percentile(self.values, 10)}


UNKNOWN = "unknown"


@dataclass
class FloorDistribution:
    """One category's firing rate across the bank originals (B0.7).

    It is a distribution, not a number: ``median`` is the floor, ``iqr`` and ``p90`` are its
    width, and the width is printed beside every excess rate so a reader can tell an excess that
    clears the noise from one that does not.
    """

    category: str
    rates: List[float] = field(default_factory=list)
    #: False when the bank was never annotated under the protocol that will run on candidates.
    #: An UNMEASURED floor is not a zero floor: zero noise is a measurement, and claiming it
    #: without having made it is the most flattering possible assumption about the annotator.
    measured: bool = True

    @property
    def median(self) -> float:
        return statistics.median(self.rates) if self.rates else 0.0

    @property
    def iqr(self) -> float:
        if len(self.rates) < 4:
            return 0.0
        return float((_percentile(self.rates, 75) or 0.0) - (_percentile(self.rates, 25) or 0.0))

    @property
    def p90(self) -> float:
        return float(_percentile(self.rates, 90) or 0.0)

    def to_dict(self) -> Dict[str, Any]:
        # the SAMPLES are persisted, not only their summary: `from_dict` rebuilds the
        # distribution from `rates`, so emitting summaries alone silently reconstructed an EMPTY
        # floor (n=4, median 0.25, IQR 0.15 -> n=0, median 0, IQR 0) that was still marked
        # measured, and a resumed run then reported zero baseline uncertainty.
        return {"category": self.category, "n": len(self.rates),
                "rates": [round(float(r), 8) for r in self.rates],
                "median": round(self.median, 6), "iqr": round(self.iqr, 6),
                "p90": round(self.p90, 6), "measured": self.measured}


@dataclass
class Thresholds:
    """The frozen output of Phase 0: what every rule fires at, and what may be scored at all."""

    segment: str = ""
    values: Dict[str, float] = field(default_factory=dict)
    statistics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    floors: Dict[str, FloorDistribution] = field(default_factory=dict)
    reliability: Dict[str, str] = field(default_factory=dict)
    plausibility_floor: Dict[str, float] = field(default_factory=dict)
    latency_ceilings: Dict[str, float] = field(default_factory=dict)
    n_bank: int = 0
    bank_videos: List[str] = field(default_factory=list)
    #: §8.1 — the FROZEN exposure universe: entity weights shared by the original and every
    #: candidate, so `E_total` cannot move with a candidate's own tracker
    entity_weights: Dict[str, float] = field(default_factory=dict)
    #: §5.2 / B0.6 — the frozen resulting-state predicates, derived from the original
    outcome_spec: Optional[Any] = None
    #: §3.6 — what the bank actually OBSERVED, so a reader can tell a measured floor from an
    #: assumed one without re-deriving it
    calibration_coverage: Dict[str, Any] = field(default_factory=dict)
    version: str = CALIBRATION_VERSION

    def get(self, rule: str) -> Optional[float]:
        v = self.values.get(rule)
        return float(v) if isinstance(v, (int, float)) else None

    def scorable(self, category: str) -> bool:
        """A category is scored only when its noise floor was MEASURED and found acceptable.

        ``unknown`` (never measured) is as disqualifying as ``unreliable`` (measured and too
        noisy): both mean nothing establishes that a firing on this category is a real defect.
        """
        return self.reliability.get(category, UNKNOWN) == RELIABLE

    def baseline_width(self, category: str) -> float:
        f = self.floors.get(category)
        return f.iqr if f else 0.0

    def floors_measured(self) -> bool:
        """True when B0.7 has already run and its SAMPLES are here, not just its verdicts.

        A frozen ``thresholds.json`` persists every floor's ``rates``, so a cached Phase 0 already
        carries the whole floor distribution.  Re-annotating the bank then recomputes a value the
        file holds — which is what made every cell after the first spend ~50-70 min re-annotating
        the same eight originals to the same rates.

        Reuse is safe because of where the file LIVES.  ``evaluator_version`` and
        ``execution_profile`` are path components, so any change to the implementation, the
        thresholds, the caps, the sampling or the model lands in a different directory; a floor
        found at this path was measured under the very protocol that is about to run.  That is the
        same argument the frozen participant set already relies on.

        ``rates`` is required, not just ``measured``: a floor marked measured with no samples is
        the empty distribution this class's ``to_dict`` note describes, and reusing it would
        report zero baseline uncertainty as if it had been observed.
        """
        return any(f.measured and f.rates for f in self.floors.values())

    def to_dict(self) -> Dict[str, Any]:
        return {"segment": self.segment, "version": self.version, "n_bank": self.n_bank,
                "bank_videos": list(self.bank_videos),
                "thresholds": {k: round(float(v), 6) for k, v in sorted(self.values.items())},
                "statistics": dict(self.statistics),
                "floors": {k: f.to_dict() for k, f in sorted(self.floors.items())},
                "reliability": dict(self.reliability),
                "entity_weights": {k: round(float(v), 6) for k, v in sorted(self.entity_weights.items())},
                "outcome_spec": (self.outcome_spec.to_dict()
                                 if hasattr(self.outcome_spec, "to_dict") else None),
                "calibration_coverage": dict(self.calibration_coverage),
                "plausibility_floor": {k: round(float(v), 6) for k, v in self.plausibility_floor.items()},
                "latency_ceilings": {k: round(float(v), 4) for k, v in self.latency_ceilings.items()}}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Thresholds":
        d = dict(d or {})
        floors = {}
        for k, f in (d.get("floors") or {}).items():
            fd = FloorDistribution(k, measured=bool(f.get("measured", True)))
            fd.rates = list(f.get("rates") or [])
            floors[k] = fd
        from evaluation.agentic.outcome import OutcomeSpec
        spec_raw = d.get("outcome_spec")
        return cls(str(d.get("segment", "")), {k: float(v) for k, v in (d.get("thresholds") or {}).items()},
                   dict(d.get("statistics") or {}), floors, dict(d.get("reliability") or {}),
                   {k: float(v) for k, v in (d.get("plausibility_floor") or {}).items()},
                   {k: float(v) for k, v in (d.get("latency_ceilings") or {}).items()},
                   int(d.get("n_bank", 0)), [str(x) for x in d.get("bank_videos") or []],
                   {k: float(v) for k, v in (d.get("entity_weights") or {}).items()},
                   (OutcomeSpec.from_dict(spec_raw) if spec_raw else None),
                   dict(d.get("calibration_coverage") or {}),
                   str(d.get("version", CALIBRATION_VERSION)))


# ------------------------------------------------------------------------------------------
# B0.5 — statistics
# ------------------------------------------------------------------------------------------


def _bare(ctx: RuleContext) -> RuleContext:
    """The same context with NO thresholds: a statistic may not read one (B0.5)."""
    return RuleContext(thresholds={}, params=dict(ctx.params),
                       inventory_weights=dict(ctx.inventory_weights),
                       participants=dict(ctx.participants), camera=ctx.camera,
                       scene_witness=ctx.scene_witness, strictness=ctx.strictness,
                       taxonomy=ctx.taxonomy)


def collect_statistics(views: Sequence[VideoView], ctx: Any,
                       rules: Optional[Sequence[str]] = None) -> Dict[str, RuleStatistic]:
    """Every calibrated rule's RAW statistic over the bank originals and the re-encoded original.

    ``ctx`` carries NO thresholds — deliberately: a statistic computed with a threshold is a
    firing rate, and a firing rate cannot set the threshold it came from.  The re-encoded original
    is in ``views`` because it separates tracker churn from real-footage phenomena exactly as it
    does for axis M: whatever the re-encode makes the rules fire on is the annotator's own noise.

    **``ctx`` is PER VIEW.**  It is either one :class:`RuleContext` (the tests' convenience) or a
    callable ``view -> RuleContext``, and the callable is what production passes.  ``participants``,
    ``inventory_weights`` and ``camera`` are all keyed by, or derived from, ONE video's track ids:
    a bank video's tracker names the same cup something else, and its camera track is its own.
    Sharing the original's context across nine bank views therefore measured the bank with the
    original's participant set — which is EMPTY when the matching has not run yet — so every rule
    that needs a matched participant collected nothing on eight of the nine videos, no percentile
    could be taken, and the rule could never fire on any candidate (`n_videos: 1`, `n: 0`).
    :meth:`ProRunner.annotate_bank` has always rebuilt the context per view; B0.5 must too.
    """
    rules = CALIBRATED_RULES if rules is None else rules
    # one context per view, built ONCE and reused across the rules: a rule loop must not pay for
    # twelve camera reconstructions of the same video.
    bare = [_bare(ctx(view) if callable(ctx) else ctx) for view in views]
    out: Dict[str, RuleStatistic] = {}
    for name in rules:
        rule = RULES_BY_NAME.get(name)
        if rule is None:
            logger.warning("unknown calibrated rule %r", name)
            continue
        stat = RuleStatistic(name, rule.unit)
        for view, view_ctx in zip(views, bare):
            lo, hi = view.annotatable
            if hi < lo:
                stat.blind[view.video_id] = "empty annotatable span"
                continue
            stat.n_offered += 1
            unmet = rule.check_requires(view, lo, hi)
            if unmet is not None:
                stat.blind[view.video_id] = unmet
                continue
            vals = rule.statistic(view, view_ctx, lo, hi)
            if vals:
                stat.values.extend(vals)
                stat.n_videos += 1
            else:
                stat.silent.append(view.video_id)
        out[name] = stat
        logger.debug("bank statistic %s: n=%d over %d of %d videos (blind on %d)", name,
                     len(stat.values), stat.n_videos, stat.n_offered, len(stat.blind))
    return out


# ------------------------------------------------------------------------------------------
# B0.6 — thresholds
# ------------------------------------------------------------------------------------------


def derive_thresholds(stats: Dict[str, RuleStatistic], cfg: Dict[str, Any]) -> Dict[str, float]:
    """Bank percentiles -> thresholds (§3.6 table).

    The percentile, and its direction, are declared per rule in the config: most rules fire ABOVE
    a high percentile, ``contact.onset_without_motion_change`` fires BELOW a low one (a small
    response ratio is the anomaly).  The direction is in the config rather than in the code so
    that reading the config tells a reader which way a rule points.
    """
    rules_cfg = ((cfg.get("calibration") or {}).get("rules") or {})
    out: Dict[str, float] = {}
    for name, stat in stats.items():
        spec = rules_cfg.get(name) or {}
        q = float(spec.get("percentile", 95))
        v = stat.percentile(q)
        if v is None:
            logger.warning("rule %s: no bank statistic; the rule will not fire (unknown mass, not clean)", name)
            continue
        out[name] = float(v)
    return out


def derive_latency_ceilings(links_by_family: Dict[str, List[float]], mechanisms_cfg: Dict[str, Any],
                            percentile: float = 95.0) -> Dict[str, float]:
    """The §6.2 ``latency`` pre-check's ceiling per mechanism family.

    The bank originals' own links of that family first; the mechanism default second.  A family
    with neither has NO finite ceiling, and the pre-check's ``applies_when`` fails — it does not
    fall back to an invented number.
    """
    out: Dict[str, float] = {}
    for family, values in (links_by_family or {}).items():
        v = _percentile(values, percentile)
        if v is not None:
            out[family] = float(v)
    for family, default in (mechanisms_cfg.get("family_defaults") or {}).items():
        if family not in out and isinstance(default, (int, float)):
            out[family] = float(default)
    return out


# ------------------------------------------------------------------------------------------
# B0.7 — the floor distribution
# ------------------------------------------------------------------------------------------


def floor_distribution(bank_annotations: Dict[str, Sequence[AnomalyAnnotation]],
                       bank_exposure: Dict[str, Any], *,
                       measured: Any = True) -> Dict[str, FloorDistribution]:
    """Per category, the rate at which the annotator fires on each bank ORIGINAL.

    A confirmed annotation on real footage is a false positive by construction — the bank is
    originals only — so this is the annotator's noise floor, measured under the very thresholds
    it will run at.

    **The rate is the same function the candidates are scored with.**  ``bank_exposure`` maps a
    bank video to its :class:`Exposure` (or per-category map) and the rate goes through
    :func:`scores.rate`.  r0.3 summed annotation DURATIONS over a span in seconds here while
    generated videos used the bounded entity-frame exposure — two different quantities compared
    as if they were one, which is what `rate_excess` subtracts.

    ``measured`` is either a bool or a PER-CATEGORY map.  Per category matters: one settled C4
    candidate says nothing about whether the C1 proposers ever looked, and a single global flag
    let one settled candidate certify all eight categories at once.
    """
    from evaluation.agentic_pro.scores import rate as _rate
    from evaluation.agentic_pro.taxonomy import load_taxonomy
    tax = load_taxonomy()
    per_cat = measured if isinstance(measured, dict) else {c: bool(measured) for c in CATEGORIES}
    out = {c: FloorDistribution(c, measured=bool(per_cat.get(c, False))) for c in CATEGORIES}
    if not any(f.measured for f in out.values()):
        return out
    for video_id, anns in bank_annotations.items():
        exp = bank_exposure.get(video_id)
        if exp is None:
            continue
        by_cat = exp if isinstance(exp, dict) else {c: exp for c in CATEGORIES}
        for c in CATEGORIES:
            if not out[c].measured:
                continue                          # an unmeasured category collects no samples
            b = _rate(by_cat.get(c) or next(iter(by_cat.values())), anns, c,
                      tax.w_extent, tax.w_impact)
            out[c].rates.append(b.point if b.point is not None else 0.0)
    return out


def assign_reliability(floors: Dict[str, FloorDistribution], cfg: Dict[str, Any]) -> Dict[str, str]:
    """§3.6.  A category whose median bank rate exceeds ``noise.max_bank_rate`` is ``unreliable``
    on this segment: its annotations are REPORTED, not scored.  This is a per-segment judgement
    because a channel can be reliable on a kitchen scene and not on a crowded street."""
    limit = float((cfg.get("noise") or {}).get("max_bank_rate", 0.05))
    out: Dict[str, str] = {}
    for c in CATEGORIES:
        f = floors.get(c)
        if f is None or not f.measured or not f.rates:
            # never measured: the category's false-positive rate is UNKNOWN, and an unknown floor
            # cannot certify a category as clean. It is reported, not scored.
            out[c] = UNKNOWN
            logger.warning("category %s has no measured bank floor: reported, not scored", c)
            continue
        out[c] = UNRELIABLE if f.median > limit else RELIABLE
        if out[c] == UNRELIABLE:
            logger.warning("category %s fires on real footage (median bank rate %.4f > %.4f): "
                           "reported, not scored", c, f.median, limit)
    return out


def plausibility_floor(bank_verdicts: Dict[str, Dict[str, int]], cfg: Dict[str, Any]
                       ) -> Tuple[Dict[str, float], Dict[str, str]]:
    """§6.5.  Every interaction in an original SHOULD be plausible, so the rate of ``implausible``
    on the bank originals is the rubric's false-positive distribution on real footage.

    ``bank_verdicts`` is ``{rubric_family: {video_id: n_implausible, ..., "_decided": n}}`` folded
    to a per-family median rate.  A family above ``plausibility.max_bank_implausible`` is
    ``unreliable``: its generated-side verdicts are reported, not scored.
    """
    limit = float((cfg.get("plausibility") or {}).get("max_bank_implausible", 0.1))
    rates: Dict[str, float] = {}
    reliability: Dict[str, str] = {}
    for family, counts in (bank_verdicts or {}).items():
        decided = max(1, int(counts.get("decided", 0)))
        rate = float(counts.get("implausible", 0)) / decided
        rates[family] = rate
        reliability[family] = UNRELIABLE if rate > limit else RELIABLE
        if reliability[family] == UNRELIABLE:
            logger.warning("rubric family %s calls %.1f%% of REAL interactions implausible: "
                           "reported, not scored", family, 100 * rate)
    return rates, reliability


# ------------------------------------------------------------------------------------------
# The bootstrap
# ------------------------------------------------------------------------------------------


def bootstrap(segment: str, bank_views: Sequence[VideoView], ctx: Any, cfg: Dict[str, Any],
              mechanisms_cfg: Optional[Dict[str, Any]] = None,
              bank_links_by_family: Optional[Dict[str, List[float]]] = None) -> Thresholds:
    """B0.5 + B0.6 in order; B0.7 is filled by the runner once the bank has been annotated.

    Returning before B0.7 is deliberate: the caller must annotate the bank UNDER these thresholds
    to get the floor distribution, and a function that did both would make it possible to read the
    floor while deriving the threshold.

    ``ctx`` is one context or, as production passes, a callable ``view -> RuleContext`` built per
    view (see :func:`collect_statistics`).
    """
    stats = collect_statistics(bank_views, ctx)
    thresholds = Thresholds(segment=segment, n_bank=len(bank_views),
                            bank_videos=[v.video_id for v in bank_views])
    thresholds.values = derive_thresholds(stats, cfg)
    thresholds.statistics = {k: s.to_dict() for k, s in stats.items()}
    thresholds.latency_ceilings = derive_latency_ceilings(
        bank_links_by_family or {}, mechanisms_cfg or {},
        float(((cfg.get("calibration") or {}).get("rules") or {})
               .get("causal.latency", {}).get("percentile", 95)))
    missing = [r for r in CALIBRATED_RULES if r not in thresholds.values]
    if missing:
        logger.warning("segment %s: %d calibrated rules have no threshold (%s): every span they "
                       "would have judged is unknown mass", segment, len(missing), ", ".join(missing))
    return thresholds


def finish_bootstrap(thresholds: Thresholds,
                     bank_annotations: Dict[str, Sequence[AnomalyAnnotation]],
                     bank_exposure: Dict[str, Any], cfg: Dict[str, Any],
                     bank_verdicts: Optional[Dict[str, Dict[str, int]]] = None,
                     measured: Any = True) -> Thresholds:
    """B0.7 + B0.8: the floor distribution, the reliability verdicts, and the freeze.

    ``measured`` is False when the bank could not be annotated under the same protocol the
    candidates will face (no model, no frames).  The floors are then unknown and every category
    is reported rather than scored — the honest reading of "we never measured the annotator".
    """
    thresholds.floors = floor_distribution(bank_annotations, bank_exposure, measured=measured)
    thresholds.reliability = assign_reliability(thresholds.floors, cfg)
    if bank_verdicts:
        rates, rel = plausibility_floor(bank_verdicts, cfg)
        thresholds.plausibility_floor = rates
        thresholds.reliability.update({f"rubric:{k}": v for k, v in rel.items()})
    return thresholds
