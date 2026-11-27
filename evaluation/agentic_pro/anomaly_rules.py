"""
Proposer 1 — tool-triggered anomaly candidates (§3.3).

Every candidate is a deterministic rule over caches, run on the whole annotatable span.  What
makes these rules different from the r4.0 axis-M metrics they reuse is the **header** every one
of them carries (§0.3 rule 12):

``requires``      the caches that must have PROCESSED the span for the rule to say anything.
                  An unmet requirement means the rule *could not look*: the instance is
                  ``unobservable`` — unknown mass, never clean.
``applies_when``  the conditions under which the physical expectation holds at all.
``exceptions``    legitimate reasons the expectation may fail; any one present ⇒ ``not_applicable``
                  — the rule has nothing to say and the instance carries no mass either way.

Neither an unmet requirement nor an exception ever makes an instance ``implausible``, and the two
are never conflated, because only the first carries unknown mass.  r0.1 stated universal physical
expectations that are not universal ("an object that stops moving without a contact is wrong" is
false for an object someone set down on a surface the detector never saw), and r0.2 turned each
of them into a rule that declares what it needs.

Each rule also exposes its raw **statistic** in declared units, computed with NO threshold, so
the calibration bank can supply that statistic's distribution on real footage (§3.6).  A firing
rate is a consequence of a threshold and can therefore never set one — which is the bootstrap
ordering of §9.1: statistics first, thresholds second, annotations last.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evaluation.agentic.identity import TrackView, extract_tracks, frame_size
from evaluation.agentic_pro.records import (
    KIND_TRACK, OBSERVED, PROPOSER_TOOL, UNOBSERVABLE, AnomalyAnnotation, EntityRef, Span,
    families_of, merge_lineage,
)
from evaluation.agentic_pro.participants import EntityGroups, merged_view, resolve_duplicates
from evaluation.agentic_pro.taxonomy import (
    NOT_APPLICABLE, SUBJECT_APPEARANCE, SUBJECT_DYNAMICS, SUBJECT_EXISTENCE, SUBJECT_GEOMETRY,
    SUBJECT_REFERENCE, SubjectLedger, Taxonomy, is_support_class, is_transparent,
    is_undetected_support, load_taxonomy, subject_policy, tier_of,
)
from evaluation.agentic_pro.video import VideoView
from evaluation.scoring import artefact_corroboration as corr
from evaluation.scoring.common import canonical_label, norm_label

logger = logging.getLogger(__name__)

ANOMALY_RULES_VERSION = "agentic_pro_anomaly_rules_v1"

# rule outcomes
FIRED = "fired"
CLEAN = "clean"                 # the rule looked and found nothing: `observed / absent`
UNOBSERVED = UNOBSERVABLE       # the rule could not look
INAPPLICABLE = NOT_APPLICABLE   # the rule had nothing to say


@dataclass
class RuleContext:
    """Everything a rule may read besides the video itself."""

    thresholds: Dict[str, float] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    inventory_weights: Dict[str, float] = field(default_factory=dict)
    participants: Dict[str, str] = field(default_factory=dict)      # track id -> "P1"..
    camera: Optional[corr.CameraTrack] = None
    scene_witness: Optional[corr.SceneWitness] = None
    strictness: str = corr.STRICT_BOTH
    taxonomy: Optional[Taxonomy] = None
    #: the physical-object partition of this video's tracks (§3.3 preamble in `participants.py`).
    #: Resolved lazily from the tracker cache on first use and cached here, so the reduction is
    #: live without every caller having to build it; pass one to override.
    groups: Optional[EntityGroups] = None
    #: the audit trail of subject selection.  Created on demand; read it after `run_rules` to
    #: learn what was merged and what was declined, and under which of the four statuses.
    subject_ledger: Optional[SubjectLedger] = None
    #: does the CALLER carry ``subject_ledger.unobservable_entities()`` into
    #: ``scores.build_exposures(unmatched=...)``?  The weight / length floors are not applied
    #: unless it does — see the fail-closed note in ``taxonomy.subject_policy``.
    subjects_accounted: bool = False
    _subject_cache: Dict[Any, Any] = field(default_factory=dict, repr=False)

    def p(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def ledger(self) -> SubjectLedger:
        if self.subject_ledger is None:
            self.subject_ledger = SubjectLedger(accounted=bool(self.subjects_accounted))
        self.subject_ledger.accounted = bool(self.subjects_accounted)
        return self.subject_ledger

    def threshold(self, rule: str, default: Optional[float] = None) -> Optional[float]:
        v = self.thresholds.get(rule)
        return float(v) if isinstance(v, (int, float)) else default


_MAX_FUSED_EVIDENCE = 8


@dataclass
class Candidate:
    """A rule's proposal, before corroboration, dedup, grounding and confirmation."""

    category: str
    mechanism: str
    span: Span
    entities: List[EntityRef]
    proposer_check: str
    raw_evidence: List[str] = field(default_factory=list)
    lineage: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)
    statistic: Optional[float] = None


@dataclass
class RuleOutcome:
    """What a rule says about the span it was run on.

    ``status`` is the four-value algebra as it applies to a RULE: ``observed`` (it looked;
    ``candidates`` may be empty, which is a clean look), ``unobservable`` (a ``requires`` was
    unmet — the named requirement is in ``reason``), ``not_applicable`` (``applies_when`` failed
    or an exception held).
    """

    rule: str
    status: str = OBSERVED
    candidates: List[Candidate] = field(default_factory=list)
    reason: str = ""
    n_explained: int = 0

    @property
    def fired(self) -> bool:
        return bool(self.candidates)

    def to_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule, "status": self.status, "n_candidates": len(self.candidates),
                "n_explained": self.n_explained, "reason": self.reason}


# ------------------------------------------------------------------------------------------
# Rule base
# ------------------------------------------------------------------------------------------


class AnomalyRule:
    """One §3.3 row.  Subclasses implement ``_statistic`` and ``_propose``."""

    name: str = ""
    category: str = "C8"
    mechanism: str = "other"
    requires: Tuple[str, ...] = ()              # cache names that must be PROCESSED over the span
    #: how much of the span the cache must cover. Below 1.0 because `Timeline.n_frames` is the
    #: max over tools and a coarse cache rounds the clip a few frames past a fine one's last key
    #: (§0.3 rule 12 is about whether the channel LOOKED, not about frame-exact coverage).
    requires_fraction: float = 0.9
    exceptions: Tuple[str, ...] = ()
    unit: str = ""

    # -- header ------------------------------------------------------------------------------
    def check_requires(self, view: VideoView, lo: int, hi: int) -> Optional[str]:
        """The name of the first unmet requirement, or ``None``.

        A cache that is absent and a cache that is present but never looked at this span are the
        same thing for a rule: it could not look.  Both are named, so the report can say which.
        """
        for tool in self.requires:
            if not view.has(tool):
                return f"{tool}:cache_missing"
            if not view.span_processed(tool, lo, hi, self.requires_fraction):
                cov = view.coverage(tool, lo, hi)
                return f"{tool}:not_processed(coverage={cov:.2f}<{self.requires_fraction:.2f})"
        return None

    def applies_when(self, view: VideoView, ctx: RuleContext, lo: int, hi: int) -> Tuple[bool, str]:
        return True, ""

    @property
    def lineage(self) -> List[str]:
        return merge_lineage(families_of(self.requires))

    @property
    def calibrated(self) -> bool:
        """Does this rule threshold a bank statistic?  If so it needs one to say anything."""
        return type(self)._statistic is not AnomalyRule._statistic

    # -- the two things a subclass provides ----------------------------------------------------
    def _statistic(self, view: VideoView, ctx: RuleContext, lo: int, hi: int) -> List[float]:
        """The RAW statistic, in ``unit``, with no threshold involved (§3.6, Phase 0 B0.5)."""
        return []

    def _propose(self, view: VideoView, ctx: RuleContext, lo: int, hi: int,
                 threshold: Optional[float]) -> List[Candidate]:
        raise NotImplementedError

    # -- the public entry points ---------------------------------------------------------------
    def statistic(self, view: VideoView, ctx: RuleContext, lo: int, hi: int) -> List[float]:
        if self.check_requires(view, lo, hi) is not None:
            return []
        try:
            return [float(v) for v in self._statistic(view, ctx, lo, hi) if _finite(v)]
        except Exception:                        # noqa: BLE001 — a broken statistic is no statistic
            logger.exception("rule %s: statistic failed on %s", self.name, view.video_id)
            return []

    def run(self, view: VideoView, ctx: RuleContext, lo: int, hi: int) -> RuleOutcome:
        unmet = self.check_requires(view, lo, hi)
        if unmet is not None:
            return RuleOutcome(self.name, UNOBSERVED, reason=f"requires {unmet}")
        ok, why = self.applies_when(view, ctx, lo, hi)
        if not ok:
            return RuleOutcome(self.name, INAPPLICABLE, reason=why)
        if self.calibrated and ctx.threshold(self.name) is None:
            # a calibrated rule with no threshold cannot fire whatever the footage holds: the bank
            # produced no statistic for it, and firing on a default would be firing on a number
            # nobody measured (§3.6).  Returning `observed` with zero candidates said the rule had
            # LOOKED and found nothing, which is how a disabled rule certified a clean span — and,
            # on the bank, how a category with no working rule certified a zero noise floor.
            return RuleOutcome(self.name, UNOBSERVED,
                               reason="no threshold: the bank produced no statistic for this rule")
        try:
            cands = self._propose(view, ctx, lo, hi, ctx.threshold(self.name))
        except Exception:                        # noqa: BLE001
            logger.exception("rule %s failed on %s", self.name, view.video_id)
            return RuleOutcome(self.name, UNOBSERVED, reason="rule_raised")
        for c in cands:
            c.lineage = merge_lineage(c.lineage, self.lineage)
        return RuleOutcome(self.name, OBSERVED, cands)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    vals = sorted(float(v) for v in values if _finite(v))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (q / 100.0) * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


# ------------------------------------------------------------------------------------------
# shared helpers over the caches
# ------------------------------------------------------------------------------------------


def _tracks(view: VideoView, lo: int, hi: int, min_frames: int = 3) -> List[TrackView]:
    """The RAW tracker ids.  Kept raw on purpose: ``runner._entity_weights`` keys the exposure's
    frozen weights by these ids, and the corroboration scene-witness count must see all of them.
    Rules take their subjects from :func:`_subjects` instead."""
    return extract_tracks(view.cache("object_tracker"), lo, hi + 1, min_frames)


# ------------------------------------------------------------------------------------------
# Subject selection: one physical object per subject, and who may be one at all
# ------------------------------------------------------------------------------------------
#
# Every rule below used to enumerate RAW TRACKER IDS.  On a 22 s CaptainCook clip that is 133
# subjects for 18 rules, three of which are PAIRWISE, and the result was 1831 candidates against a
# cap of 24: 1735 `omitted`, each carrying its full mass into the gap between the bounds, so the
# reported interval was [0.0, 1.0] and the metric measured nothing.  Most of those 133 were the
# same physical object under many ids (`other:bottle#0..#14`, `other:object#0..#33`) plus scene
# background (`other:grass#0`, `other:building#0`, `other:air conditioner#0..#3`).
#
# `_subjects` fixes that at source, in two steps with DIFFERENT evidence semantics:
#
# 1. **merge** the tracker's duplicates into one physical object (`participants.resolve_duplicates`).
#    Lossless: the object is still a subject, its box is the union of its fragments', and
#    `_expand_members` puts every absorbed id back on the candidate so all of their exposure cells
#    still carry the mass.  Nothing is recorded unknown because nothing stopped being examined.
# 2. **decline** the ones a rule family has no expectation about (`taxonomy.subject_policy`):
#    scene background in a dynamics rule is `not_applicable` (no mass either way); an entity under
#    a configured weight or length floor is `unobservable` (UNKNOWN mass), and that floor is
#    fail-closed on the caller wiring the ledger into the exposure.
#
# `SUBJECT_REFERENCE` is never declined.  References are what make an expectation checkable — lose
# the table under a cup and `contact.stationary_gap` invents a hover — so subject selection can
# only ever remove candidates, never create one.


def _subject_weight(t: TrackView, ctx: RuleContext, view: VideoView,
                    members: Sequence[str] = ()) -> float:
    """The area^¼ fraction the exposure uses, for the group (§2.3, §8.1).

    The frozen weights are per RAW track, so a merged object takes the LARGEST of its members' —
    the same choice ``stamp_extent`` makes over an annotation's entities.
    """
    known = [ctx.inventory_weights[m] for m in (list(members) or [t.tid])
             if m in ctx.inventory_weights]
    if known:
        return max(float(v) for v in known)
    w, h = view.geometry()
    return min(1.0, max(0.001, t.mean_area() / max(1.0, w * h))) ** 0.25


def _partition(view: VideoView, ctx: RuleContext, lo: int, hi: int
               ) -> Tuple[List[TrackView], EntityGroups]:
    """``(raw tracks, physical-object partition)`` for this region, computed once per context."""
    key = ("partition", int(lo), int(hi))
    hit = ctx._subject_cache.get(key)
    if hit is not None:
        return hit
    raw = _tracks(view, lo, hi, int(ctx.p("min_track_frames", 3)))
    groups = ctx.groups
    if groups is None or set(groups.of_track) != {t.tid for t in raw}:
        w, h = view.geometry()
        # `merge_duplicate_entities: false` is the §13.4 ablation switch: every track is its own
        # object again, which is what produced the 1831-candidate flood. It is not a tuning knob.
        params = dict(ctx.params)
        if not bool(ctx.p("merge_duplicate_entities", True)):
            params["dup_iou_min"], params["dup_ioa_min"] = 1.01, 1.01
            params["dup_gap_frac"], params["dup_reid_gap_frames"] = -1.0, -1
        groups = resolve_duplicates(raw, w, h, participants=ctx.participants, params=params)
        ctx.groups = groups
    ctx._subject_cache[key] = (raw, groups)
    return raw, groups


def _subjects(view: VideoView, ctx: RuleContext, lo: int, hi: int,
              role: str = SUBJECT_REFERENCE) -> List[TrackView]:
    """The entities a rule of family ``role`` may take as its subject, one per physical object.

    Ordered largest-first (as ``extract_tracks`` orders), so a budget that ever truncates this list
    truncates the least perceptible end of it.
    """
    key = ("subjects", int(lo), int(hi), str(role))
    hit = ctx._subject_cache.get(key)
    if hit is not None:
        return hit
    raw, groups = _partition(view, ctx, lo, hi)
    by_id = {t.tid: t for t in raw}
    ledger = ctx.ledger()
    ledger.note_partition(len(raw), len(groups.groups),
                          {g.gid: g.members for g in groups.groups})
    vocab = getattr(ctx.taxonomy, "vocabulary", None) if ctx.taxonomy is not None else None
    out: List[TrackView] = []
    for g in groups.groups:
        t = merged_view(g, by_id)
        if not t.n:
            continue
        weight = _subject_weight(t, ctx, view, g.members)
        ok, status, reason = subject_policy(
            role, t.label, weight=weight, n_frames=t.n, participant=g.participant,
            min_weight=float(ctx.p("min_subject_weight", 0.0) or 0.0),
            min_frames=int(ctx.p("min_subject_frames", 0) or 0),
            accounted=bool(ctx.subjects_accounted), vocab=vocab)
        if ok:
            out.append(t)
        else:
            ledger.suppress(g.gid, members=g.members, label=t.label, weight=weight,
                            status=status, reason=reason, role=role)
    out.sort(key=lambda t: (-t.mean_area(), t.tid))
    ctx._subject_cache[key] = out
    return out


def _expand_members(candidates: Sequence[Candidate], ctx: RuleContext) -> List[Candidate]:
    """Put every absorbed tracker id back on the candidate as an entity (§8.1).

    A merged subject is named by its representative, and ``Exposure.cells_of`` resolves entities
    one at a time — so without this the fourteen ids `other:bottle#1..#14` would be processed,
    carry no annotation, and read as clean footage while the object they belong to was the one
    found defective.  Naming the members keeps every cell the un-merged rules would have covered,
    which is what makes merging unable to improve a headline.
    """
    groups = ctx.groups
    if groups is None:
        return list(candidates)
    for c in candidates:
        have = {e.key() for e in c.entities}
        extra: List[EntityRef] = []
        for e in list(c.entities):
            if e.kind != KIND_TRACK:
                continue
            members = groups.members_of(e.id)
            for m in members:
                if m == e.id:
                    continue
                ref = EntityRef(KIND_TRACK, m, e.label, e.role, e.identity,
                                ctx.participants.get(m, ""), e.box_at_start)
                if ref.key() not in have:
                    have.add(ref.key())
                    extra.append(ref)
        if extra:
            c.entities.extend(extra)
            c.detail["merged_ids"] = len(extra) + 1
    return list(candidates)


def _entity(t: TrackView, ctx: RuleContext, role: str = "subject",
            frame: Optional[int] = None) -> EntityRef:
    box = None
    if frame is not None and t.frames:
        near = min(range(t.n), key=lambda i: abs(t.frames[i] - frame))
        box = list(t.boxes[near])
    elif t.n:
        box = list(t.boxes[0])
    return EntityRef(KIND_TRACK, t.tid, t.label, role, "matched", ctx.participants.get(t.tid, ""), box)


def _eid(tool: str, objects: Sequence[str], t_s: float) -> str:
    return f"{tool}:{','.join(objects)}@{t_s:.2f}s"


def _speeds(t: TrackView, w: float, fps: float) -> List[Tuple[int, float]]:
    """``(frame, speed)`` in frame widths per second, from consecutive box centres."""
    out: List[Tuple[int, float]] = []
    for i in range(1, t.n):
        dt = (t.frames[i] - t.frames[i - 1]) / max(fps, 1e-6)
        if dt <= 0:
            continue
        (x0, y0), (x1, y1) = t.centre(i - 1), t.centre(i)
        out.append((t.frames[i], math.hypot(x1 - x0, y1 - y0) / max(w, 1.0) / dt))
    return out


def _canon(ctx: "RuleContext", tid: str) -> str:
    """A RAW tracker id as the caches write it -> the id the rules use as a subject.

    The contact cache names the tracker's own ids, so after duplicate merging a contact recorded
    on `bottle_5` would never be found under `bottle_0` and the C4 rules would go silent on a
    perfectly well evidenced touch.  Silence is not absence: every cache lookup keyed by track id
    goes through here.
    """
    return ctx.groups.canonical(tid) if ctx.groups is not None else tid


def _contact_frames(view: VideoView, lo: int, hi: int,
                    ctx: Optional["RuleContext"] = None) -> Dict[str, Set[int]]:
    """Track id -> the frames on which it is in contact with anything, under CANONICAL ids."""
    out: Dict[str, Set[int]] = defaultdict(set)
    for ev in (view.cache("contact_detector").get("contact_events") or []):
        if not isinstance(ev, dict):
            continue
        s = ev.get("start_frame", ev.get("frame"))
        if s is None:
            continue
        e = int(ev.get("end_frame", s) or s)
        pair = [str(x) for x in (ev.get("pair") or [])]
        for f in range(max(int(s), lo), min(e, hi) + 1):
            for p in pair:
                out[p if ctx is None else _canon(ctx, p)].add(f)
    return out


def _contact_onsets(view: VideoView, lo: int, hi: int, merge_gap: int = 3,
                    ctx: Optional["RuleContext"] = None
                    ) -> List[Tuple[Tuple[str, str], int, int]]:
    """``((a, b), start, end)`` merged contact spans overlapping ``[lo, hi]``.

    The detector writes one entry per SAMPLED FRAME on which a pair touches, so entries must be
    merged before an "onset" means anything at all.
    """
    by_pair: Dict[Tuple[str, str], List[List[int]]] = defaultdict(list)
    for ev in (view.cache("contact_detector").get("contact_events") or []):
        if not isinstance(ev, dict):
            continue
        s = ev.get("start_frame", ev.get("frame"))
        if s is None:
            continue
        e = int(ev.get("end_frame", s) or s)
        s = int(s)
        if e < lo or s > hi:
            continue
        pair = [str(x) for x in (ev.get("pair") or [])]
        if ctx is not None:
            pair = [_canon(ctx, x) for x in pair]
        if len(pair) == 2 and pair[0] != pair[1]:
            # a contact between two ids of ONE object is not a contact (§3.3 `_merge_fragments`)
            by_pair[(pair[0], pair[1])].append([s, e])
    out: List[Tuple[Tuple[str, str], int, int]] = []
    for pair, spans in by_pair.items():
        spans.sort()
        merged = [list(spans[0])]
        for s, e in spans[1:]:
            if s - merged[-1][1] <= merge_gap:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        out.extend((pair, s, e) for s, e in merged)
    return out


def _relations_at(view: VideoView, frame: int) -> Set[Tuple[str, str, str]]:
    rows = (view.cache("spatial_relation").get("frame_relations") or {}).get(frame) \
        or (view.cache("spatial_relation").get("frame_relations") or {}).get(str(frame)) or []
    out: Set[Tuple[str, str, str]] = set()
    for e in rows:
        if not isinstance(e, dict):
            continue
        s = canonical_label(norm_label(str(e.get("source_label") or e.get("source") or "")))
        t = canonical_label(norm_label(str(e.get("target_label") or e.get("target") or "")))
        r = str(e.get("relation") or e.get("type") or "").lower()
        if s and t and r:
            out.add((s, r, t))
    return out


def _held_or_contained(view: VideoView, t: TrackView, lo: int, hi: int) -> bool:
    """Is the object held by something, or inside something?  A held object neither hovers nor
    fails to respond: the rules that assume a FREE object do not apply to it."""
    want = t.cls
    for f in range(lo, hi + 1, max(1, (hi - lo) // 4 or 1)):
        for (s, r, o) in _relations_at(view, f):
            if s == want and r in ("held_by", "inside", "in", "contained_in", "on_top_of"):
                return True
    return False


def _is_free(view: VideoView, t: TrackView, lo: int, hi: int) -> bool:
    """§3.3 C4 row / §6.2: free means not ``held_by``, not ``inside``, not of the immovable tier."""
    if tier_of(t.label) == "immovable":
        return False
    return not _held_or_contained(view, t, lo, hi)


def _depth_of(view: VideoView, tid: str, frame: int) -> Optional[float]:
    fd = view.cache("depth_estimator").get("frame_depths") or {}
    row = fd.get(frame) or fd.get(str(frame))
    if not isinstance(row, dict):
        return None
    od = row.get("object_depths") or {}
    v = od.get(tid) or od.get(str(tid))
    if isinstance(v, dict):
        v = v.get("median") or v.get("mean")
    return float(v) if isinstance(v, (int, float)) else None


def _camera_moving(ctx: RuleContext, f0: int, f1: int) -> bool:
    """Did the CAMERA move enough over ``(f0, f1]`` to explain a per-object change?

    ``CameraTrack`` reports two quantities in frame-relative units: ``shift_between`` (image
    displacement in frame diagonals) and ``scale_between`` (a log LINEAR scale step).  When it has
    neither, this returns False — an UNKNOWN camera is not a moving one, and treating it as one
    would let a missing flow cache explain away every artefact.  The corroboration class carries
    that uncertainty instead: without camera evidence a candidate is ``suspected``, never
    ``explained``.
    """
    cam = ctx.camera
    if cam is None or not getattr(cam, "known", False):
        return False
    shift = cam.shift_between(int(f0), int(f1))
    if shift is not None and abs(float(shift)) > float(corr.param(ctx.params, "art_camera_shift_tolerance")):
        return True
    scale = cam.scale_between(int(f0), int(f1))
    if scale is not None and abs(float(scale)) > float(corr.param(ctx.params, "art_camera_scale_tolerance")):
        return True
    return False


# ------------------------------------------------------------------------------------------
# C1 — object permanence
# ------------------------------------------------------------------------------------------


class UnexplainedEntry(AnomalyRule):
    """C1 ``appear`` — a track that begins in the interior of the frame with nothing to explain it.

    Exceptions are the whole point of this rule: an object entering at the border, an object
    emerging from behind an occluder, and a scene-wide tracker loss (a cut, a flash, a pan) all
    produce the same signal and none of them is an anomaly.  ``SceneWitness`` and the occlusion
    test are what separate them, exactly as axis M does.
    """

    name = "artefact.unexplained_entry"
    category, mechanism = "C1", "appear"
    requires = ("object_tracker",)
    exceptions = ("border", "occluder", "scene_wide_loss")
    unit = "count"

    def _interior(self, b: Sequence[float], w: float, h: float, margin: float) -> bool:
        return not (b[0] <= margin * w or b[1] <= margin * h
                    or b[2] >= (1 - margin) * w or b[3] >= (1 - margin) * h)

    def _propose(self, view, ctx, lo, hi, threshold):
        tracks = _subjects(view, ctx, lo, hi, SUBJECT_EXISTENCE)
        if not tracks:
            return []
        w, h = view.geometry()
        margin = float(ctx.p("border_margin", 0.02))
        warm = int(ctx.p("warm_up_frames", 3))
        out: List[Candidate] = []
        for t in tracks:
            f0 = t.frames[0]
            if f0 <= lo + warm:                       # present from the start: not an entry
                continue
            if not self._interior(t.boxes[0], w, h, margin):
                continue                              # exception: border
            occluded = any(_iou_boxes(t.boxes[0], u.boxes[min(range(u.n), key=lambda i: abs(u.frames[i] - f0))])
                           > 0.3 for u in tracks if u is not t and u.n)
            if occluded:
                continue                              # exception: an occluder uncovering
            if ctx.scene_witness is not None and getattr(ctx.scene_witness, "scene_wide", lambda _f: False)(f0):
                continue                              # exception: a scene-wide loss
            out.append(Candidate(self.category, self.mechanism, Span(f0, min(hi, f0 + warm),
                                                                     view.t(f0), view.t(min(hi, f0 + warm))),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("object_tracker", [t.tid], view.t(f0))],
                                 detail={"first_frame": f0}))
        return out


class UnexplainedExit(UnexplainedEntry):
    """C1 ``vanish`` — the same construction on the other end of a track."""

    name = "artefact.unexplained_exit"
    category, mechanism = "C1", "vanish"

    def _propose(self, view, ctx, lo, hi, threshold):
        tracks = _subjects(view, ctx, lo, hi, SUBJECT_EXISTENCE)
        if not tracks:
            return []
        w, h = view.geometry()
        margin = float(ctx.p("border_margin", 0.02))
        warm = int(ctx.p("warm_up_frames", 3))
        out: List[Candidate] = []
        for t in tracks:
            f1 = t.frames[-1]
            if f1 >= hi - warm:
                continue
            if not self._interior(t.boxes[-1], w, h, margin):
                continue
            occluded = any(_iou_boxes(t.boxes[-1], u.boxes[min(range(u.n), key=lambda i: abs(u.frames[i] - f1))])
                           > 0.3 for u in tracks if u is not t and u.n)
            if occluded:
                continue
            if ctx.scene_witness is not None and getattr(ctx.scene_witness, "scene_wide", lambda _f: False)(f1):
                continue
            out.append(Candidate(self.category, self.mechanism,
                                 Span(max(lo, f1 - warm), f1, view.t(max(lo, f1 - warm)), view.t(f1)),
                                 [_entity(t, ctx, "subject", f1)], self.name,
                                 [_eid("object_tracker", [t.tid], view.t(f1))],
                                 detail={"last_frame": f1}))
        return out


def _iou_boxes(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class ClassCountJump(AnomalyRule):
    """C1 ``duplicate`` — the count of same-class interior tracks rises with no border entry.

    The exception that matters is a TRACKER SPLIT: one object the tracker lost and re-found is
    two ids and one object, and axis M's fragment merge is what tells them apart.
    """

    name = "tracker.class_count_jump"
    category, mechanism = "C1", "duplicate"
    requires = ("object_tracker",)
    exceptions = ("occluder_uncovering", "tracker_split")
    unit = "count"

    def _propose(self, view, ctx, lo, hi, threshold):
        tracks = _subjects(view, ctx, lo, hi, SUBJECT_EXISTENCE)
        w, h = view.geometry()
        margin = float(ctx.p("border_margin", 0.02))
        by_class: Dict[str, List[TrackView]] = defaultdict(list)
        for t in tracks:
            by_class[t.cls].append(t)
        out: List[Candidate] = []
        for cls, group in by_class.items():
            if len(group) < 2:
                continue
            group = sorted(group, key=lambda t: t.frames[0])
            for later in group[1:]:
                f0 = later.frames[0]
                if f0 <= lo:
                    continue
                b = later.boxes[0]
                if b[0] <= margin * w or b[2] >= (1 - margin) * w:
                    continue                                   # a border entry is not a duplicate
                # exception: a tracker split — an earlier track of the same class ends where this
                # one begins, at an overlapping position
                split = any(abs(e.frames[-1] - f0) <= int(ctx.p("persist_frames", 3))
                            and _iou_boxes(e.boxes[-1], b) >= 0.3 for e in group if e is not later)
                if split:
                    continue
                alive = [e for e in group if e is not later and e.frames[0] <= f0 <= e.frames[-1]]
                if not alive:
                    continue
                out.append(Candidate(self.category, self.mechanism,
                                     Span(f0, min(hi, f0 + 3), view.t(f0), view.t(min(hi, f0 + 3))),
                                     [_entity(later, ctx, "subject", f0), _entity(alive[0], ctx, "reference", f0)],
                                     self.name, [_eid("object_tracker", [later.tid, alive[0].tid], view.t(f0))],
                                     detail={"class": cls, "n_alive": len(alive) + 1}))
        return out


class IdentityBreak(AnomalyRule):
    """C1 ``identity_swap`` — a track's colour distance to its own first appearance exceeds the
    segment's inter-object distance.

    Luma is removed before the distance is taken, so a global illumination change (the exception)
    cannot produce it: what is left is a change of the object's own chromaticity.
    """

    name = "appearance.identity_break"
    category, mechanism = "C1", "identity_swap"
    requires = ("instance_appearance", "object_tracker")
    exceptions = ("global_illumination_change",)
    unit = "deltaE"

    def _rows(self, view, lo, hi) -> Dict[str, List[Tuple[int, List[float]]]]:
        app = view.cache("instance_appearance")
        luma = {int(k): float(v) for k, v in (app.get("frame_luma") or {}).items()
                if str(k).lstrip("-").isdigit()}
        out: Dict[str, List[Tuple[int, List[float]]]] = {}
        for tid, row in (app.get("tracks") or {}).items():
            if not isinstance(row, dict):
                continue
            series = []
            for f, lab in zip(row.get("frames") or [], row.get("lab_mean") or []):
                if lo <= int(f) <= hi and isinstance(lab, (list, tuple)) and len(lab) >= 3:
                    l = float(lab[0]) - luma.get(int(f), 0.0)     # luma removed
                    series.append((int(f), [l, float(lab[1]), float(lab[2])]))
            if len(series) >= 2:
                out[str(tid)] = sorted(series)
        return out

    def _statistic(self, view, ctx, lo, hi):
        out = []
        for series in self._rows(view, lo, hi).values():
            first = series[0][1]
            out.append(max(_de(first, lab) for _f, lab in series[1:]))
        return out

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        persist = int(ctx.p("persist_frames", 3))
        tracks = {t.tid: t for t in _subjects(view, ctx, lo, hi, SUBJECT_EXISTENCE)}
        out: List[Candidate] = []
        for tid, series in self._rows(view, lo, hi).items():
            t = tracks.get(tid)
            if t is None:
                continue
            first = series[0][1]
            run: List[int] = []
            for f, lab in series[1:]:
                if _de(first, lab) > threshold:
                    run.append(f)
                elif run:
                    if len(run) >= persist:
                        out.append(self._cand(view, ctx, t, run, _de(first, lab)))
                    run = []
            if len(run) >= persist:
                out.append(self._cand(view, ctx, t, run, threshold))
        return out

    def _cand(self, view, ctx, t, run, value):
        f0, f1 = run[0], run[-1]
        return Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                         [_entity(t, ctx, "subject", f0)], self.name,
                         [_eid("instance_appearance", [t.tid], view.t(f0))],
                         detail={"delta_e": round(float(value), 2)}, statistic=float(value))


def _de(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3])))


# ------------------------------------------------------------------------------------------
# C2 — temporal coherence
# ------------------------------------------------------------------------------------------


class ColourInstability(AnomalyRule):
    """C2 ``colour_shift`` — per-step ΔE above the segment's own 95th percentile, per class tier.

    Exceptions: a camera zoom (which changes the sampled pixels of a fixed object) and a contact
    onset within two frames (a real interaction changes an object's visible colour legitimately).
    """

    name = "artefact.colour_instability"
    category, mechanism = "C2", "colour_shift"
    requires = ("instance_appearance",)
    exceptions = ("camera_zoom", "contact_onset")
    unit = "deltaE"

    def _series(self, view, lo, hi):
        app = view.cache("instance_appearance")
        luma = {int(k): float(v) for k, v in (app.get("frame_luma") or {}).items()
                if str(k).lstrip("-").isdigit()}
        for tid, row in (app.get("tracks") or {}).items():
            pts = [(int(f), [float(lab[0]) - luma.get(int(f), 0.0), float(lab[1]), float(lab[2])])
                   for f, lab in zip(row.get("frames") or [], row.get("lab_mean") or [])
                   if lo <= int(f) <= hi and isinstance(lab, (list, tuple)) and len(lab) >= 3]
            if len(pts) >= 2:
                yield str(tid), sorted(pts)

    def _statistic(self, view, ctx, lo, hi):
        return [_de(a[1], b[1]) for _tid, pts in self._series(view, lo, hi)
                for a, b in zip(pts, pts[1:])]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        tracks = {t.tid: t for t in _subjects(view, ctx, lo, hi, SUBJECT_APPEARANCE)}
        contacts = _contact_frames(view, lo, hi, ctx)
        out: List[Candidate] = []
        for tid, pts in self._series(view, lo, hi):
            t = tracks.get(tid)
            if t is None:
                continue
            for a, b in zip(pts, pts[1:]):
                de = _de(a[1], b[1])
                if de <= threshold:
                    continue
                if any(abs(b[0] - cf) <= 2 for cf in contacts.get(tid, ())):
                    continue                                  # exception: contact onset
                if _camera_moving(ctx, a[0], b[0]):
                    continue                                  # exception: camera zoom / motion
                out.append(Candidate(self.category, self.mechanism,
                                     Span(a[0], b[0], view.t(a[0]), view.t(b[0])),
                                     [_entity(t, ctx, "subject", a[0])], self.name,
                                     [_eid("instance_appearance", [tid], view.t(b[0]))],
                                     detail={"delta_e": round(de, 2)}, statistic=de))
        return out


class ShapeInstability(AnomalyRule):
    """C2 ``detail_morph`` — per-step log area / aspect change above the tier's own percentile."""

    name = "artefact.shape_instability"
    category, mechanism = "C2", "detail_morph"
    requires = ("object_tracker",)
    exceptions = ("camera_zoom", "partial_occlusion", "contact_onset")
    unit = "nats"

    def _steps(self, view, ctx, lo, hi):
        for t in _subjects(view, ctx, lo, hi, SUBJECT_APPEARANCE):
            for i in range(1, t.n):
                a, b = t.boxes[i - 1], t.boxes[i]
                aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
                ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                ra = max(1e-6, (a[2] - a[0]) / max(1e-6, a[3] - a[1]))
                rb = max(1e-6, (b[2] - b[0]) / max(1e-6, b[3] - b[1]))
                yield t, t.frames[i - 1], t.frames[i], max(abs(math.log(ab / aa)), abs(math.log(rb / ra)))

    def _statistic(self, view, ctx, lo, hi):
        return [v for _t, _f0, _f1, v in self._steps(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        contacts = _contact_frames(view, lo, hi, ctx)
        out: List[Candidate] = []
        for t, f0, f1, v in self._steps(view, ctx, lo, hi):
            if v <= threshold or _camera_moving(ctx, f0, f1):
                continue
            if any(abs(f1 - cf) <= 2 for cf in contacts.get(t.tid, ())):
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("object_tracker", [t.tid], view.t(f1))],
                                 detail={"log_ratio": round(v, 3)}, statistic=v))
        return out


class LocalFlowIncoherence(AnomalyRule):
    """C2 ``outline_jitter`` — flow inside the mask far above the box's own displacement.

    The object is moving one way and its pixels another: the statistic is the ratio, which is
    scale-free, so the threshold transfers between clips.
    """

    name = "flow.local_incoherence"
    category, mechanism = "C2", "outline_jitter"
    requires = ("optical_flow_estimator", "object_tracker")
    exceptions = ("camera_motion", "contact_onset")
    unit = "ratio"

    def _flow_at(self, view, frame: int) -> Optional[float]:
        fl = view.cache("optical_flow_estimator")
        per = fl.get("frame_flow") or fl.get("per_frame") or {}
        v = per.get(frame) or per.get(str(frame))
        if isinstance(v, dict):
            v = v.get("mean_magnitude") or v.get("magnitude")
        return float(v) if isinstance(v, (int, float)) else None

    def _ratios(self, view, ctx, lo, hi):
        w, _h = view.geometry()
        for t in _subjects(view, ctx, lo, hi, SUBJECT_APPEARANCE):
            for i in range(1, t.n):
                mag = self._flow_at(view, t.frames[i])
                if mag is None:
                    continue
                (x0, y0), (x1, y1) = t.centre(i - 1), t.centre(i)
                disp = math.hypot(x1 - x0, y1 - y0)
                yield t, t.frames[i - 1], t.frames[i], mag / max(disp, 1e-3)

    def _statistic(self, view, ctx, lo, hi):
        return [v for _t, _a, _b, v in self._ratios(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        out: List[Candidate] = []
        for t, f0, f1, v in self._ratios(view, ctx, lo, hi):
            if v <= threshold or _camera_moving(ctx, f0, f1):
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("optical_flow_estimator", [t.tid], view.t(f1))],
                                 detail={"ratio": round(v, 3)}, statistic=v))
        return out


# ------------------------------------------------------------------------------------------
# C3 — material / state
# ------------------------------------------------------------------------------------------


class RigidTierChange(AnomalyRule):
    """C3 ``implausible_deformation`` — a RIGID-tier object whose mask changes shape while its
    depth is stable.

    The depth gate is what makes this a deformation rather than a rotation: an object turning
    towards the camera changes its projected shape and its depth together.  ``applies_when`` is
    the tier: a towel is supposed to change shape.
    """

    name = "shape.rigid_tier_change"
    category, mechanism = "C3", "implausible_deformation"
    requires = ("object_tracker", "depth_estimator")
    exceptions = ("partial_occlusion",)
    unit = "nats"

    def applies_when(self, view, ctx, lo, hi):
        if any(tier_of(t.label) == "rigid" for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS)):
            return True, ""
        return False, "no rigid-tier object in the span"

    def _steps(self, view, ctx, lo, hi):
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            if tier_of(t.label) != "rigid":
                continue
            for i in range(1, t.n):
                f0, f1 = t.frames[i - 1], t.frames[i]
                d0, d1 = _depth_of(view, t.tid, f0), _depth_of(view, t.tid, f1)
                if d0 is None or d1 is None or abs(d1 - d0) > 0.05:
                    continue                                   # the depth moved: not a deformation
                a, b = t.boxes[i - 1], t.boxes[i]
                ra = max(1e-6, (a[2] - a[0]) / max(1e-6, a[3] - a[1]))
                rb = max(1e-6, (b[2] - b[0]) / max(1e-6, b[3] - b[1]))
                yield t, f0, f1, abs(math.log(rb / ra))

    def _statistic(self, view, ctx, lo, hi):
        return [v for _t, _a, _b, v in self._steps(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        out = []
        for t, f0, f1, v in self._steps(view, ctx, lo, hi):
            if v <= threshold:
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("object_tracker", [t.tid], view.t(f1)),
                                  _eid("depth_estimator", [t.tid], view.t(f1))],
                                 detail={"log_aspect_change": round(v, 3)}, statistic=v))
        return out


class MaterialWindowChange(AnomalyRule):
    """C3 ``material_swap`` — the material label of an object changes between windows (G1).

    The exception is the whole reason this rule needs L2: an object being cut, poured or kneaded
    legitimately changes material class, and the L2 tuple in the same window says so.
    """

    name = "material.window_change"
    category, mechanism = "C3", "material_swap"
    requires = ("material_classifier_windows",)
    exceptions = ("structural_or_deform_interaction_in_window",)
    unit = "count"

    def _propose(self, view, ctx, lo, hi, threshold):
        data = view.cache("material_classifier_windows")
        windows = data.get("windows") or []
        exempt: Set[Tuple[str, int]] = set(ctx.p("material_exempt", set()) or set())
        tracks = {t.tid: t for t in _subjects(view, ctx, lo, hi, SUBJECT_APPEARANCE)}
        prev: Dict[str, str] = {}
        out: List[Candidate] = []
        for wi, win in enumerate(windows):
            if not isinstance(win, dict):
                continue
            f0 = int(win.get("start_frame", 0))
            if not (lo <= f0 <= hi):
                continue
            for tid, label in (win.get("materials") or {}).items():
                tid, label = str(tid), str(label)
                was = prev.get(tid)
                prev[tid] = label
                if was is None or was == label:
                    continue
                if (tid, wi) in exempt:
                    continue                                   # exception: an L2 structural/deform tuple
                t = tracks.get(tid)
                if t is None:
                    continue
                f1 = int(win.get("end_frame", f0))
                out.append(Candidate(self.category, self.mechanism,
                                     Span(f0, min(hi, f1), view.t(f0), view.t(min(hi, f1))),
                                     [_entity(t, ctx, "subject", f0)], self.name,
                                     [_eid("material_classifier_windows", [tid], view.t(f0))],
                                     detail={"from": was, "to": label}))
        return out


# ------------------------------------------------------------------------------------------
# C4 — contact / interaction
# ------------------------------------------------------------------------------------------


class StationaryGap(AnomalyRule):
    """C4 ``hover`` — a stationary object with a vertical gap to the nearest support below it.

    The header does the work here.  ``requires``: contact and depth processed AND a support-class
    object DETECTED below the object — without one the rule has not looked at the question at all
    and the instance is unknown mass.  ``applies_when``: the object is not held by anything.
    ``exceptions``: the object is inside another.  The statistic is the gap as a fraction of the
    object's own box height, which is near zero on real footage — hence the 90th percentile.
    """

    name = "contact.stationary_gap"
    category, mechanism = "C4", "hover"
    requires = ("contact_detector", "depth_estimator", "object_tracker")
    exceptions = ("inside_another_object", "occluder_below")
    unit = "ratio"

    def applies_when(self, view, ctx, lo, hi):
        """The expectation holds only for an object that is FREE.

        An object held in a hand or sitting inside a container is supposed to be off the surface,
        so the rule has nothing to say about it — ``not_applicable``, which carries no mass in
        either direction.  That is different from the ``requires`` failure below, where the rule
        could not look at the question at all.
        """
        candidates = [t for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS)
                      if not is_support_class(t.label) and tier_of(t.label) not in ("person", "immovable")]
        if not candidates:
            return False, "no free object in the span to check for support"
        if all(_held_or_contained(view, t, lo, hi) for t in candidates):
            return False, "every candidate object is held or contained"
        return True, ""

    def _support_below(self, t: TrackView, i: int, others: Sequence[TrackView]) -> Optional[Tuple[TrackView, float]]:
        b = t.boxes[i]
        cx = 0.5 * (b[0] + b[2])
        best: Optional[Tuple[TrackView, float]] = None
        for u in others:
            # compare by ID, not by identity: the subject list and the reference list are built
            # per role, so one merged object is two equal TrackView objects across the two
            if u.tid == t.tid or not is_support_class(u.label):
                continue
            j = min(range(u.n), key=lambda k: abs(u.frames[k] - t.frames[i]))
            ub = u.boxes[j]
            if not (ub[0] <= cx <= ub[2]) or ub[1] < b[3]:
                continue                                       # not below, or not under the centre
            gap = (ub[1] - b[3]) / max(1e-6, b[3] - b[1])
            if best is None or gap < best[1]:
                best = (u, gap)
        return best

    def _gaps(self, view, ctx, lo, hi):
        # the SUPPORT POOL is the reference set, never the subject set: the support under the
        # object is what makes the expectation checkable at all, so dropping one would INVENT a
        # hover.  Only the hovering object itself is a subject (see `_subjects`).
        supports = _subjects(view, ctx, lo, hi, SUBJECT_REFERENCE)
        w, _h = view.geometry()
        moving = float(ctx.p("moving_speed", 0.01))
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            speeds = dict(_speeds(t, w, view.fps))
            for i in range(t.n):
                if speeds.get(t.frames[i], 1.0) >= moving:
                    continue
                hit = self._support_below(t, i, supports)
                if hit is None:
                    continue
                yield t, i, hit[0], hit[1]

    def _statistic(self, view, ctx, lo, hi):
        return [g for _t, _i, _s, g in self._gaps(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        fps = max(view.fps, 1e-6)
        min_frames = max(1, int(0.3 * fps))
        contacts = _contact_frames(view, lo, hi, ctx)
        runs: Dict[str, List[Tuple[int, TrackView, TrackView, float]]] = defaultdict(list)
        for t, i, support, gap in self._gaps(view, ctx, lo, hi):
            f = t.frames[i]
            if gap <= threshold or f in contacts.get(t.tid, ()):
                continue
            runs[t.tid].append((f, t, support, gap))
        out: List[Candidate] = []
        for tid, rows in runs.items():
            rows.sort()
            if len(rows) < min_frames:
                continue
            t, support = rows[0][1], rows[0][2]
            if _held_or_contained(view, t, rows[0][0], rows[-1][0]):
                continue                                       # applies_when / exception
            f0, f1 = rows[0][0], rows[-1][0]
            gap = max(r[3] for r in rows)
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0), _entity(support, ctx, "reference", f0)],
                                 self.name,
                                 [_eid("contact_detector", [t.tid, support.tid], view.t(f0)),
                                  _eid("depth_estimator", [t.tid], view.t(f1))],
                                 detail={"gap_ratio": round(gap, 3), "support": support.tid},
                                 statistic=gap))
        return out

    def check_requires(self, view, lo, hi):
        unmet = super().check_requires(view, lo, hi)
        if unmet:
            return unmet
        tracks = _tracks(view, lo, hi)
        if not any(is_support_class(t.label) for t in tracks):
            # the rule needs something to measure the gap TO. Without it the question was never
            # asked, and the span is unknown mass rather than a clean look.
            return "support_class_object:not_detected"
        return None


class OnsetWithoutMotionChange(AnomalyRule):
    """C4 ``no_response`` — a contact onset that changes nothing about a FREE patient.

    ``applies_when`` is the guard r0.1 was missing: the patient must be free (not held, not
    inside, not of the immovable tier) and the cause must carry an impulse.  A spoon touching a
    table changes nothing about the table, and calling that an anomaly would flag every real
    video.  ``exceptions``: the cause decelerates to rest before the contact, and a mass ratio
    that makes the patient effectively immovable.
    """

    name = "contact.onset_without_motion_change"
    category, mechanism = "C4", "no_response"
    requires = ("contact_detector", "motion_estimator", "spatial_relation")
    exceptions = ("cause_decelerates_before_contact", "mass_ratio_exempt", "glancing_contact")
    unit = "ratio"

    def _onsets(self, view, ctx, lo, hi):
        # the CAUSE may be anything that made contact (a reference), but the expectation is about
        # the PATIENT's response, so only a dynamics subject may be one
        tracks = {t.tid: t for t in _subjects(view, ctx, lo, hi, SUBJECT_REFERENCE)}
        patients = {t.tid for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS)}
        w, _h = view.geometry()
        speeds = {tid: dict(_speeds(t, w, view.fps)) for tid, t in tracks.items()}
        latency = float(ctx.p("latency_max_s", 0.5))
        impulse = float(ctx.p("impulse_speed", 0.02))
        n_lat = max(1, int(latency * max(view.fps, 1e-6)))
        for (a, b), s, _e in _contact_onsets(view, lo, hi, ctx=ctx):
            for cause_id, patient_id in ((a, b), (b, a)):
                cause, patient = tracks.get(cause_id), tracks.get(patient_id)
                if cause is None or patient is None or patient_id not in patients:
                    continue
                v_cause = speeds[cause_id].get(s, 0.0)
                if v_cause < impulse:
                    continue                                   # applies_when: an impulse is needed
                if not _is_free(view, patient, s, min(hi, s + n_lat)):
                    continue                                   # applies_when: a free patient
                if patient.mean_area() / max(1e-6, cause.mean_area()) >= float(ctx.p("mass_ratio_exempt", 6.0)):
                    continue                                   # exception
                before = [v for f, v in speeds[patient_id].items() if s - n_lat <= f < s]
                after = [v for f, v in speeds[patient_id].items() if s <= f <= s + n_lat]
                if not after:
                    continue
                dv = abs((sum(after) / len(after)) - (sum(before) / len(before) if before else 0.0))
                yield cause, patient, s, dv / max(v_cause, 1e-6)

    def _statistic(self, view, ctx, lo, hi):
        return [r for _c, _p, _s, r in self._onsets(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        n_lat = max(1, int(float(ctx.p("latency_max_s", 0.5)) * max(view.fps, 1e-6)))
        out = []
        for cause, patient, s, ratio in self._onsets(view, ctx, lo, hi):
            if ratio > threshold:                 # a LOW ratio fires this rule (§3.6, 10th pct)
                continue
            f1 = min(hi, s + n_lat)
            out.append(Candidate(self.category, self.mechanism, Span(s, f1, view.t(s), view.t(f1)),
                                 [_entity(patient, ctx, "patient", s), _entity(cause, ctx, "cause", s)],
                                 self.name,
                                 [_eid("contact_detector", [cause.tid, patient.tid], view.t(s)),
                                  _eid("motion_estimator", [patient.tid], view.t(f1))],
                                 detail={"response_ratio": round(ratio, 4)}, statistic=ratio))
        return out


class HandObjectGap(AnomalyRule):
    """C4 ``phantom_grasp`` — an object moves with the hand while no wrist keypoint is near it."""

    name = "pose.hand_object_gap"
    category, mechanism = "C4", "phantom_grasp"
    requires = ("vitpose_poses", "object_tracker")
    exceptions = ("hand_occluded_by_object",)
    unit = "px"

    def _wrists(self, view, lo, hi) -> Dict[int, List[Tuple[float, float]]]:
        out: Dict[int, List[Tuple[float, float]]] = {}
        for key, persons in (view.cache("vitpose_poses").get("poses") or {}).items():
            try:
                f = int(key)
            except (TypeError, ValueError):
                continue
            if not (lo <= f <= hi):
                continue
            pts = [(float(kp[0]), float(kp[1])) for p in persons or []
                   for kp in (p or {}).get("keypoints") or []
                   if isinstance(kp, (list, tuple)) and len(kp) >= 3 and float(kp[2]) >= 0.3]
            if pts:
                out[f] = pts
        return out

    def _propose(self, view, ctx, lo, hi, threshold):
        wrists = self._wrists(view, lo, hi)
        if not wrists:
            return []
        grasp = float(ctx.p("grasp_px", 24.0))
        moving = float(ctx.p("moving_speed", 0.01))
        w, _h = view.geometry()
        out: List[Candidate] = []
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            if tier_of(t.label) in ("person", "immovable"):
                continue
            speeds = dict(_speeds(t, w, view.fps))
            run: List[int] = []
            for i in range(t.n):
                f = t.frames[i]
                if speeds.get(f, 0.0) < moving or f not in wrists:
                    if run:
                        run = self._flush(view, ctx, t, run, out)
                    continue
                b = t.boxes[i]
                near = any((b[0] - grasp) <= x <= (b[2] + grasp) and (b[1] - grasp) <= y <= (b[3] + grasp)
                           for x, y in wrists[f])
                if near:
                    run = self._flush(view, ctx, t, run, out)
                else:
                    run.append(f)
            self._flush(view, ctx, t, run, out)
        return out

    def _flush(self, view, ctx, t, run, out) -> List[int]:
        if len(run) >= int(ctx.p("persist_frames", 3)):
            f0, f1 = run[0], run[-1]
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("vitpose_poses", [t.tid], view.t(f0))],
                                 detail={"n_frames": len(run)}))
        return []


# ------------------------------------------------------------------------------------------
# C6 — force & motion
# ------------------------------------------------------------------------------------------


class VerticalAccelSign(AnomalyRule):
    """C6 ``antigravity`` — sustained upward acceleration of a free object with no contact.

    Camera-compensated, because a downward pan makes every object in the frame accelerate upward.
    """

    name = "motion.vertical_accel_sign"
    category, mechanism = "C6", "antigravity"
    requires = ("object_tracker", "motion_estimator")
    exceptions = ("camera_motion", "contact_onset", "thrown_object_arc_start")
    unit = "frame_heights_per_s2"

    def _accels(self, view, ctx, lo, hi):
        _w, h = view.geometry()
        fps = max(view.fps, 1e-6)
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            vy: List[Tuple[int, float]] = []
            for i in range(1, t.n):
                dt = (t.frames[i] - t.frames[i - 1]) / fps
                if dt <= 0:
                    continue
                vy.append((t.frames[i], (t.centre(i)[1] - t.centre(i - 1)[1]) / max(h, 1.0) / dt))
            for j in range(1, len(vy)):
                dt = (vy[j][0] - vy[j - 1][0]) / fps
                if dt <= 0:
                    continue
                yield t, vy[j - 1][0], vy[j][0], -(vy[j][1] - vy[j - 1][1]) / dt   # +ve == upward

    def _statistic(self, view, ctx, lo, hi):
        return [a for _t, _f0, _f1, a in self._accels(view, ctx, lo, hi) if a > 0]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        min_steps = int(ctx.p("accel_min_steps", 3))
        contacts = _contact_frames(view, lo, hi, ctx)
        runs: Dict[str, List[Tuple[int, TrackView, float]]] = defaultdict(list)
        for t, f0, f1, a in self._accels(view, ctx, lo, hi):
            if a <= threshold or _camera_moving(ctx, f0, f1) or f1 in contacts.get(t.tid, ()):
                continue
            runs[t.tid].append((f1, t, a))
        out = []
        for _tid, rows in runs.items():
            if len(rows) < min_steps:
                continue
            rows.sort()
            t = rows[0][1]
            if not _is_free(view, t, rows[0][0], rows[-1][0]):
                continue
            f0, f1 = rows[0][0], rows[-1][0]
            peak = max(r[2] for r in rows)
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("motion_estimator", [t.tid], view.t(f0))],
                                 detail={"accel": round(peak, 4), "n_steps": len(rows)}, statistic=peak))
        return out


class SpeedDiscontinuity(AnomalyRule):
    """C6 ``speed_inconsistency`` — |Δv| / max(v) per step, stride-scaled.

    Stride scaling matters: at a stride of 4 the same physical motion produces four times the
    per-step change, and a threshold that ignores it fires on the sampling, not on the video.
    """

    name = "motion.speed_discontinuity"
    category, mechanism = "C6", "speed_inconsistency"
    requires = ("object_tracker",)
    exceptions = ("camera_motion", "contact_onset", "sampling_stride_too_coarse")
    unit = "ratio"

    def applies_when(self, view, ctx, lo, hi):
        stride = view.interval("object_tracker")
        if stride > int(ctx.p("max_stride", 4)):
            return False, f"tracker stride {stride} above max_stride"
        return True, ""

    def _steps(self, view, ctx, lo, hi):
        w, _h = view.geometry()
        scale = corr.sampling_scale(view.interval("object_tracker"), ctx.params)
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            sp = _speeds(t, w, view.fps)
            for (f0, v0), (f1, v1) in zip(sp, sp[1:]):
                peak = max(v0, v1, 1e-6)
                yield t, f0, f1, abs(v1 - v0) / peak / max(scale, 1e-6)

    def _statistic(self, view, ctx, lo, hi):
        return [v for _t, _a, _b, v in self._steps(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        contacts = _contact_frames(view, lo, hi, ctx)
        out = []
        for t, f0, f1, v in self._steps(view, ctx, lo, hi):
            if v <= threshold or _camera_moving(ctx, f0, f1):
                continue
            if any(abs(f1 - cf) <= 2 for cf in contacts.get(t.tid, ())):
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("object_tracker", [t.tid], view.t(f1))],
                                 detail={"ratio": round(v, 3)}, statistic=v))
        return out


# ------------------------------------------------------------------------------------------
# C7 — geometry / collision
# ------------------------------------------------------------------------------------------


class DepthOrderConflict(AnomalyRule):
    """C7 ``interpenetration`` — two boxes overlap while the depth order forbids what is drawn.

    The FARTHER object is visible inside the overlap.  Exceptions: transparent and mesh classes
    (a bottle in front of a hand legitimately shows the hand), and low depth confidence.
    """

    name = "depth.overlap_order_conflict"
    category, mechanism = "C7", "interpenetration"
    requires = ("object_detector", "depth_estimator")
    exceptions = ("transparent_class", "low_depth_confidence")
    unit = "normalised_depth"

    def _conflicts(self, view, ctx, lo, hi):
        # PAIRWISE: the quadratic rule, and the one duplicate merging helps most
        tracks = _subjects(view, ctx, lo, hi, SUBJECT_GEOMETRY)
        iou_min = float(ctx.p("overlap_iou_min", 0.3))
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                if is_transparent(a.label) or is_transparent(b.label):
                    continue
                common = sorted(set(a.frames) & set(b.frames))
                for f in common:
                    ba = a.boxes[a.frames.index(f)]
                    bb = b.boxes[b.frames.index(f)]
                    if _iou_boxes(ba, bb) < iou_min:
                        continue
                    da, db = _depth_of(view, a.tid, f), _depth_of(view, b.tid, f)
                    if da is None or db is None:
                        continue
                    yield a, b, f, abs(da - db)

    def _statistic(self, view, ctx, lo, hi):
        return [g for _a, _b, _f, g in self._conflicts(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        out = []
        for a, b, f, gap in self._conflicts(view, ctx, lo, hi):
            if gap <= threshold:
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f, f, view.t(f), view.t(f)),
                                 [_entity(a, ctx, "subject", f), _entity(b, ctx, "reference", f)],
                                 self.name,
                                 [_eid("depth_estimator", [a.tid, b.tid], view.t(f))],
                                 detail={"depth_gap": round(gap, 4)}, statistic=gap))
        return out


class SizeConstancyBreak(AnomalyRule):
    """C7 ``size_violation`` — an object's projected size changes by more than its depth explains."""

    name = "size.constancy_break"
    category, mechanism = "C7", "size_violation"
    requires = ("object_tracker", "depth_estimator")
    exceptions = ("camera_zoom", "partial_occlusion")
    unit = "ratio"

    def _steps(self, view, ctx, lo, hi):
        for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS):
            for i in range(1, t.n):
                f0, f1 = t.frames[i - 1], t.frames[i]
                d0, d1 = _depth_of(view, t.tid, f0), _depth_of(view, t.tid, f1)
                if not d0 or not d1 or d0 <= 0 or d1 <= 0:
                    continue
                a0 = max(1e-6, (t.boxes[i - 1][2] - t.boxes[i - 1][0]) * (t.boxes[i - 1][3] - t.boxes[i - 1][1]))
                a1 = max(1e-6, (t.boxes[i][2] - t.boxes[i][0]) * (t.boxes[i][3] - t.boxes[i][1]))
                # projected area scales as 1/depth^2: the residual is what depth does NOT explain
                yield t, f0, f1, abs(math.log((a1 / a0) * (d1 / d0) ** 2))

    def _statistic(self, view, ctx, lo, hi):
        return [v for _t, _a, _b, v in self._steps(view, ctx, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        out = []
        for t, f0, f1, v in self._steps(view, ctx, lo, hi):
            if v <= threshold or _camera_moving(ctx, f0, f1):
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(t, ctx, "subject", f0)], self.name,
                                 [_eid("depth_estimator", [t.tid], view.t(f1))],
                                 detail={"log_residual": round(v, 3)}, statistic=v))
        return out


class TopologyIllegalTransition(AnomalyRule):
    """C7 ``topological_jump`` — a spatial relation changes to one the RCC neighbourhood graph
    says it cannot reach in one step (disjoint -> contains without passing through overlap).

    The stride exception is real: at a coarse stride an object legitimately passes through the
    intermediate state between two samples, and the rule would fire on the sampling.
    """

    name = "topology.cng_illegal_transition"
    category, mechanism = "C7", "topological_jump"
    requires = ("spatial_relation",)
    exceptions = ("stride_too_coarse",)
    unit = "count"

    #: adjacency in the RCC conceptual neighbourhood graph: what a pair may become in ONE step
    CNG: Dict[str, Set[str]] = {
        "disjoint": {"disjoint", "touching", "near"},
        "touching": {"touching", "disjoint", "overlapping", "near"},
        "near": {"near", "disjoint", "touching"},
        "overlapping": {"overlapping", "touching", "inside", "contains"},
        "inside": {"inside", "overlapping"},
        "contains": {"contains", "overlapping"},
    }

    def applies_when(self, view, ctx, lo, hi):
        stride = view.interval("spatial_relation")
        if stride > int(ctx.p("max_stride", 4)):
            return False, f"relation stride {stride} above max_stride"
        return True, ""

    def _propose(self, view, ctx, lo, hi, threshold):
        tracks = {t.cls: t for t in _subjects(view, ctx, lo, hi, SUBJECT_DYNAMICS)}
        frames = sorted(f for f in range(lo, hi + 1) if view.processed("spatial_relation", f))
        prev: Dict[Tuple[str, str], str] = {}
        out: List[Candidate] = []
        for f in frames:
            cur: Dict[Tuple[str, str], str] = {}
            for (s, r, o) in _relations_at(view, f):
                cur[(s, o)] = r
            for key, rel in cur.items():
                was = prev.get(key)
                if was is None or was == rel:
                    continue
                allowed = self.CNG.get(was)
                if allowed is None or rel in allowed or rel not in self.CNG:
                    continue
                a, b = tracks.get(key[0]), tracks.get(key[1])
                ents = [e for e in (_entity(a, ctx, "subject", f) if a else None,
                                    _entity(b, ctx, "reference", f) if b else None) if e]
                if not ents:
                    continue
                out.append(Candidate(self.category, self.mechanism, Span(f, f, view.t(f), view.t(f)),
                                     ents, self.name,
                                     [_eid("spatial_relation", list(key), view.t(f))],
                                     detail={"from": was, "to": rel}))
            prev = cur
        return out


class LimbLengthBreak(AnomalyRule):
    """C7 ``impossible_pose`` — a limb's projected length changes by more than depth explains.

    The exception is foreshortening, inferred from the two joints' own depth difference: a limb
    rotating about its own axis shortens in projection without anything being wrong.
    """

    name = "pose.limb_length_break"
    category, mechanism = "C7", "impossible_pose"
    requires = ("vitpose_poses", "depth_estimator")
    exceptions = ("foreshortening",)
    unit = "ratio"

    #: COCO-17 limb pairs whose length is (roughly) rigid
    LIMBS: Tuple[Tuple[int, int], ...] = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15),
                                          (12, 14), (14, 16))

    def _lengths(self, view, lo, hi):
        per = view.cache("vitpose_poses").get("poses") or {}
        series: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for key, persons in per.items():
            try:
                f = int(key)
            except (TypeError, ValueError):
                continue
            if not (lo <= f <= hi) or not persons:
                continue
            kps = (persons[0] or {}).get("keypoints") or []
            for a, b in self.LIMBS:
                if len(kps) <= max(a, b):
                    continue
                ka, kb = kps[a], kps[b]
                if float(ka[2]) < 0.3 or float(kb[2]) < 0.3:
                    continue
                series[(a, b)].append((f, math.hypot(float(kb[0]) - float(ka[0]),
                                                     float(kb[1]) - float(ka[1]))))
        for limb, pts in series.items():
            pts.sort()
            for (f0, l0), (f1, l1) in zip(pts, pts[1:]):
                if l0 <= 1e-6:
                    continue
                yield limb, f0, f1, abs(math.log(max(l1, 1e-6) / l0))

    def _statistic(self, view, ctx, lo, hi):
        return [v for _l, _a, _b, v in self._lengths(view, lo, hi)]

    def _propose(self, view, ctx, lo, hi, threshold):
        if threshold is None:
            return []
        person = next((t for t in _subjects(view, ctx, lo, hi, SUBJECT_GEOMETRY)
                       if tier_of(t.label) == "person"), None)
        if person is None:
            return []
        out = []
        for limb, f0, f1, v in self._lengths(view, lo, hi):
            if v <= threshold:
                continue
            out.append(Candidate(self.category, self.mechanism, Span(f0, f1, view.t(f0), view.t(f1)),
                                 [_entity(person, ctx, "subject", f0)], self.name,
                                 [_eid("vitpose_poses", [f"limb{limb[0]}-{limb[1]}"], view.t(f1))],
                                 detail={"limb": list(limb), "log_change": round(v, 3)}, statistic=v))
        return out


# ------------------------------------------------------------------------------------------
# Registry and corroboration
# ------------------------------------------------------------------------------------------

RULES: Tuple[AnomalyRule, ...] = (
    UnexplainedEntry(), UnexplainedExit(), ClassCountJump(), IdentityBreak(),
    ColourInstability(), ShapeInstability(), LocalFlowIncoherence(),
    RigidTierChange(), MaterialWindowChange(),
    StationaryGap(), OnsetWithoutMotionChange(), HandObjectGap(),
    VerticalAccelSign(), SpeedDiscontinuity(),
    DepthOrderConflict(), SizeConstancyBreak(), TopologyIllegalTransition(), LimbLengthBreak(),
)

RULES_BY_NAME: Dict[str, AnomalyRule] = {r.name: r for r in RULES}

#: the rules whose thresholds come from a bank percentile (§3.6). Anything not here fires on a
#: definition rather than on a distribution, and needs no bank.
CALIBRATED_RULES: Tuple[str, ...] = tuple(r.name for r in RULES if r.calibrated)


def corroborate(candidate: Candidate, view: VideoView, ctx: RuleContext) -> Tuple[str, Dict[str, Any]]:
    """``confirmed`` / ``suspected`` / ``explained`` with camera and depth compensation (§0.2 rule 4).

    ``explained`` candidates are dropped before the MLLM ever sees them and counted in the record,
    so the MLLM's time is spent on the other two.
    """
    f0, f1 = candidate.span.start_frame, candidate.span.end_frame
    # an EMPTY CameraTrack is not camera evidence: `known` is False when neither shift nor scale
    # was recovered, and a candidate that could not be compensated is `suspected`, not `confirmed`
    camera_known = bool(getattr(ctx.camera, "known", False))
    moving = _camera_moving(ctx, f0, f1)
    witnesses = len([t for t in _tracks(view, f0, f1)]) if candidate.category == "C1" else 0
    detail: Dict[str, Any] = {"camera_known": camera_known, "scene_witnesses": witnesses,
                              "explained_by": None}
    if moving and candidate.category in ("C2", "C6", "C7"):
        detail["explained_by"] = "camera_motion"
        return corr.EXPLAINED, detail
    if candidate.category == "C1" and witnesses == 0:
        detail["explained_by"] = "scene_wide_loss"
        return corr.EXPLAINED, detail
    return (corr.CONFIRMED if camera_known else corr.SUSPECTED), detail


def to_annotation(candidate: Candidate, view: VideoView, ctx: RuleContext, index: int,
                  region: str) -> AnomalyAnnotation:
    cls, detail = corroborate(candidate, view, ctx)
    return AnomalyAnnotation(
        anomaly_id=f"A-{view.video_id}-{index:03d}", category=candidate.category,
        mechanism=candidate.mechanism, region=region, span=candidate.span,
        entities=list(candidate.entities),
        description=f"{candidate.proposer_check}: " + ", ".join(f"{k}={v}" for k, v in candidate.detail.items()),
        evidence=list(candidate.raw_evidence), lineage=merge_lineage(candidate.lineage),
        proposer=PROPOSER_TOOL, proposer_check=candidate.proposer_check,
        corroboration=cls, corroboration_detail=detail)


def _coalesce_key(c: Candidate) -> Tuple:
    """What makes two candidates the SAME ongoing defect rather than two defects.

    Mechanism plus the identity of the entities involved (order-insensitive: a rule that names a
    subject and a reference is describing one relation, not two).
    """
    ents = tuple(sorted({(e.kind, e.id) for e in c.entities}))
    return (c.category, c.mechanism, c.proposer_check, ents)


def coalesce(candidates: Sequence[Candidate], gap_frames: int = 6) -> List[Candidate]:
    """Merge a RUN of per-frame proposals into the one defect it describes (§0.3 rule 9).

    Many rules test a predicate frame by frame and emit ``Span(f, f, ...)`` on every frame that
    fails.  A defect lasting 41 frames therefore arrived as 41 candidates, and `dedup` could not
    join them: `same_defect` requires ``span.iou >= 0.3``, and two adjacent single-frame spans
    have an IoU of zero.  The consequences were not confined to bookkeeping -- one continuous
    defect cast dozens of votes (against §7.4's "one judgement, one vote"), the thousands of
    duplicates starved the `l1.max_candidates` cap so that ~99% of a long video's candidates were
    `omitted`, which drove every bound to [0, 1], and each discarded duplicate still cost a
    rendered evidence grid.

    Two candidates join when they share `_coalesce_key` and their frame ranges touch or are
    separated by at most ``gap_frames`` -- a predicate that dips for a few frames and returns is
    still one event, not two.

    The merged record keeps the PEAK candidate's statistic and detail (the most extreme moment is
    the defensible representative of the run), the union of the spans, and a bounded, evenly
    spaced sample of the evidence ids, with the true count recorded in ``detail``.
    """
    if not candidates:
        return []
    groups: Dict[Tuple, List[Candidate]] = {}
    order: List[Tuple] = []
    for c in candidates:
        k = _coalesce_key(c)
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(c)

    out: List[Candidate] = []
    for k in order:
        run: List[Candidate] = []
        for c in sorted(groups[k], key=lambda x: (x.span.start_frame, x.span.end_frame)):
            if run and c.span.start_frame <= run[-1].span.end_frame + gap_frames:
                run.append(c)
                continue
            if run:
                out.append(_fuse(run))
            run = [c]
        if run:
            out.append(_fuse(run))
    out.sort(key=lambda c: (c.span.start_frame, c.mechanism))
    return out


def _fuse(run: List[Candidate]) -> Candidate:
    """One candidate from a temporally contiguous run of the same defect."""
    if len(run) == 1:
        return run[0]
    lo = min(c.span.start_frame for c in run)
    hi = max(c.span.end_frame for c in run)
    t0 = min(c.span.start_s for c in run)
    t1 = max(c.span.end_s for c in run)

    def _mag(c: Candidate) -> float:
        return abs(c.statistic) if c.statistic is not None else float("-inf")

    peak = max(run, key=_mag)

    # every eid the run cited, thinned to a bounded, evenly spaced sample so a long run does not
    # hand the confirmation prompt hundreds of citations
    eids: List[str] = []
    seen = set()
    for c in run:
        for e in c.raw_evidence:
            if e not in seen:
                seen.add(e)
                eids.append(e)
    if len(eids) > _MAX_FUSED_EVIDENCE:
        step = len(eids) / float(_MAX_FUSED_EVIDENCE)
        eids = [eids[min(len(eids) - 1, int(i * step))] for i in range(_MAX_FUSED_EVIDENCE)]

    ents: List[EntityRef] = []
    keys = set()
    for c in run:
        for e in c.entities:
            if e.key() not in keys:
                keys.add(e.key())
                ents.append(e)

    detail = dict(peak.detail)
    detail["n_merged"] = len(run)
    detail["n_evidence"] = len(seen)
    lineage: List[str] = []
    for c in run:
        for item in c.lineage:
            if item not in lineage:
                lineage.append(item)
    return Candidate(peak.category, peak.mechanism, Span(lo, hi, t0, t1), ents,
                     peak.proposer_check, eids, lineage, detail, peak.statistic)


def run_rules(view: VideoView, ctx: RuleContext, lo: int, hi: int, region: str,
              rules: Sequence[AnomalyRule] = RULES) -> Tuple[List[AnomalyAnnotation], List[RuleOutcome]]:
    """Every rule over one region.  Returns the surviving candidates and the per-rule outcomes.

    The outcomes are kept because they are the only place an ``unobservable`` rule is recorded:
    a rule that could not look produced no candidate, and without this list the span would look
    clean rather than unknown.  The same applies one level down, per ENTITY: ``ctx.subject_ledger``
    is the only place an entity the rules declined is recorded, and the entities it lists under
    ``unobservable`` must reach ``scores.build_exposures(unmatched=...)`` — see ``_subjects``.
    """
    annotations: List[AnomalyAnnotation] = []
    outcomes: List[RuleOutcome] = []
    idx = 0
    for rule in rules:
        outcome = rule.run(view, ctx, lo, hi)
        kept: List[Candidate] = []
        for c in outcome.candidates:
            cls, _detail = corroborate(c, view, ctx)
            if cls == corr.EXPLAINED:
                outcome.n_explained += 1
                continue
            kept.append(c)
        # one defect, one candidate: a rule that tests a predicate per frame emits a run of
        # single-frame proposals that `dedup` cannot join (IoU of adjacent points is zero)
        kept = coalesce(kept, gap_frames=max(1, int(round(0.2 * max(view.fps, 1.0)))))
        # the merged object's absorbed ids go back on the candidate, so every cell the un-merged
        # rules would have covered still carries its mass (§8.1)
        kept = _expand_members(kept, ctx)
        outcome.candidates = kept
        outcomes.append(outcome)
        for c in kept:
            idx += 1
            annotations.append(to_annotation(c, view, ctx, idx, region))
    return annotations, outcomes
