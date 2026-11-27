"""
Layer 1 — anomaly annotation: the two proposers and the confirmation protocol (§3).

Phase 1 in order (§9.1): tool candidates -> corroboration -> MLLM window scan -> reconcile
provisional entities -> dedup -> confirmation looks -> precedence.

Three things this module is careful about.

**A candidate the caps stopped is ``omitted``, not absent.**  ``l1.max_candidates`` ranks
candidates by corroboration and then by proposer agreement and confirms that many; the rest keep
their proposed severity and enter the UPPER bound of the anomaly rate as ``U_c`` (§8.1).  Before
r0.2 a cap silently removed the candidate, which meant a tighter budget produced a better score.

**Corroboration and confirmation are independent axes.**  A ``suspected`` tool candidate that
both looks confirm is ``confirmed_by_looks``; a ``confirmed`` tool candidate that both looks
reject is ``rejected_by_looks`` and does not count.  The four-cell tally per category is reported
because it is the direct measure of what each proposer is worth.

**Rejected and ungrounded candidates are kept.**  They are the agreement study's material and the
proposer audit's; deleting them would leave no way to tell a channel that proposes ten defects and
gets one right from one that proposes one and gets it right.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic import evidence as ev
from evaluation.agentic_pro.anomaly_rules import RULES, RuleContext, RuleOutcome, run_rules
from evaluation.agentic_pro.execution import CapLedger
from evaluation.agentic_pro.mllm import CallSpec, LookRequest, ProModel, blind_single
from evaluation.agentic_pro.records import (
    OBSERVED, OMITTED, PROPOSER_BOTH, PROPOSER_MLLM, STATUS_CONFIRMED, STATUS_OMITTED,
    STATUS_REJECTED, STATUS_UNGROUNDED, STATUS_UNRESOLVED, UNOBSERVABLE, UNRESOLVED,
    AnomalyAnnotation, Look,
)
from evaluation.agentic_pro.taxonomy import (
    CATEGORIES, GroundingError, Taxonomy, TrackInventory, dedup, load_taxonomy,
    parse_scan_proposal, reconcile_provisional, stamp_extent,
)
from evaluation.agentic_pro.video import VideoView
from evaluation.scoring.artefact_corroboration import CONFIRMED, EXPLAINED, SUSPECTED

logger = logging.getLogger(__name__)

ANNOTATION_VERSION = "agentic_pro_annotation_v1"


@dataclass
class ScanWindow:
    """One window the L1 scan is run over — the SAME windows Layer 2 uses (§3.4)."""

    window_id: str
    lo: int
    hi: int
    frames: List[int] = field(default_factory=list)
    grid: Optional[Path] = None
    facts: str = ""
    shown: Set[str] = field(default_factory=set)
    processed: bool = True


@dataclass
class AnnotationResult:
    """Everything Phase 1 produced, including what it could not settle."""

    annotations: List[AnomalyAnnotation] = field(default_factory=list)
    rule_outcomes: List[RuleOutcome] = field(default_factory=list)
    tally: Dict[str, Dict[str, int]] = field(default_factory=dict)
    ungrounded: int = 0
    n_explained: int = 0
    #: windows the MLLM scan was asked about, and how many it actually ANSWERED in schema.
    #: A silent judge returns `{}` to every window and proposes nothing, which is indistinguishable
    #: from a clean clip unless the two are counted apart — and "the scan found nothing" is what
    #: certifies a zero noise floor.
    n_scan_windows: int = 0
    n_scan_answered: int = 0

    @property
    def scan_ran(self) -> bool:
        """Did the MLLM proposer actually look?  No windows at all is not a clean look either."""
        return self.n_scan_windows > 0 and self.n_scan_answered > 0

    @property
    def confirmed(self) -> List[AnomalyAnnotation]:
        return [a for a in self.annotations if a.status == STATUS_CONFIRMED]

    @property
    def pending(self) -> List[AnomalyAnnotation]:
        """``unresolved`` / ``omitted``: the ``U_c`` mass of §8.1."""
        return [a for a in self.annotations if a.status in (STATUS_UNRESOLVED, STATUS_OMITTED)]

    def to_dict(self) -> Dict[str, Any]:
        return {"n": len(self.annotations), "n_confirmed": len(self.confirmed),
                "n_pending": len(self.pending), "n_ungrounded": self.ungrounded,
                "n_explained": self.n_explained,
                "n_scan_windows": self.n_scan_windows, "n_scan_answered": self.n_scan_answered,
                "scan_ran": self.scan_ran,
                "proposer_confirmation_tally": dict(self.tally),
                "rules": [o.to_dict() for o in self.rule_outcomes],
                "version": ANNOTATION_VERSION}


# ------------------------------------------------------------------------------------------
# Proposer 2 — the MLLM window scan
# ------------------------------------------------------------------------------------------


def scan_windows(model: ProModel, view: VideoView, windows: Sequence[ScanWindow],
                 inventory: TrackInventory, *, taxonomy: Optional[Taxonomy] = None,
                 iou_min: float = 0.3, max_reask: int = 1, enabled: bool = True
                 ) -> Tuple[List[AnomalyAnnotation], int, int, int]:
    """``(annotations, ungrounded, n_asked, n_answered)``.

    ``n_answered`` counts windows whose response was in schema — a ``proposals`` LIST, empty or
    not.  A model that returns nothing to every window proposes nothing, exactly as a model that
    looked and saw nothing does; only this count tells them apart, and the difference decides
    whether a zero noise floor was measured or assumed.

    A proposal that fails the parser's concreteness requirements is re-asked ONCE; a second
    failure is recorded as ``ungrounded`` and excluded from scoring (§0.3 rule 8).  It is not
    repaired, because a repaired annotation is the repairer's, not the annotator's, and the
    agreement study would then be measuring the repair.
    """
    tax = taxonomy or load_taxonomy()
    out: List[AnomalyAnnotation] = []
    ungrounded = 0
    index = 0
    n_asked = n_answered = 0
    if not enabled:
        # The scan is DISABLED, which is not the same as a scan that answered nothing: `n_asked`
        # stays 0, so `floor_distribution`'s per-category `measured` map sees that this proposer
        # never looked and the categories only it can raise stay UNMEASURED rather than clean.
        logger.info("%s: the L1 MLLM window scan is disabled for this run; tool rules are the "
                    "only L1 proposer and no category is certified by its silence", view.video_id)
        return out, 0, 0, 0
    # One batch for every processed window: the scan calls are independent, share a seed and all
    # carry an image, so `call_many` groups them into `max_batch`-wide chunks.  The RE-ASK below
    # stays sequential — it is conditioned on the failure it answers, and it is rare.
    usable = [w for w in windows if w.processed]   # an unprocessed window is unknown mass, not a scan
    payloads = model.call_many([
        CallSpec("l1_scan", "scan", image=w.grid,
                 kw={"window_id": w.window_id, "start_s": f"{view.t(w.lo):.2f}",
                     "end_s": f"{view.t(w.hi):.2f}", "n": len(w.frames), "facts": w.facts,
                     "taxonomy_table": tax.render_table(), "inventory": inventory.render()})
        for w in usable])
    for win, payload in zip(usable, payloads):
        region = view.region_of(win.lo)
        n_asked += 1
        if not _scan_answered(payload):
            logger.info("window %s: the scan did not answer in schema", win.window_id)
            continue
        n_answered += 1
        proposals = payload.get("proposals") or []
        for raw in proposals:
            for attempt in range(max_reask + 1):
                try:
                    index += 1
                    ann = parse_scan_proposal(raw, inventory, video_id=view.video_id, index=index,
                                              region=region, fps=view.fps,
                                              timeline_span=(win.lo, win.hi), shown_eids=win.shown,
                                              taxonomy=tax, iou_min=iou_min)
                except GroundingError as e:
                    index -= 1
                    if attempt >= max_reask:
                        ungrounded += 1
                        logger.info("window %s: proposal dropped as ungrounded (%s)", win.window_id, e)
                        break
                    raw = _reask(model, win, raw, str(e), inventory, tax) or raw
                    continue
                if not tax.may_propose(ann.category, PROPOSER_MLLM):
                    # C5 is raised through L3 links and the L4 pre-checks, never by the scan: the
                    # scan cannot see an ORDER, only a moment.
                    logger.debug("window %s: %s is not MLLM-proposable; dropped", win.window_id, ann.category)
                    index -= 1
                    break
                out.append(ann)
                break
    return out, ungrounded, n_asked, n_answered


def _scan_answered(payload: Dict[str, Any]) -> bool:
    """Was the scan response in schema?  ``proposals`` must be a LIST — empty is a real answer."""
    if not isinstance(payload, dict) or not payload:
        return False
    raw = payload.get("proposals", None)
    if not isinstance(raw, list):
        return False
    return all(isinstance(r, dict) for r in raw)


def _reask(model: ProModel, win: ScanWindow, raw: Dict[str, Any], why: str,
           inventory: TrackInventory, tax: Taxonomy) -> Optional[Dict[str, Any]]:
    """One re-ask, naming what was missing.  The prompt is unchanged; only the complaint is new."""
    payload = model.call("l1_scan", "scan", image=win.grid, window_id=win.window_id,
                         facts=win.facts + f"\n\n(A previous answer was rejected: {why}. "
                                           f"Give the missing information or omit the proposal.)",
                         n=len(win.frames), taxonomy_table=tax.render_table(),
                         inventory=inventory.render(), start_s="", end_s="")
    props = payload.get("proposals") or []
    return props[0] if props else None


# ------------------------------------------------------------------------------------------
# §3.5 — confirmation
# ------------------------------------------------------------------------------------------


def _weight_of(a: AnomalyAnnotation, weights: Optional[Dict[str, float]],
               default: float = 0.2) -> float:
    """The salience of the entity this candidate is about, on the TRACK-keyed scale that
    `RuleContext.inventory_weights` and `stamp_extent` both use."""
    if not weights:
        return default
    return max((weights.get(e.id, default) for e in a.entities), default=default)


def _rank_key(a: AnomalyAnnotation,
              weights: Optional[Dict[str, float]] = None) -> Tuple[int, int, float, int, float]:
    """Candidates are confirmed in order: corroboration, proposer agreement (§9.2), then how
    much SCORED MASS the candidate carries -- entity salience first, then extent, then duration.

    A ``confirmed`` candidate both proposers raised is the best use of a look; a ``suspected``
    candidate one channel raised is the worst.  The cap therefore spends the budget where a look
    is most likely to settle something.

    Mass is the third key because of what the cap does to the SCORE.  Every candidate the cap
    omits keeps its full mass in the gap between the conservative and the optimistic bound, so
    spending the budget on the heaviest candidates is what makes the reported interval as narrow
    as the budget allows.

    Entity weight is used rather than ``extent`` because extent has only three tiers and
    saturates: §2.3 gives extent 3 to anything lasting a second, whatever it is attached to.
    Ranking on it would have kept the very behaviour this ordering exists to stop -- on the first
    GPU run the tie among equally-corroborated tool candidates fell through to DURATION, every
    one of the twelve looks went to a long-lived background track (a building, a patch of grass,
    a mis-split object fragment the tracker held for the whole clip), and all twelve came back
    `rejected`.  The weights separate those cleanly: a participant scores ~0.5-0.9 where a
    background fragment scores ~0.18.

    ``weights`` is optional only so that a caller without an inventory still gets a total order;
    when it is absent every candidate takes the same default and the key degrades to the old
    (corroboration, agreement, extent, duration) ordering.
    """
    corro = {CONFIRMED: 0, SUSPECTED: 1, EXPLAINED: 2}.get(a.corroboration, 1)
    agreement = 0 if a.proposer == PROPOSER_BOTH else 1
    return (corro, agreement, -_weight_of(a, weights), -int(a.extent or 0),
            -a.span.duration_s)


def select_candidates(annotations: Sequence[AnomalyAnnotation],
                      max_candidates: int = 12,
                      weights: Optional[Dict[str, float]] = None) -> List[AnomalyAnnotation]:
    """The candidates `confirm` will keep, in its order, WITHOUT touching the cap ledger.

    `confirm` ranks and caps, then looks at the grid of each survivor.  A caller that renders a
    grid for every candidate first therefore pays for evidence it is about to discard -- on a
    long video with thousands of per-frame proposals that was ~99% of the rendering cost.  This
    is the same pure ranking `confirm` applies, offered ahead of time so the caller can render
    only the survivors.  `confirm` still re-applies the cap itself (that is where the ledger and
    the `omitted` stamps belong); given the same inputs it selects exactly this set.
    """
    return sorted(annotations, key=lambda x: _rank_key(x, weights))[:max(0, int(max_candidates))]


def confirm(model: ProModel, view: VideoView, annotations: Sequence[AnomalyAnnotation],
            grids: Dict[str, Path], facts: Dict[str, str], shown: Dict[str, Set[str]],
            *, taxonomy: Optional[Taxonomy] = None, max_candidates: int = 12,
            max_looks: int = 3, seeds: Sequence[int] = (0, 1, 2),
            ledger: Optional[CapLedger] = None,
            require_grid: bool = True,
            entity_weights: Optional[Dict[str, float]] = None) -> List[AnomalyAnnotation]:
    """Two blind looks per candidate; a third only on ``unresolved`` (§3.5).

    ``confirmed`` when both looks name the same mechanism FAMILY on the same entity; ``rejected``
    when both say ``none``; ``unresolved`` otherwise.  An unresolved candidate keeps its proposed
    severity and enters the upper bound — it does not disappear.
    """
    tax = taxonomy or load_taxonomy()
    ledger = ledger or CapLedger()
    ordered = sorted(annotations, key=lambda x: _rank_key(x, entity_weights))
    kept, dropped = ledger.take("l1.max_candidates", ordered, max_candidates)
    for a in dropped:
        a.status, a.evidence_status = STATUS_OMITTED, OMITTED
        a.unobservable_reason = "cap:l1.max_candidates"
    # Every candidate's question is built FIRST, then asked in one batch per look index.  The
    # confirmation protocol is unchanged by that: `looks_many` is look-major precisely so each
    # look index keeps its own seed (§3.5), and with a backend that cannot batch it degrades to
    # the same calls `looks` would have made, in a different order.  Two looks over 29-64
    # candidates is the widest naturally-occurring batch in the pipeline and the reason L1
    # confirmation dominates the budget: 385-477 of every cell's calls on job 72160.
    askable: List[Tuple[AnomalyAnnotation, LookRequest]] = []
    for a in kept:
        family = tax.mechanism_family(a.mechanism)
        entity = a.entities[0].label if a.entities else "the object"
        key = a.anomaly_id
        grid = grids.get(key)
        if require_grid and grid is None:
            # §3.5 asks for a grid over the candidate's span with the participant crops and the
            # candidate's own entity crop.  Asking a VISUAL question through a text-only call is
            # not a weaker version of that protocol — it is a different one, and its answer must
            # not be recorded as a confirmation.  Unavailable evidence is an explicit state.
            a.status, a.evidence_status = STATUS_UNRESOLVED, UNOBSERVABLE
            a.unobservable_reason = "no evidence grid could be rendered for this candidate"
            continue
        askable.append((a, LookRequest(grid=grid, mechanism_family=family,
                                       mechanisms=tax.mechanisms_of(family), entity=entity,
                                       facts=facts.get(key, ""), span_s=a.span.duration_s,
                                       n_frames=max(1, a.span.n_frames),
                                       shown=shown.get(key, set()))))
    if askable:
        for (a, _req), looks in zip(askable, model.looks_many(2, seeds, [r for _a, r in askable])):
            a.looks = looks
            _settle(a, tax)
        if max_looks > 2:
            # The third look is a SECOND batch over whoever is still unresolved, not a per
            # candidate round trip.  It is conditioned on the first two, so it cannot be merged
            # into them; batching it is the only saving available.
            again = [(a, r) for a, r in askable if a.status == STATUS_UNRESOLVED]
            if again:
                for (a, _req), looks in zip(
                        again, model.looks_many(1, seeds[2:] or seeds, [r for _a, r in again])):
                    a.looks.extend(looks)
                    _settle(a, tax)
    return list(annotations)


def _entity_aliases(a: AnomalyAnnotation) -> Set[str]:
    """Every name a look could legitimately use for this candidate's entities."""
    out: Set[str] = set()
    for e in a.entities:
        for name in (e.id, e.label, e.participant):
            if name:
                out.add(str(name).strip().lower())
    return out


def _names_the_entity(look: Look, aliases: Set[str]) -> bool:
    """Did this look say the mechanism is on the candidate's OBJECT?

    §3.5 requires agreement on the mechanism family *and on the same entity*.  Without the second
    half, two looks that both say "hover" about two different objects confirm a defect neither of
    them saw — and the annotation then carries a participant that no reading supports, which is
    what `stamp_impact` and the L5 object-sensitive match both key on.

    A look that names no entity at all is not counted as agreeing.
    """
    named = {str(x).strip().lower() for x in look.entities if str(x).strip()}
    if not named:
        return False
    if named & aliases:
        return True
    # a look may answer with a label where the candidate carries a track id, or vice versa
    return any(any(alias in n or n in alias for alias in aliases) for n in named)


def _settle(a: AnomalyAnnotation, tax: Taxonomy) -> None:
    """§3.5.  ``confirmed`` needs THREE things to agree, not one.

    r0.3 checked only the mechanism family.  A confirmation now also requires that both looks
    named the candidate's entity and that each cited at least one eid it was actually shown —
    the citation rule the system prompt states and that nothing enforced.
    """
    usable = [l for l in a.looks if l.reading]
    readings = [l.reading for l in usable]
    if len(readings) < 2:
        a.status, a.evidence_status = STATUS_UNRESOLVED, UNRESOLVED
        a.unobservable_reason = "fewer than two usable looks"
        return

    families = {tax.mechanism_family(r) if r != "none" else "none" for r in readings}
    if families == {"none"}:
        a.status, a.evidence_status = STATUS_REJECTED, OBSERVED
        a.outcome = "absent"                     # the looks LOOKED and found nothing: known_empty
        return

    if len(families) != 1 or "none" in families:
        a.status, a.evidence_status = STATUS_UNRESOLVED, UNRESOLVED
        a.unobservable_reason = f"looks disagree: {sorted(set(readings))}"
        return

    positive = [l for l in usable if l.reading != "none"]
    aliases = _entity_aliases(a)
    if aliases and not all(_names_the_entity(l, aliases) for l in positive):
        a.status, a.evidence_status = STATUS_UNRESOLVED, UNRESOLVED
        a.unobservable_reason = (
            "the looks agree on the mechanism but not on the entity: "
            f"{sorted({e for l in positive for e in l.entities})} vs {sorted(aliases)}")
        return
    if not all(l.cites for l in positive):
        a.status, a.evidence_status = STATUS_UNRESOLVED, UNRESOLVED
        a.unobservable_reason = "a confirming look cited no evidence id it was shown"
        return

    a.status, a.evidence_status = STATUS_CONFIRMED, OBSERVED
    # the looks name the mechanism; the record keeps it within the family the looks agreed on
    seen = [r for r in readings if r != "none"]
    if seen and seen[0] in tax.mechanisms_of(next(iter(families))):
        a.mechanism = seen[0]


def tally(annotations: Sequence[AnomalyAnnotation], explained: int = 0) -> Dict[str, Dict[str, int]]:
    """The proposer x confirmation table, per category (§3.5, §8.1).

    Four cells per proposer: raised, confirmed by the looks, rejected by the looks, unresolved —
    plus the ``explained`` count code removed before the model was ever called.  This is the audit
    of the annotator, and it is published per category because a channel that is worth its looks
    on C1 may be worthless on C3.
    """
    out: Dict[str, Dict[str, int]] = {}
    for c in CATEGORIES:
        out[c] = {"raised": 0, "confirmed": 0, "rejected": 0, "unresolved": 0, "omitted": 0,
                  "raised_tool": 0, "raised_mllm": 0, "raised_both": 0,
                  "confirmed_tool": 0, "confirmed_mllm": 0, "confirmed_both": 0,
                  "explained": 0}
    for a in annotations:
        slot = out.setdefault(a.category, dict(out["C8"]))
        slot["raised"] += 1
        kind = {"tool_triggered": "tool", "mllm_proposed": "mllm", "both": "both"}.get(a.proposer, "tool")
        slot[f"raised_{kind}"] += 1
        if a.status == STATUS_CONFIRMED:
            slot["confirmed"] += 1
            slot[f"confirmed_{kind}"] += 1
        elif a.status == STATUS_REJECTED:
            slot["rejected"] += 1
        elif a.status == STATUS_UNRESOLVED:
            slot["unresolved"] += 1
        elif a.status == STATUS_OMITTED:
            slot["omitted"] += 1
    if explained and out:
        out["C1"]["explained"] = int(explained)   # the corroboration layer's own count
    return out


# ------------------------------------------------------------------------------------------
# Phase 1
# ------------------------------------------------------------------------------------------


def annotate(view: VideoView, ctx: RuleContext, model: Optional[ProModel],
             windows: Sequence[ScanWindow], inventory: TrackInventory, *,
             taxonomy: Optional[Taxonomy] = None, grids: Optional[Dict[str, Path]] = None,
             facts: Optional[Dict[str, str]] = None, shown: Optional[Dict[str, Set[str]]] = None,
             max_candidates: int = 12, max_looks: int = 3, seeds: Sequence[int] = (0, 1, 2),
             entity_weights: Optional[Dict[str, float]] = None,
             ledger: Optional[CapLedger] = None,
             require_grid: bool = True,
             scan_enabled: bool = True,
             confirm_candidates: bool = True) -> AnnotationResult:
    """Phase 1 end to end on ONE video.

    Both proposers run on the same annotatable span; a proposal that coincides with a tool
    candidate by the §2.2 defect-identity test is MERGED (``proposer: both``) rather than counted
    twice, which is why the tally's ``both`` column is meaningful.
    """
    tax = taxonomy or load_taxonomy()
    lo, hi = view.annotatable
    result = AnnotationResult()
    if hi < lo:
        logger.warning("video %s has no annotatable span", view.video_id)
        return result

    # -- proposer 1 -------------------------------------------------------------------------
    tool_anns, outcomes = run_rules(view, ctx, lo, hi, view.region_of(lo), RULES)
    result.rule_outcomes = outcomes
    result.n_explained = sum(o.n_explained for o in outcomes)

    # -- proposer 2 -------------------------------------------------------------------------
    mllm_anns: List[AnomalyAnnotation] = []
    if model is not None and windows:
        (mllm_anns, result.ungrounded,
         result.n_scan_windows, result.n_scan_answered) = scan_windows(
            model, view, windows, inventory, taxonomy=tax, enabled=scan_enabled)
        mllm_anns = reconcile_provisional(mllm_anns, inventory)

    # -- dedup (one defect, one annotation) --------------------------------------------------
    merged = dedup(list(tool_anns) + list(mllm_anns), tax)

    # -- confirmation ------------------------------------------------------------------------
    # `confirm_candidates=False` stops here with PROPOSALS: the caller builds each candidate's
    # evidence bundle (which needs the candidates to exist) and calls `confirm` itself.
    if model is not None and confirm_candidates:
        merged = confirm(model, view, merged, grids or {}, facts or {}, shown or {},
                         taxonomy=tax, max_candidates=max_candidates, max_looks=max_looks,
                         seeds=seeds, ledger=ledger, require_grid=require_grid,
                         entity_weights=entity_weights or ctx.inventory_weights)
    elif model is None:
        for a in merged:                          # replay / no-model: nothing is confirmed by looks
            a.status, a.evidence_status = STATUS_UNRESOLVED, UNRESOLVED
            a.unobservable_reason = "no model: confirmation did not run"

    stamp_extent(merged, entity_weights or ctx.inventory_weights, tax)
    result.annotations = merged
    result.tally = tally(merged, result.n_explained)
    return result


def unobservable_rules(outcomes: Sequence[RuleOutcome]) -> List[str]:
    """The rules that COULD NOT LOOK, named.  Without this list an unprocessed span would look
    clean — a rule that never ran leaves no record behind to mark ``unobservable``."""
    from evaluation.agentic_pro.anomaly_rules import UNOBSERVED
    return [f"{o.rule} ({o.reason})" for o in outcomes if o.status == UNOBSERVED]
