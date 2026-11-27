"""
Layer 4 — causal plausibility (§6).

One verdict per interaction span and one per causal link, on each video.  The question is always
the same: *given the state before it, the interaction as annotated, and the evidence, is the
resulting state a physically plausible consequence?*

**The applicability gate runs FIRST, and it is the difference between r0.1 and r0.2.**  r0.1
stated universal physical expectations that are not universal, so a rule could call an
interaction implausible because the evidence it needed was missing.  Every pre-check and every
rubric question now carries the same header:

``requires``      observations that must be ``observed`` for the rule to say anything.  Unmet ⇒
                  the rule's answer is ``unobservable`` and the verdict it would bind is
                  ``undetermined``.
``applies_when``  conditions under which the physical expectation holds.  Failed ⇒
                  ``not_applicable``, binding nothing.
``exceptions``    legitimate reasons the expectation may fail.  Any present ⇒ ``not_applicable``.

Only a rule whose header PASSES may bind ``implausible``.

A pre-check that fires writes its verdict and *creates or links* the corresponding L1 annotation,
which then goes through §3.5 confirmation like any other candidate.  If the looks reject it the
verdict is downgraded to ``undetermined`` — **never** to ``plausible``: the looks rejecting a
candidate is evidence about the candidate, not evidence that the interaction was sound.  And if
the cap stopped the confirmation from running at all, the verdict stays ``undetermined`` and
provisional: a verdict is never decided on a confirmation that did not run (§9.2).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic_pro.anomaly_rules import (
    RuleContext, _contact_onsets, _entity, _is_free, _relations_at, _speeds, _tracks,
)
from evaluation.agentic_pro.execution import CapLedger
from evaluation.agentic_pro.mllm import ProModel
from evaluation.agentic_pro.records import (
    IMPACT_EVENT, IMPACT_INTERACTION, IMPACT_NONE, OBSERVED, OMITTED, ORDER_INVERTED,
    PROPOSER_PRECHECK, PROPOSER_RUBRIC, STATUS_CONFIRMED, STATUS_OMITTED, STATUS_REJECTED,
    STATUS_UNRESOLVED, SUPPORT_UNKNOWN, UNOBSERVABLE, UNRESOLVED, VERDICT_IMPLAUSIBLE,
    VERDICT_NOT_APPLICABLE, VERDICT_PLAUSIBLE, VERDICT_UNDETERMINED, AnomalyAnnotation,
    CausalLink, EventRecord, InteractionSpan, PlausibilityVerdict, Span, merge_lineage,
)
from evaluation.agentic_pro.taxonomy import (
    NOT_APPLICABLE, Taxonomy, is_undetected_support, load_mechanisms, load_rubrics, load_taxonomy,
    load_vocabulary, tier_of,
)
from evaluation.agentic_pro.video import VideoView

logger = logging.getLogger(__name__)

PLAUSIBILITY_VERSION = "agentic_pro_plausibility_v1"

APPLIES = "applies"
HEADER_UNOBSERVABLE = UNOBSERVABLE
HEADER_NOT_APPLICABLE = NOT_APPLICABLE

ANSWER_YES = "yes"
ANSWER_NO = "no"
ANSWER_UNKNOWN = "unknown"
ANSWER_NOT_APPLICABLE = NOT_APPLICABLE


@dataclass
class PrecheckResult:
    """One pre-check's answer, with its header outcome kept so a reader can see WHY."""

    name: str
    applicability: str = APPLIES
    fired: bool = False
    reason: str = ""
    mechanism: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)
    lineage: List[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------
# §6.2 Pre-checks
# ------------------------------------------------------------------------------------------


def precheck_order(view: VideoView, ctx: RuleContext, link: CausalLink,
                   spans: Dict[str, InteractionSpan]) -> PrecheckResult:
    """Fires on ``temporal_order == inverted``.

    The exception r0.2 added: the "cause" may itself be a REACTION to an earlier unobserved cause.
    An ``assumed`` link with an ``unobservable`` upstream is recorded, not bound — otherwise every
    generation whose first frames the tools missed would be charged with reversed causality.
    """
    r = PrecheckResult("order", lineage=merge_lineage(link.lineage))
    if link.evidence_status != OBSERVED:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "an endpoint's onset is not time-resolved"
        return r
    if link.mechanism_support == SUPPORT_UNKNOWN:
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "mechanism_support is unknown"
        return r
    cause = spans.get(link.cause_id)
    if cause is not None and cause.evidence_status != OBSERVED:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the cause's own upstream is unobserved"
        return r
    if link.temporal_order != ORDER_INVERTED:
        return r
    r.fired, r.mechanism = True, "the effect begins before its cause"
    r.detail = {"latency_s": link.latency_s}
    return r


def precheck_latency(view: VideoView, ctx: RuleContext, link: CausalLink,
                     ceilings: Dict[str, float], mech_cfg: Dict[str, Any]) -> PrecheckResult:
    """Fires when the latency exceeds the segment's ceiling for the mechanism FAMILY.

    ``applies_when`` is that the family has a FINITE ceiling: a family with none has no expectation
    to violate, and inventing one would turn "we do not know how fast this should be" into a
    physics claim.
    """
    r = PrecheckResult("latency", lineage=merge_lineage(link.lineage))
    if link.evidence_status != OBSERVED or link.latency_s is None:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "an onset is not time-resolved"
        return r
    family = link.family or "unknown"
    ceiling = ceilings.get(family)
    if ceiling is None:
        ceiling = (mech_cfg.get("family_defaults") or {}).get(family)
    if not isinstance(ceiling, (int, float)):
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, f"family {family!r} has no finite ceiling"
        return r
    if float(link.latency_s) <= float(ceiling):
        return r
    r.fired, r.mechanism = True, f"the response arrives {link.latency_s:.2f}s after its cause"
    r.detail = {"latency_s": link.latency_s, "ceiling_s": float(ceiling), "family": family}
    return r


def precheck_no_response(view: VideoView, ctx: RuleContext, span: InteractionSpan) -> PrecheckResult:
    """A contact onset and no measurable change in a FREE patient within ``latency_max_s``.

    Three guards, all of them necessary: the patient must be free (a table does not move), the
    cause must carry an impulse (a hand coming to rest on a cup transfers nothing), and the mass
    ratio must not exempt the patient.  Without them this rule fires on most real footage.
    """
    r = PrecheckResult("no_response", lineage=merge_lineage(span.lineage, ["contact", "tracker"]))
    lo, hi = int(span.span.start_frame), int(span.span.end_frame)
    if not view.has("contact_detector") or not view.span_processed("contact_detector", lo, hi, 0.5):
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "contact_detector:not_processed"
        return r
    patient = span.tuple.primary_object
    if patient is None or not patient.id:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the patient is not grounded"
        return r
    tracks = {t.tid: t for t in _tracks(view, lo, hi)}
    pt = tracks.get(patient.id)
    if pt is None:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the patient has no track over the span"
        return r
    if not _is_free(view, pt, lo, hi):
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "the patient is held, contained or immovable"
        return r
    n_lat = max(1, int(float(ctx.p("latency_max_s", 0.5)) * max(view.fps, 1e-6)))
    if not view.span_processed("object_tracker", lo, min(hi + n_lat, max(0, view.n_frames - 1)), 0.5):
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "motion on the patient is not processed through the latency"
        return r
    w, _h = view.geometry()
    speeds = dict(_speeds(pt, w, view.fps))
    onsets = [s for (a, b), s, _e in _contact_onsets(view, lo, hi) if patient.id in (a, b)]
    if not onsets:
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "no contact onset on the patient in this span"
        return r
    s = min(onsets)
    cause_id = next((a if b == patient.id else b for (a, b), o, _e in _contact_onsets(view, lo, hi)
                     if o == s and patient.id in (a, b)), "")
    cause = tracks.get(cause_id)
    if cause is None:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the cause has no track"
        return r
    v_cause = dict(_speeds(cause, w, view.fps)).get(s, 0.0)
    if v_cause < float(ctx.p("impulse_speed", 0.02)):
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "the cause carries no impulse"
        return r
    if pt.mean_area() / max(1e-6, cause.mean_area()) >= float(ctx.p("mass_ratio_exempt", 6.0)):
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "the patient is much larger than the cause"
        return r
    before = [v for f, v in speeds.items() if s - n_lat <= f < s]
    after = [v for f, v in speeds.items() if s <= f <= s + n_lat]
    if not after:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "no motion sample after the onset"
        return r
    dv = abs((sum(after) / len(after)) - (sum(before) / len(before) if before else 0.0))
    if dv / max(v_cause, 1e-6) > float(ctx.threshold("contact.onset_without_motion_change", 0.1) or 0.1):
        return r
    r.fired, r.mechanism = True, "the patient does not move when the cause touches it"
    r.detail = {"onset_frame": s, "response_ratio": round(dv / max(v_cause, 1e-6), 4)}
    return r


def precheck_support(view: VideoView, ctx: RuleContext, span: InteractionSpan) -> PrecheckResult:
    """The resulting state leaves the patient stationary with no support relation.

    G2: there is no support-fraction deriver yet, so this pre-check's ``requires`` names depth
    AND relations AND a processed look at the region below the patient.  When the patient rests on
    a surface class the detector's vocabulary does not contain (floor, ground), the answer is
    ``unobservable`` — the rule could not look — and never ``implausible``.
    """
    r = PrecheckResult("support", lineage=merge_lineage(span.lineage, ["relation", "depth"]))
    lo, hi = int(span.span.start_frame), int(span.span.end_frame)
    for tool in ("depth_estimator", "spatial_relation"):
        if not view.has(tool) or not view.span_processed(tool, max(lo, hi - 3), hi, 0.5):
            r.applicability, r.reason = HEADER_UNOBSERVABLE, f"{tool}:not_processed on the end window"
            return r
    patient = span.tuple.primary_object
    if patient is None or not patient.id:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the patient is not grounded"
        return r
    tracks = {t.tid: t for t in _tracks(view, lo, hi)}
    pt = tracks.get(patient.id)
    if pt is None:
        r.applicability, r.reason = HEADER_UNOBSERVABLE, "the patient has no track over the span"
        return r
    w, _h = view.geometry()
    speeds = dict(_speeds(pt, w, view.fps))
    tail = [v for f, v in speeds.items() if f >= hi - 3]
    if tail and (sum(tail) / len(tail)) >= float(ctx.p("moving_speed", 0.01)):
        r.applicability, r.reason = HEADER_NOT_APPLICABLE, "the patient is still moving at the end"
        return r
    edges = _relations_at(view, hi)
    supported = any(s == pt.cls and rel in ("supported_by", "on_top_of", "held_by", "inside", "in")
                    for (s, rel, _o) in edges)
    if supported:
        return r
    below = [t for t in tracks.values() if t is not pt]
    if any(is_undetected_support(t.label) for t in below) or not below:
        r.applicability = HEADER_UNOBSERVABLE
        r.reason = "the patient may rest on a surface outside the detection vocabulary"
        return r
    r.fired, r.mechanism = True, "the patient ends stationary with nothing supporting it"
    r.detail = {"end_frame": hi}
    return r


def precheck_evidence(span_or_link: Any) -> PrecheckResult:
    """Any endpoint ``unobservable`` ⇒ ``undetermined`` with NO model call (§6.2 last row).

    This is a budget rule as much as a correctness rule: a rubric answered on frames the tools
    never processed is a guess, and a guess costs the same GPU-minutes as an observation.
    """
    r = PrecheckResult("evidence")
    if getattr(span_or_link, "evidence_status", OBSERVED) != OBSERVED:
        r.fired = True
        r.reason = f"endpoint is {getattr(span_or_link, 'evidence_status')}"
    return r


# ------------------------------------------------------------------------------------------
# §6.3 The rubric
# ------------------------------------------------------------------------------------------


def rubric_for(state_change_type: str, rubrics: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """``(rubric_key, spec)``: the exact type first, then the family wildcard."""
    rs = rubrics.get("rubrics") or {}
    if state_change_type in rs:
        return state_change_type, rs[state_change_type]
    family = state_change_type.split("/")[0] if "/" in state_change_type else state_change_type
    key = f"{family}/*"
    return (key, rs[key]) if key in rs else ("", {})


def evaluate_header(question: Dict[str, Any], view: VideoView, ctx: RuleContext,
                    span: InteractionSpan, vocab: Dict[str, Any]) -> Tuple[str, str]:
    """``(applicability, reason)`` for one rubric question, evaluated BEFORE it is asked."""
    channels = (load_rubrics().get("requirement_channels") or {})
    lo, hi = int(span.span.start_frame), int(span.span.end_frame)
    for req in question.get("requires") or []:
        spec = channels.get(str(req)) or {}
        tool = str(spec.get("tool") or "")
        if tool and (not view.has(tool) or not view.span_processed(tool, lo, hi, 0.5)):
            return HEADER_UNOBSERVABLE, f"requires {req} ({tool}:not_processed)"
    aw = question.get("applies_when") or {}
    patient = span.tuple.primary_object
    tool_obj = span.tuple.tool_object
    if "patient_free" in aw:
        tracks = {t.tid: t for t in _tracks(view, lo, hi)}
        pt = tracks.get(patient.id) if patient else None
        if pt is None:
            return HEADER_UNOBSERVABLE, "the patient has no track"
        if bool(aw["patient_free"]) != _is_free(view, pt, lo, hi):
            return HEADER_NOT_APPLICABLE, "applies_when patient_free failed"
    if "patient_tier" in aw and patient is not None:
        if tier_of(patient.label, vocab) != str(aw["patient_tier"]):
            return HEADER_NOT_APPLICABLE, f"applies_when patient_tier={aw['patient_tier']} failed"
    if "patient_tier_in" in aw and patient is not None:
        if tier_of(patient.label, vocab) not in {str(x) for x in aw["patient_tier_in"]}:
            return HEADER_NOT_APPLICABLE, "applies_when patient_tier_in failed"
    if "tool_object_tier" in aw:
        if tool_obj is None or tier_of(tool_obj.label, vocab) != str(aw["tool_object_tier"]):
            return HEADER_NOT_APPLICABLE, f"applies_when tool_object_tier={aw['tool_object_tier']} failed"
    if "cause_carries_impulse" in aw:
        pass                                      # decided by the no_response pre-check, not here
    return APPLIES, ""


def verdict_from_answers(answers: Sequence[Dict[str, Any]], applicability: Dict[str, str],
                         questions: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """§6.3.  Any ``no`` on a NECESSARY question whose header passed ⇒ implausible; all necessary
    ``yes`` ⇒ plausible; any necessary ``unknown`` / ``not_applicable`` ⇒ undetermined.

    The rubric is answered TWICE; a disagreement on a necessary question is ``unresolved``, which
    is ``undetermined`` — a split judge has not decided, and the score must carry that.
    """
    necessary = {str(q.get("q")): bool(q.get("necessary")) for q in questions}
    by_q = {str(a.get("q")): a for a in answers}
    undetermined_reason = ""
    for qid, is_necessary in necessary.items():
        if not is_necessary:
            continue
        if applicability.get(qid) != APPLIES:
            continue                              # the header already excluded it; it binds nothing
        a = by_q.get(qid)
        if a is None:
            return VERDICT_UNDETERMINED, f"{qid}: not answered"
        l1, l2 = str(a.get("look1", "")), str(a.get("look2", ""))
        if l1 != l2:
            return VERDICT_UNDETERMINED, f"{qid}: the two readings disagree ({l1} / {l2})"
        if l1 == ANSWER_NO:
            return VERDICT_IMPLAUSIBLE, qid
        if l1 in (ANSWER_UNKNOWN, ANSWER_NOT_APPLICABLE):
            undetermined_reason = undetermined_reason or f"{qid}: {l1}"
    if undetermined_reason:
        return VERDICT_UNDETERMINED, undetermined_reason
    decided = [q for q in necessary if necessary[q] and applicability.get(q) == APPLIES]
    if not decided:
        return VERDICT_UNDETERMINED, "no necessary question had an applicable header"
    return VERDICT_PLAUSIBLE, ""


def run_rubric(model: Optional[ProModel], view: VideoView, ctx: RuleContext, span: InteractionSpan,
               *, grids: Optional[Dict[str, Path]] = None, facts: str = "", shown: Optional[Set[str]] = None,
               rubrics: Optional[Dict[str, Any]] = None, vocab: Optional[Dict[str, Any]] = None,
               seeds: Sequence[int] = (0, 1), verdict_id: str = "",
               require_grid: bool = True) -> PlausibilityVerdict:
    rubrics = rubrics if rubrics is not None else load_rubrics()
    vocab = vocab if vocab is not None else load_vocabulary()
    key, spec = rubric_for(span.tuple.state_change_type, rubrics)
    v = PlausibilityVerdict(verdict_id or f"P-{view.video_id}-{span.span_id}", "interaction",
                            span.span_id, VERDICT_UNDETERMINED, "rubric", key,
                            lineage=merge_lineage(span.lineage, ["mllm"]))
    questions = list(spec.get("questions") or [])
    if not questions:
        v.verdict, v.explanation = VERDICT_NOT_APPLICABLE, f"no rubric for {span.tuple.state_change_type!r}"
        return v
    for q in questions:
        app, why = evaluate_header(q, view, ctx, span, vocab)
        v.applicability[str(q.get("q"))] = app
        if app != APPLIES and why:
            v.answers.append({"q": q.get("q"), "necessary": bool(q.get("necessary")),
                              "header": app, "why": why})
    askable = [q for q in questions if v.applicability.get(str(q.get("q"))) == APPLIES]
    if not askable:
        v.verdict, v.evidence_status = VERDICT_NOT_APPLICABLE, OBSERVED
        v.explanation = "no applicable question"
        return v
    if model is None:
        v.verdict, v.evidence_status = VERDICT_UNDETERMINED, UNOBSERVABLE
        v.explanation = "no model: the rubric did not run"
        return v
    grid = (grids or {}).get(span.span_id)
    if require_grid and grid is None:
        # §6.3 asks the rubric with the BEFORE / DURING / AFTER frames and crops of the patient and
        # the actor.  Every question is about what is visible; asking them from blinded text alone
        # is a different question, and its answer must not bind `plausible` or `implausible`.
        v.verdict, v.evidence_status = VERDICT_UNDETERMINED, UNOBSERVABLE
        v.explanation = "no before/during/after grid could be rendered for this interaction"
        return v
    rendered = "\n".join(_render_question(q) for q in askable)
    reads: List[Dict[str, Any]] = []
    for i, seed in enumerate(list(seeds)[:2] or [None, None]):
        payload = model.call("l4_rubric", "rubric", image=grid, seed=seed,
                             tuple=_render_tuple(span),
                             patient=(span.tuple.primary_object.label if span.tuple.primary_object else "the object"),
                             facts=facts, questions=rendered, rubric_family=key)
        reads.append({str(a.get("q")): a for a in payload.get("answers") or [] if isinstance(a, dict)})
    merged: List[Dict[str, Any]] = []
    for q in askable:
        qid = str(q.get("q"))
        a1, a2 = reads[0].get(qid, {}), (reads[1].get(qid, {}) if len(reads) > 1 else {})
        merged.append({"q": qid, "necessary": bool(q.get("necessary")),
                       "look1": _answer(a1), "look2": _answer(a2),
                       "cites": sorted({str(c) for c in (a1.get("cites") or []) + (a2.get("cites") or [])
                                        if str(c) in (shown or set())})})
    v.answers.extend(merged)
    v.verdict, reason = verdict_from_answers(merged, v.applicability, askable)
    if v.verdict == VERDICT_IMPLAUSIBLE:
        v.mechanism = reason
        v.explanation = f"the necessary question {reason!r} is answered no by both readings"
    else:
        v.explanation = reason
    if v.verdict == VERDICT_UNDETERMINED:
        v.evidence_status = UNRESOLVED
    v.confidence = 0.0
    return v


def _answer(a: Dict[str, Any]) -> str:
    if not a:
        return ANSWER_UNKNOWN
    if a.get("visible") is False:
        return ANSWER_UNKNOWN                     # "not visible" is unknown, never "no"
    val = str(a.get("answer") or "").strip().lower()
    return val if val in (ANSWER_YES, ANSWER_NO, ANSWER_UNKNOWN, ANSWER_NOT_APPLICABLE) else ANSWER_UNKNOWN


def _render_question(q: Dict[str, Any]) -> str:
    exc = ", ".join(str(x) for x in q.get("exceptions") or []) or "none"
    return (f"- {q.get('q')}{' (necessary)' if q.get('necessary') else ''}: "
            f"{str(q.get('expectation') or '').strip()}\n"
            f"    exceptions that make this not applicable: {exc}")


def _render_tuple(span: InteractionSpan) -> str:
    t = span.tuple
    bits = [t.verb or t.verb_raw or "?"]
    for name, e in (("on", t.primary_object), ("with", t.tool_object), ("into", t.destination)):
        if e is not None:
            bits.append(f"{name} {e.label}")
    return " ".join(bits)


# ------------------------------------------------------------------------------------------
# Verdicts, back-links and impact stamping
# ------------------------------------------------------------------------------------------


def _annotation_from(view: VideoView, source: str, key: str, span: Span, entities, taxonomy: Taxonomy,
                     index: int, evidence: Sequence[str], lineage: Sequence[str],
                     detail: Dict[str, Any]) -> Optional[AnomalyAnnotation]:
    table = (taxonomy.precheck_to_anomaly if source == PROPOSER_PRECHECK
             else taxonomy.rubric_mechanism_to_category)
    spec = table.get(key)
    if not spec:
        return None
    return AnomalyAnnotation(
        anomaly_id=f"A-{view.video_id}-L4-{index:03d}", category=str(spec["category"]),
        mechanism=str(spec["mechanism"]), region=view.region_of(span.start_frame), span=span,
        entities=list(entities), description=f"{source}:{key} " + ", ".join(f"{k}={v}" for k, v in detail.items()),
        evidence=list(evidence), lineage=merge_lineage(lineage), proposer=source,
        proposer_check=key, corroboration="suspected",
        status=STATUS_UNRESOLVED, evidence_status=UNRESOLVED)


def assess(view: VideoView, ctx: RuleContext, spans: Sequence[InteractionSpan],
           links: Sequence[CausalLink], *, model: Optional[ProModel] = None,
           taxonomy: Optional[Taxonomy] = None, rubrics: Optional[Dict[str, Any]] = None,
           latency_ceilings: Optional[Dict[str, float]] = None,
           grids: Optional[Dict[str, Path]] = None, facts: Optional[Dict[str, str]] = None,
           shown: Optional[Dict[str, Set[str]]] = None, max_rubrics: int = 8,
           max_new_candidates: int = 4, seeds: Sequence[int] = (0, 1),
           ledger: Optional[CapLedger] = None, require_grid: bool = True
           ) -> Tuple[List[PlausibilityVerdict], List[AnomalyAnnotation]]:
    """Phase 4: gates -> pre-checks -> rubrics -> verdicts -> the annotations they create.

    The returned annotations are NOT confirmed: they go through §3.5 like any other candidate.
    Until they do, the verdicts that need them stay ``undetermined`` (see :func:`back_link`).
    """
    tax = taxonomy or load_taxonomy()
    rubrics = rubrics if rubrics is not None else load_rubrics()
    mech_cfg = load_mechanisms()
    vocab = load_vocabulary()
    ledger = ledger or CapLedger()
    by_id = {s.span_id: s for s in spans}

    verdicts: List[PlausibilityVerdict] = []
    new_annotations: List[AnomalyAnnotation] = []
    n_ann = 0

    # -- links ---------------------------------------------------------------------------------
    for link in links:
        v = PlausibilityVerdict(f"P-{view.video_id}-{link.link_id}", "link", link.link_id,
                                lineage=merge_lineage(link.lineage))
        ev_check = precheck_evidence(link)
        if ev_check.fired:
            v.verdict, v.source, v.explanation = VERDICT_UNDETERMINED, "precheck:evidence", ev_check.reason
            v.evidence_status = UNOBSERVABLE
            verdicts.append(v)
            continue
        bound = False
        for check in (precheck_order(view, ctx, link, by_id),
                      precheck_latency(view, ctx, link, latency_ceilings or {}, mech_cfg)):
            v.applicability[check.name] = check.applicability
            if check.applicability == HEADER_UNOBSERVABLE:
                v.verdict, v.source = VERDICT_UNDETERMINED, f"precheck:{check.name}"
                v.explanation, v.evidence_status = check.reason, UNOBSERVABLE
                bound = True
                break
            if check.fired:
                v.verdict, v.source, v.mechanism = VERDICT_IMPLAUSIBLE, f"precheck:{check.name}", check.mechanism
                v.explanation = check.reason or check.mechanism
                n_ann += 1
                ann = _annotation_from(view, PROPOSER_PRECHECK, check.name,
                                       _link_span(view, link, by_id),
                                       _link_entities(link, by_id), tax, n_ann,
                                       link.evidence_cause + link.evidence_effect, check.lineage,
                                       check.detail)
                if ann is not None:
                    new_annotations.append(ann)
                    v.anomaly_ids.append(ann.anomaly_id)
                bound = True
                break
        if not bound:
            v.verdict, v.source = VERDICT_PLAUSIBLE, "precheck"
            v.explanation = "no pre-check bound this link and its order and latency are within bounds"
        verdicts.append(v)

    # -- interactions --------------------------------------------------------------------------
    rubric_queue: List[InteractionSpan] = []
    for span in spans:
        v = PlausibilityVerdict(f"P-{view.video_id}-{span.span_id}", "interaction", span.span_id,
                                lineage=merge_lineage(span.lineage))
        ev_check = precheck_evidence(span)
        if ev_check.fired:
            v.verdict, v.source, v.explanation = VERDICT_UNDETERMINED, "precheck:evidence", ev_check.reason
            v.evidence_status = UNOBSERVABLE
            verdicts.append(v)
            continue
        bound = False
        for check in (precheck_no_response(view, ctx, span), precheck_support(view, ctx, span)):
            v.applicability[check.name] = check.applicability
            if check.fired:
                v.verdict, v.source, v.mechanism = VERDICT_IMPLAUSIBLE, f"precheck:{check.name}", check.mechanism
                v.explanation = check.mechanism
                n_ann += 1
                ann = _annotation_from(view, PROPOSER_PRECHECK, check.name, span.span,
                                       _span_entities(span), tax, n_ann, span.evidence,
                                       check.lineage, check.detail)
                if ann is not None:
                    new_annotations.append(ann)
                    v.anomaly_ids.append(ann.anomaly_id)
                bound = True
                break
        if bound:
            verdicts.append(v)
            continue
        rubric_queue.append(span)

    kept, dropped = ledger.take("l4.max_rubrics", rubric_queue, max_rubrics)
    for span in dropped:
        verdicts.append(PlausibilityVerdict(
            f"P-{view.video_id}-{span.span_id}", "interaction", span.span_id,
            VERDICT_UNDETERMINED, "cap:l4.max_rubrics",
            explanation="the rubric budget was exhausted before this interaction",
            evidence_status=OMITTED, lineage=merge_lineage(span.lineage)))
    for span in kept:
        v = run_rubric(model, view, ctx, span, grids=grids, facts=(facts or {}).get(span.span_id, ""),
                       shown=(shown or {}).get(span.span_id, set()), rubrics=rubrics, vocab=vocab,
                       seeds=seeds, require_grid=require_grid)
        if v.verdict == VERDICT_IMPLAUSIBLE and v.mechanism:
            n_ann += 1
            ann = _annotation_from(view, PROPOSER_RUBRIC, v.mechanism, span.span,
                                   _span_entities(span), tax, n_ann, span.evidence,
                                   merge_lineage(span.lineage, ["mllm"]), {"rubric": v.rubric})
            if ann is not None:
                new_annotations.append(ann)
                v.anomaly_ids.append(ann.anomaly_id)
        verdicts.append(v)

    kept_ann, dropped_ann = ledger.take("l4.max_new_candidates", new_annotations, max_new_candidates)
    for ann in dropped_ann:
        ann.status, ann.evidence_status = STATUS_OMITTED, OMITTED
        ann.unobservable_reason = "cap:l4.max_new_candidates"
    return verdicts, list(new_annotations)


def _link_span(view: VideoView, link: CausalLink, by_id: Dict[str, InteractionSpan]) -> Span:
    """The span a link's anomaly covers: from the earlier endpoint's start to the later one's end.

    The order is taken from the FRAMES, not from the roles, because the whole point of an
    ``inverted`` link is that the effect came first.
    """
    ends = [by_id[i].span for i in (link.cause_id, link.effect_id) if i in by_id]
    if not ends:
        lo, hi = view.annotatable
        return Span(lo, hi, view.t(lo), view.t(hi))
    f0 = min(s.start_frame for s in ends)
    f1 = max(s.end_frame for s in ends)
    return Span(f0, f1, view.t(f0), view.t(f1))


def _span_entities(span: InteractionSpan):
    out = []
    for slot, role in (("primary_object", "patient"), ("actor", "subject"),
                       ("tool_object", "cause"), ("destination", "reference")):
        e = getattr(span.tuple, slot)
        if e is not None:
            out.append(e)
    return out


def _link_entities(link: CausalLink, by_id: Dict[str, InteractionSpan]):
    out = []
    for sid in (link.cause_id, link.effect_id):
        s = by_id.get(sid)
        if s is not None and s.tuple.primary_object is not None:
            out.append(s.tuple.primary_object)
    return out


def back_link(verdicts: Sequence[PlausibilityVerdict],
              annotations: Sequence[AnomalyAnnotation]) -> None:
    """Reconcile every verdict with the confirmation outcome of the annotation it created.

    Three rules, and the third is the one that matters:

    * the looks CONFIRM it -> the verdict stands;
    * the looks REJECT it -> the verdict is downgraded to ``undetermined``, never to
      ``plausible``: the looks rejecting a candidate says nothing about the interaction being
      sound;
    * the confirmation did not run at all (a cap) -> the verdict is ``undetermined`` and
      ``omitted``.  A verdict is never decided on a confirmation that did not run (§9.2).
    """
    by_id = {a.anomaly_id: a for a in annotations}
    for v in verdicts:
        if v.verdict != VERDICT_IMPLAUSIBLE or not v.anomaly_ids:
            continue
        linked = [by_id.get(i) for i in v.anomaly_ids]
        linked = [a for a in linked if a is not None]
        if not linked:
            continue
        if any(a.status == STATUS_CONFIRMED for a in linked):
            continue
        if any(a.status == STATUS_OMITTED for a in linked):
            v.verdict, v.evidence_status = VERDICT_UNDETERMINED, OMITTED
            v.explanation = (v.explanation + "; " if v.explanation else "") + \
                "the back-linked annotation was omitted by a cap: the verdict is provisional"
            continue
        if all(a.status == STATUS_REJECTED for a in linked):
            v.verdict, v.evidence_status = VERDICT_UNDETERMINED, UNRESOLVED
            v.explanation = (v.explanation + "; " if v.explanation else "") + \
                "the confirmation looks rejected the back-linked annotation"
        else:
            v.verdict, v.evidence_status = VERDICT_UNDETERMINED, UNRESOLVED
            v.explanation = (v.explanation + "; " if v.explanation else "") + \
                "the back-linked annotation is unresolved"


def stamp_impact(annotations: Sequence[AnomalyAnnotation], spans: Sequence[InteractionSpan],
                 events: Sequence[EventRecord], verdicts: Sequence[PlausibilityVerdict]) -> None:
    """§2.3.  ``interaction`` when the defect's participants and span intersect an L2 span;
    ``event`` when additionally an ``implausible`` verdict on that interaction or its event NAMES
    this defect.

    The naming requirement is deliberate: a defect that merely co-occurs with an implausible
    interaction has not been shown to break it, and ``event_breaking`` is a count that does not
    scale with duration — one loose attribution moves the score a long way.
    """
    implausible_targets: Set[str] = {v.target_id for v in verdicts if v.verdict == VERDICT_IMPLAUSIBLE}
    named: Set[str] = {aid for v in verdicts if v.verdict == VERDICT_IMPLAUSIBLE for aid in v.anomaly_ids}
    event_of_span: Dict[str, str] = {sid: e.event_id for e in events for sid in e.interactions}
    for a in annotations:
        touching = [s for s in spans if s.span.overlaps(a.span)
                    and (a.participants & _span_participants(s))]
        if not touching:
            a.impact = IMPACT_NONE
            continue
        a.impact = IMPACT_INTERACTION
        if a.anomaly_id not in named:
            continue
        for s in touching:
            if s.span_id in implausible_targets or event_of_span.get(s.span_id, "") in implausible_targets:
                a.impact = IMPACT_EVENT
                break


def _span_participants(s: InteractionSpan) -> Set[str]:
    out: Set[str] = set()
    for slot in ("primary_object", "tool_object", "destination", "actor"):
        e = getattr(s.tuple, slot)
        if e is not None:
            out.add(e.key())
    return out


def tally_verdicts(verdicts: Sequence[PlausibilityVerdict]) -> Dict[str, int]:
    out = {VERDICT_PLAUSIBLE: 0, VERDICT_IMPLAUSIBLE: 0, VERDICT_UNDETERMINED: 0,
           VERDICT_NOT_APPLICABLE: 0, "omitted": 0}
    for v in verdicts:
        out[v.verdict] = out.get(v.verdict, 0) + 1
        if v.evidence_status == OMITTED:
            out["omitted"] += 1
    return out
