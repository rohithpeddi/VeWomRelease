"""Layer 4: the applicability gate, pre-checks, the rubric and impact stamping (§6)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.anomaly_rules import RuleContext
from evaluation.agentic_pro.plausibility import (
    ANSWER_NO, ANSWER_NOT_APPLICABLE, ANSWER_UNKNOWN, ANSWER_YES, APPLIES, HEADER_NOT_APPLICABLE,
    HEADER_UNOBSERVABLE, assess, evaluate_header, precheck_latency, precheck_no_response,
    precheck_order, precheck_support, rubric_for, stamp_impact, tally_verdicts,
    verdict_from_answers,
)
from evaluation.agentic_pro.records import (
    IMPACT_EVENT, IMPACT_INTERACTION, IMPACT_NONE, OBSERVED, ORDER_INVERTED, ORDER_VALID,
    SUPPORT_ASSUMED, SUPPORT_UNKNOWN, UNOBSERVABLE, VERDICT_IMPLAUSIBLE, VERDICT_NOT_APPLICABLE,
    VERDICT_PLAUSIBLE, VERDICT_UNDETERMINED, PlausibilityVerdict,
)
from evaluation.agentic_pro.taxonomy import load_config, load_rubrics, load_vocabulary
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
RUBRICS = load_rubrics()
VOCAB = load_vocabulary()
CTX = RuleContext(params=dict(CFG.get("rule_params") or {}))


# ---------------------------------------------------------------------------------------------
# §6.2 Pre-checks
# ---------------------------------------------------------------------------------------------


def test_order_precheck_fires_on_an_inverted_link():
    view = fx.make_view()
    link = fx.link(order=ORDER_INVERTED, latency_s=-0.8)
    r = precheck_order(view, CTX, link, {"I-o-01": fx.span("I-o-01"), "I-o-02": fx.span("I-o-02")})
    assert r.applicability == APPLIES and r.fired


def test_order_precheck_does_not_apply_when_the_mechanism_support_is_unknown():
    view = fx.make_view()
    link = fx.link(order=ORDER_INVERTED)
    link.mechanism_support = SUPPORT_UNKNOWN
    r = precheck_order(view, CTX, link, {})
    assert r.applicability == HEADER_NOT_APPLICABLE and not r.fired


def test_order_precheck_is_unobservable_when_an_onset_is_not_time_resolved():
    view = fx.make_view()
    link = fx.link(order=ORDER_INVERTED, status=UNOBSERVABLE)
    r = precheck_order(view, CTX, link, {})
    assert r.applicability == HEADER_UNOBSERVABLE and not r.fired


def test_latency_precheck_does_not_apply_without_a_finite_ceiling():
    """A family with no ceiling has no expectation to violate; inventing one would turn "we do not
    know how fast this should be" into a physics claim."""
    view = fx.make_view()
    link = fx.link(latency_s=5.0, family="unknown")
    r = precheck_latency(view, CTX, link, {}, {"family_defaults": {"unknown": None}})
    assert r.applicability == HEADER_NOT_APPLICABLE


def test_latency_precheck_fires_above_the_segment_ceiling():
    view = fx.make_view()
    link = fx.link(latency_s=2.0, family="transfer")
    r = precheck_latency(view, CTX, link, {"transfer": 0.6}, {})
    assert r.fired and r.detail["ceiling_s"] == 0.6


def test_no_response_does_not_apply_to_an_immovable_patient():
    """A spoon touching a table changes nothing about the table, and calling that an anomaly
    would flag every real video."""
    view = fx.make_view(n_frames=60, caches={
        "contact_detector": fx.contacts([("spoon_1", "table_1", 5, 20)]),
        "object_tracker": fx.tracker({
            "spoon_1": ("spoon", {f: [100 + f, 100, 120 + f, 120] for f in range(60)}),
            "table_1": ("table", {f: [0, 200, 640, 400] for f in range(60)})}),
        "spatial_relation": fx.relations({}),
        "motion_estimator": {"frames": list(range(60))}})
    span = fx.span("I-1", 0, 40, tup=fx.tuple_(primary=fx.entity("table_1", "table", "P3")))
    r = precheck_no_response(view, CTX, span)
    assert r.applicability == HEADER_NOT_APPLICABLE
    assert "immovable" in r.reason or "held" in r.reason


def test_no_response_is_unobservable_without_the_contact_cache():
    view = fx.make_view(n_frames=60, processed={"contact_detector": []})
    r = precheck_no_response(view, CTX, fx.span("I-1", 0, 40))
    assert r.applicability == HEADER_UNOBSERVABLE
    assert not r.fired, "a rule that could not look never binds implausible"


def test_support_precheck_is_unobservable_on_an_undetected_surface():
    """G2: until a support-fraction deriver exists, a patient that may rest on a floor the
    detector's vocabulary does not contain is unknown, never implausible."""
    view = fx.make_view(n_frames=60, caches={
        "depth_estimator": {"frame_depths": {f: {"object_depths": {"cup_1": 0.5}} for f in range(60)}},
        "spatial_relation": fx.relations({f: [] for f in range(60)}),
        "object_tracker": fx.tracker({
            "cup_1": ("cup", {f: [100, 100, 140, 160] for f in range(60)}),
            "floor_1": ("floor", {f: [0, 300, 640, 480] for f in range(60)})})})
    span = fx.span("I-1", 0, 40, tup=fx.tuple_(primary=fx.entity("cup_1", "cup", "P2")))
    r = precheck_support(view, CTX, span)
    assert r.applicability == HEADER_UNOBSERVABLE
    assert not r.fired


# ---------------------------------------------------------------------------------------------
# §6.3 The rubric
# ---------------------------------------------------------------------------------------------


def test_rubric_lookup_falls_back_to_the_family_wildcard():
    assert rubric_for("transfer/pour", RUBRICS)[0] == "transfer/pour"
    assert rubric_for("motion/push", RUBRICS)[0] == "motion/*"
    assert rubric_for("nonsense/thing", RUBRICS)[0] == ""


def test_every_rubric_question_declares_its_header():
    for family, spec in (RUBRICS.get("rubrics") or {}).items():
        for q in spec.get("questions") or []:
            assert "requires" in q, f"{family}/{q.get('q')} has no `requires`"
            assert "exceptions" in q, f"{family}/{q.get('q')} has no `exceptions`"
            assert "expectation" in q and q["expectation"].strip()
            assert isinstance(q.get("necessary"), bool)


def test_an_unmet_requires_makes_the_question_unobservable():
    view = fx.make_view(n_frames=60, processed={"object_tracker": []})
    q = {"q": "destination_fill_monotone", "requires": ["destination_interior_visible"],
         "applies_when": {}, "exceptions": []}
    app, why = evaluate_header(q, view, CTX, fx.span("I-1", 0, 30), VOCAB)
    assert app == HEADER_UNOBSERVABLE and "requires" in why


def test_applies_when_on_the_patient_tier():
    view = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(60)})})})
    span = fx.span("I-1", 0, 30, tup=fx.tuple_(primary=fx.entity("cup_1", "cup", "P2")))
    ok = {"q": "x", "requires": [], "applies_when": {"patient_tier": "rigid"}, "exceptions": []}
    no = {"q": "y", "requires": [], "applies_when": {"patient_tier": "deformable"}, "exceptions": []}
    assert evaluate_header(ok, view, CTX, span, VOCAB)[0] == APPLIES
    assert evaluate_header(no, view, CTX, span, VOCAB)[0] == HEADER_NOT_APPLICABLE


@pytest.mark.parametrize("l1,l2,expected", [
    (ANSWER_YES, ANSWER_YES, VERDICT_PLAUSIBLE),
    (ANSWER_NO, ANSWER_NO, VERDICT_IMPLAUSIBLE),
    (ANSWER_YES, ANSWER_NO, VERDICT_UNDETERMINED),          # the two readings disagree
    (ANSWER_UNKNOWN, ANSWER_UNKNOWN, VERDICT_UNDETERMINED),
    (ANSWER_NOT_APPLICABLE, ANSWER_NOT_APPLICABLE, VERDICT_UNDETERMINED),
])
def test_the_verdict_follows_the_necessary_questions(l1, l2, expected):
    questions = [{"q": "leaves_only_when_tilted", "necessary": True}]
    answers = [{"q": "leaves_only_when_tilted", "necessary": True, "look1": l1, "look2": l2}]
    verdict, _reason = verdict_from_answers(answers, {"leaves_only_when_tilted": APPLIES}, questions)
    assert verdict == expected


def test_a_no_on_a_question_whose_header_failed_binds_nothing():
    """Only a rule whose header PASSES may bind implausible (§6.2)."""
    questions = [{"q": "material_on_path", "necessary": True}]
    answers = [{"q": "material_on_path", "necessary": True, "look1": ANSWER_NO, "look2": ANSWER_NO}]
    verdict, _ = verdict_from_answers(answers, {"material_on_path": HEADER_UNOBSERVABLE}, questions)
    assert verdict == VERDICT_UNDETERMINED


def test_an_optional_question_never_decides():
    questions = [{"q": "a", "necessary": True}, {"q": "b", "necessary": False}]
    answers = [{"q": "a", "necessary": True, "look1": ANSWER_YES, "look2": ANSWER_YES},
               {"q": "b", "necessary": False, "look1": ANSWER_NO, "look2": ANSWER_NO}]
    verdict, _ = verdict_from_answers(answers, {"a": APPLIES, "b": APPLIES}, questions)
    assert verdict == VERDICT_PLAUSIBLE


# ---------------------------------------------------------------------------------------------
# §2.3 Impact stamping
# ---------------------------------------------------------------------------------------------


def test_impact_is_event_only_when_an_implausible_verdict_names_the_defect():
    """A defect that merely CO-OCCURS with an implausible interaction has not been shown to break
    it, and ``event_breaking`` is a count that does not scale with duration."""
    ann = fx.annotation("A-1", "C4", "no_response", 0, 6, entities=[fx.entity("cup_1", "cup", "P2")])
    span = fx.span("I-1", 0, 30, tup=fx.tuple_(primary=fx.entity("cup_1", "cup", "P2")))
    event = fx.event("E-1", 0, 60, interactions=["I-1"])

    co_occurring = PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_IMPLAUSIBLE,
                                       anomaly_ids=["A-other"])
    stamp_impact([ann], [span], [event], [co_occurring])
    assert ann.impact == IMPACT_INTERACTION

    naming = PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_IMPLAUSIBLE,
                                 anomaly_ids=["A-1"])
    stamp_impact([ann], [span], [event], [naming])
    assert ann.impact == IMPACT_EVENT


def test_a_defect_on_no_interaction_has_impact_none():
    ann = fx.annotation("A-1", "C2", "outline_jitter", 0, 6,
                        entities=[fx.entity("wall_1", "wall", "P9")])
    span = fx.span("I-1", 0, 30, tup=fx.tuple_(primary=fx.entity("cup_1", "cup", "P2")))
    stamp_impact([ann], [span], [], [])
    assert ann.impact == IMPACT_NONE


def test_tally_counts_every_verdict_value_and_the_omitted_ones():
    out = tally_verdicts([
        PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE),
        PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_IMPLAUSIBLE),
        PlausibilityVerdict("P-3", "interaction", "I-3", VERDICT_UNDETERMINED,
                            evidence_status="omitted"),
        PlausibilityVerdict("P-4", "link", "L-1", VERDICT_NOT_APPLICABLE)])
    assert out[VERDICT_PLAUSIBLE] == 1 and out[VERDICT_IMPLAUSIBLE] == 1
    assert out[VERDICT_UNDETERMINED] == 1 and out["omitted"] == 1
    assert out[VERDICT_NOT_APPLICABLE] == 1


def test_assess_without_a_model_never_decides_a_rubric():
    """Replay mode produces records and bounds, not judgements the model did not make."""
    view = fx.make_view(n_frames=60, caches={
        "contact_detector": fx.contacts([]),
        "spatial_relation": fx.relations({}),
        "object_tracker": fx.tracker({"cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(60)})})})
    verdicts, new_anns = assess(view, CTX, [fx.span("I-1", 0, 30)], [], model=None)
    assert verdicts
    assert all(v.verdict != VERDICT_PLAUSIBLE or v.source.startswith("precheck")
               for v in verdicts)
    assert not any(v.verdict == VERDICT_IMPLAUSIBLE and v.source == "rubric" for v in verdicts)
