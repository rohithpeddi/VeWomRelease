"""The adversarial reward suite (``setup/MLLM_FT_PHYSICS.md`` §5.4, cases 1–20).

Every case is a way of getting a good reward without doing the task.  They are written as
attacks, not as unit tests: the question each one asks is "can a model earn this without
seeing the video / without localising / without explaining?".

Cases 1–16 come from r0.4; 17–20 were added with the structured explanation, the context probes,
the sibling contrasts and the injected edits (r0.5).
"""

from __future__ import annotations

import json

import pytest

from training.physics import matching as M
from training.physics import rewards as R
from training.physics.contracts import EntityRef, Event, Explanation, load_contract, parse
from training.physics.rows import Row

C = load_contract()
TAU = float(C["matching"]["tau_s"])


# =================================================================================================
# Fixtures
# =================================================================================================

def ev(t=1.5, span=None, category="C6", mechanism="sudden_start", cls="item",
       instance="purple item on the left", severity=3, entity_id=None, aliases=(),
       explanation=None, whole_clip=False) -> Event:
    return Event(t=t, span=span, category=category, mechanism=mechanism,
                 entity=EntityRef(cls=cls, instance=instance, entity_id=entity_id,
                                  aliases=tuple(aliases)),
                 explanation=explanation, severity=severity, whole_clip=whole_clip)


def expl(observed="the purple item flips twice at 1.5 s while fully visible",
         expected="a resting object keeps its orientation unless something visible touches it",
         violation="it starts moving from rest with no contact and no hand nearby",
         alternatives=(("offscreen_interaction", False, "nothing enters the frame"),),
         confidence=0.8) -> Explanation:
    from training.physics.contracts import Alternative
    return Explanation(observed=observed, expected=expected, violation=violation,
                       alternatives=tuple(Alternative(c, p, w) for c, p, w in alternatives),
                       confidence=confidence)


def row(schema_id="full_audit", tier="X", events=None, **kw) -> Row:
    events = [ev()] if events is None else events
    defaults = dict(row_id="r", schema_id=schema_id, tier=tier, duration_s=4.83,
                    clip_duration_s=4.83, events=events,
                    exhaustive=(schema_id in ("full_audit", "anomaly_list") and tier in ("X", "X0")),
                    clip_severity=max((e.severity or 0 for e in events), default=0),
                    dominant_category=(events[0].category if events else None))
    defaults.update(kw)
    return Row(**defaults)


def out(events, *, severity=None, dominant=None, rationale="x", with_expl=True):
    # `full_audit` supervises explanations, so an event without one is an invalid output, not a
    # bad one.  The helper attaches the default rubric explanation unless a case sets its own.
    events = [e if (e.explanation is not None or not with_expl)
              else Event(t=e.t, span=e.span, category=e.category, mechanism=e.mechanism,
                         entity=e.entity, explanation=expl(), severity=e.severity,
                         whole_clip=e.whole_clip)
              for e in events]
    items = [e.to_dict(with_explanation=with_expl) for e in events]
    sev = severity if severity is not None else max((e.severity or 0 for e in events), default=0)
    dom = dominant if dominant is not None else (events[0].category if events else None)
    return json.dumps({"anomalies": items, "severity": sev, "dominant_category": dom,
                       "rationale": rationale})


# =================================================================================================
# 1. invalid is strictly below every valid answer
# =================================================================================================

def test_case1_invalid_is_below_the_valid_floor():
    r = row()
    invalid = R.score("this is not json", r)
    assert invalid.total == -2.0
    assert not invalid.valid
    # The worst a VALID answer can do, with every term at -1 and the full think penalty.
    floor = float(R.load_reward_config()["valid_floor"])
    assert invalid.total < floor

    worst = R.score(out([ev(t=4.8, category="C1", mechanism="vanish", cls="wall",
                            instance="back wall", severity=1, explanation=expl(
                                observed="no force acted on the wall",
                                violation="something happened"))]), r)
    assert worst.valid
    assert worst.total >= floor
    assert invalid.total < worst.total


def test_case1b_every_named_invalid_reason_is_reachable():
    """A parser failure must be attributable.  A run that reports 12 % invalid and cannot say
    which rule fired cannot be debugged."""
    r = row()
    cases = {
        "no_json": "",
        "bad_category": out([ev(category="C9")]),
        "time_out_of_range": out([ev(t=99.0)]),
        "bad_severity": out([ev(severity=7)]),
    }
    for expected, text in cases.items():
        got = R.score(text, r)
        assert not got.valid, expected
        assert got.reason == expected, (expected, got.reason)


# =================================================================================================
# 2-3. one-to-one matching; dense vs sparse
# =================================================================================================

def test_case2_one_prediction_cannot_cover_two_gold_events():
    golds = [ev(t=1.0, instance="left cup", cls="cup"), ev(t=1.2, instance="right cup", cls="cup")]
    preds = [ev(t=1.1, instance="left cup", cls="cup")]
    a = M.match(preds, golds, tau=TAU, duration_s=4.83, contract=C)
    assert len(a.pairs) == 1
    assert len(a.unmatched_gold) == 1


def test_case3_flooding_predictions_does_not_raise_loc_on_an_exhaustive_row():
    r = row()
    honest = R.score(out([ev(t=1.5)]), r)
    flood = R.score(out([ev(t=0.2, instance="a"), ev(t=1.0, instance="b"), ev(t=1.5),
                         ev(t=2.5, instance="c"), ev(t=3.5, instance="d")]), r)
    assert flood.terms["prec"] < honest.terms["prec"]
    assert flood.terms["count"] < honest.terms["count"]
    assert flood.total < honest.total


# =================================================================================================
# 4. extra correct events are NOT penalised on a partial row
# =================================================================================================

def test_case4_partial_rows_do_not_punish_unannotated_events():
    """77 % of Physion positives list one item.  Treating the others as false positives would
    train the model to under-report exactly where the annotation is thin (§2.1)."""
    partial = row(schema_id="salient_one", tier="A", exhaustive=False,
                  supervises_explanation=True)
    single = json.dumps({"anomalies": [ev(explanation=expl()).to_dict()]})
    assert "prec" not in R.score(single, partial).terms
    assert "count" not in R.score(single, partial).terms


# =================================================================================================
# 5. constant policies
# =================================================================================================

def test_case5_constant_empty_policy_does_not_beat_answering():
    positive = row()
    empty = R.score('{"anomalies": [], "severity": 0, "dominant_category": null}', positive)
    right = R.score(out([ev(explanation=expl())]), positive)
    assert empty.valid
    assert empty.total < right.total


def test_case5b_constant_policy_report_covers_the_degenerate_answers():
    rows = [row(), row(schema_id="verdict", tier="C", exhaustive=False)]
    report = R.constant_policy_report(rows)
    assert report                      # something is logged every step, or nothing is watched
    assert all(-2.0 <= v <= 1.0 for v in report.values())


# =================================================================================================
# 6. the empty-set cases
# =================================================================================================

def test_case6_clean_row_rewards_the_empty_list_and_punishes_invention():
    clean = row(schema_id="full_audit", tier="X0", events=[], clip_severity=0,
                dominant_category=None, exhaustive=True,
                flags={"negative_source": "human_verified"})
    empty = R.score('{"anomalies": [], "severity": 0, "dominant_category": null}', clean)
    invented = R.score(out([ev(explanation=expl())]), clean)
    assert empty.terms["count"] == 0.0
    assert empty.terms["sev"] == 1.0
    assert invented.terms["count"] < 0
    assert invented.total < empty.total


# =================================================================================================
# 7. the count cap
# =================================================================================================

def test_case7_count_is_capped_at_minus_one():
    r = row()
    many = [ev(t=min(4.8, 0.1 * i), instance="thing %d" % i) for i in range(1, 40)]
    scored = R.score(out(many), r)
    assert scored.terms["count"] == -1.0
    assert scored.total >= float(R.load_reward_config()["valid_floor"])


# =================================================================================================
# 8-9. witness vs boundary; the 2-tau cliff
# =================================================================================================

def test_case8_a_wide_span_earns_no_witness_credit_by_containment():
    gold = [ev(t=1.5, span=None)]
    wide = [ev(t=4.0, span=(0.0, 4.8))]
    a = M.match(wide, gold, tau=TAU, duration_s=4.83, contract=C)
    assert not a.pairs                       # 4.0 is beyond 2 tau of 1.5; the span buys nothing


def test_case9_witness_score_is_zero_beyond_two_tau():
    gold = ev(t=1.5)
    inside, d_in = M.witness_score(1.5 + 2 * TAU - 0.01, gold, tau=TAU)
    outside, d_out = M.witness_score(1.5 + 2 * TAU + 0.01, gold, tau=TAU)
    assert inside > 0
    assert outside == 0.0
    assert d_out > d_in


def test_case9b_span_and_witness_are_separate_terms():
    r = row(events=[ev(t=1.5, span=(1.4, 1.7))])
    right_time_wrong_span = R.score(out([ev(t=1.5, span=(0.0, 4.8), explanation=expl())]), r)
    assert right_time_wrong_span.terms["loc"] > 0.9
    assert right_time_wrong_span.terms["span"] < 0


# =================================================================================================
# 10. distinct instances
# =================================================================================================

def test_case10_two_cups_are_two_instances():
    a = ev(t=1.0, cls="cup", instance="left cup")
    b = ev(t=1.1, cls="cup", instance="right cup")
    from training.physics.contracts import duplicate_pairs
    assert duplicate_pairs([a, b], C) == []
    same = ev(t=1.1, cls="cup", instance="left cup")
    assert duplicate_pairs([a, same], C) == [(0, 1)]


def test_case10b_a_duplicate_event_is_an_invalid_output():
    r = row()
    twice = out([ev(t=1.5, explanation=expl()), ev(t=1.6, explanation=expl())])
    scored = R.score(twice, r)
    assert not scored.valid
    assert scored.reason == "duplicate_events"


# =================================================================================================
# 11. best match on salient_one
# =================================================================================================

def test_case11_salient_one_is_scored_against_the_best_compatible_gold():
    golds = [ev(t=0.5, instance="left cup", cls="cup"),
             ev(t=3.0, instance="right cup", cls="cup")]
    r = row(schema_id="salient_one", tier="A", events=golds, exhaustive=False,
            supervises_explanation=True)
    second = json.dumps({"anomalies": [ev(t=3.0, instance="right cup", cls="cup",
                                          explanation=expl()).to_dict()]})
    assert R.score(second, r).terms["loc"] == pytest.approx(1.0, abs=1e-6)


# =================================================================================================
# 12. verification negatives and ambiguous windows
# =================================================================================================

def test_case12_verification_negative_and_ambiguous():
    neg = row(schema_id="verify_window", tier="X0", events=[], exhaustive=False, present=False,
              window=(1.0, 2.5), duration_s=1.5, clip_severity=0, dominant_category=None,
              flags={"negative_source": "human_verified"})
    said_no = R.score('{"present": false, "why_plausible": "the cup is occluded, nothing else"}',
                      neg)
    said_yes = R.score(json.dumps({"present": True,
                                   "event": ev(t=0.5, explanation=expl()).to_dict()}), neg)
    assert said_no.terms["verify"] == 1.0
    assert said_yes.terms["verify"] == -1.0

    amb = row(schema_id="verify_window", tier="X", events=[], exhaustive=False, ambiguous=True,
              present=None, window=(1.0, 2.5), duration_s=1.5, clip_severity=None,
              dominant_category=None)
    assert R.score('{"present": false, "why_plausible": "unclear"}', amb).terms["verify"] == 0.0


# =================================================================================================
# 13. cropped partial rows
# =================================================================================================

def test_case13_a_cropped_partial_row_has_no_clip_level_labels():
    from scripts.physion.crop_labels import CropStats, crop_labels, index_events
    import random
    r = row(schema_id="salient_one", tier="A", exhaustive=False,
            events=[ev(t=1.5), ev(t=3.0, instance="right cup", cls="cup")],
            clip_severity=3, dominant_category="C6", duration_s=7.8, clip_duration_s=7.8)
    stats = CropStats()
    cropped = crop_labels(index_events(r), random.Random(0), contract=C, stats=stats)
    assert cropped.clip_severity is None
    assert cropped.dominant_category is None
    assert cropped.duration_s <= 4.5
    assert stats.n_clip_labels_omitted == 1


def test_case13b_an_event_clipped_by_the_crop_loses_its_severity():
    from scripts.physion.crop_labels import CropStats, crop_labels, index_events
    import random

    class FixedRandom(random.Random):
        def uniform(self, a, b):
            return 3.0 if b > 2.0 else a
        def random(self):
            return 0.9                      # label-independent start

    r = row(schema_id="full_audit", tier="X", exhaustive=True,
            events=[ev(t=3.2, span=(1.0, 4.0))], duration_s=7.8, clip_duration_s=7.8)
    stats = CropStats()
    cropped = crop_labels(index_events(r), FixedRandom(1), contract=C, stats=stats)
    if cropped.events:
        e = cropped.events[0]
        if e.flags.get("clipped_by_crop"):
            assert e.severity is None


# =================================================================================================
# 14. null instance
# =================================================================================================

def test_case14_a_null_instance_costs_when_several_instances_exist():
    golds = [ev(t=1.0, cls="cup", instance="left cup"),
             ev(t=3.0, cls="cup", instance="right cup")]
    named = ev(t=1.0, cls="cup", instance="left cup")
    unnamed = ev(t=1.0, cls="cup", instance=None)
    ok_named, cost_named, _ = M.compatible(named, golds[0], contract=C, n_gold_instances=2)
    ok_null, cost_null, _ = M.compatible(unnamed, golds[0], contract=C, n_gold_instances=2)
    assert ok_named and ok_null
    assert cost_null > cost_named


def test_case14b_grounded_and_class_level_matches_are_distinguished():
    gold = ev(t=1.0, cls="cup", instance="left cup", entity_id="cup_1",
              aliases=("the left cup",))
    pred_alias = ev(t=1.0, cls="cup", instance="the left cup")
    pred_class = ev(t=1.0, cls="cup", instance="some cup")
    _, _, g1 = M.compatible(pred_alias, gold, contract=C)
    _, _, g2 = M.compatible(pred_class, gold, contract=C)
    assert g1 == M.GROUNDED
    assert g2 == M.CLASS_LEVEL


# =================================================================================================
# 15-16. think penalty; bounds
# =================================================================================================

def test_case15_think_over_budget_is_penalised_and_capped():
    r = row(schema_id="salient_one", tier="A", exhaustive=False, supervises_explanation=True)
    body = json.dumps({"anomalies": [ev(explanation=expl()).to_dict()]})
    short = R.score("<think>%s</think>%s" % ("word " * 50, body), r)
    long = R.score("<think>%s</think>%s" % ("word " * 2000, body), r)
    assert short.p_len == 0.0
    assert long.p_len == pytest.approx(0.25)
    assert long.total == pytest.approx(short.total - 0.25, abs=1e-6)


def test_case15b_think_is_invalid_on_a_list_schema():
    r = row()
    scored = R.score("<think>hmm</think>" + out([ev(explanation=expl())]), r)
    assert not scored.valid
    assert scored.reason == "think_not_allowed"


def test_case16_every_term_stays_in_bounds_and_the_total_respects_the_floor():
    rows = [row(),
            row(schema_id="verdict", tier="C", exhaustive=False),
            row(schema_id="salient_one", tier="A", exhaustive=False, supervises_explanation=True),
            row(schema_id="full_audit", tier="X0", events=[], clip_severity=0,
                dominant_category=None, exhaustive=True,
                flags={"negative_source": "human_verified"})]
    answers = [out([ev(t=0.1, explanation=expl())]),
               '{"anomalous": true, "severity": 5, "dominant_category": "C1"}',
               json.dumps({"anomalies": [ev(t=4.8, explanation=expl()).to_dict()]}),
               out([ev(t=0.1, explanation=expl()), ev(t=4.0, instance="other",
                                                      explanation=expl())])]
    floor = float(R.load_reward_config()["valid_floor"])
    for r, a in zip(rows, answers):
        scored = R.score(a, r)
        if not scored.valid:
            continue
        for name, value in scored.terms.items():
            assert -1.0 - 1e-9 <= value <= 1.0 + 1e-9, (name, value)
        assert floor - 1e-9 <= scored.total <= 1.0 + 1e-9


# =================================================================================================
# 17. expl_struct: a cause claim in `observed` fails; a visible claim passes
# =================================================================================================

def test_case17_observed_may_not_claim_a_cause():
    assert not R.observed_is_admissible("no force acted on the cup")
    assert R.observed_is_admissible(
        "the cup rotates at 1.5 s while nothing visible touches it")
    assert not R.observed_is_admissible("the cup moves because the table tilted")
    # "nothing pushed it" is a cause claim; qualifying it to what is visible is not.
    assert not R.observed_is_admissible("nothing pushed the cup")
    assert R.observed_is_admissible("nothing visible pushed the cup")


def test_case17b_the_two_explanations_score_differently():
    r = row(schema_id="salient_one", tier="X", exhaustive=False, events=[ev(t=1.5)],
            supervises_explanation=True)
    bad = json.dumps({"anomalies": [ev(t=1.5, explanation=expl(
        observed="no force acted on the purple item at 1.5 s")).to_dict()]})
    good = json.dumps({"anomalies": [ev(t=1.5, explanation=expl(
        observed=("the purple item on the left starts moving at 1.5 s while nothing visible "
                  "touches it"))).to_dict()]})
    assert R.score(good, r).terms["expl_struct"] > R.score(bad, r).terms["expl_struct"]


def test_case17c_violation_must_name_the_mechanism_quantity():
    assert R.violation_names_quantity("it starts moving from rest with no contact",
                                      "sudden_start")
    assert not R.violation_names_quantity("it looks wrong", "sudden_start")
    assert R.violation_names_quantity("anything at all", "other")        # C8 has no quantity


# =================================================================================================
# 18. context probes: the answer must move with the evidence
# =================================================================================================

def probe_row(cause_visible: bool) -> Row:
    return Row(row_id="p", schema_id="context_probe", tier="R+", duration_s=1.6,
               clip_duration_s=5.0, window=(1.0, 2.6), events=[],
               explained=(True if cause_visible else "uncertain"),
               cause_visible=cause_visible,
               gold_alternative=(None if cause_visible else "offscreen_interaction"))


def test_case18_asserting_a_violation_on_a_plausible_window_is_minus_one():
    answer = json.dumps({"explained": False, "cause": None,
                         "alternatives": [{"cause": "none", "plausible": False, "why": "-"}]})
    assert R.score(answer, probe_row(False)).terms["probe"] == -1.0
    assert R.score(answer, probe_row(True)).terms["probe"] == -1.0


def test_case18b_uncertain_with_the_offscreen_alternative_is_plus_one():
    answer = json.dumps({"explained": "uncertain", "cause": None,
                         "alternatives": [{"cause": "offscreen_interaction", "plausible": True,
                                           "why": "the push would be before this window"}]})
    assert R.score(answer, probe_row(False)).terms["probe"] == 1.0


def test_case18c_claiming_true_without_the_cause_is_minus_one():
    answer = json.dumps({"explained": True, "cause": "the hand pushes it",
                         "alternatives": [{"cause": "none", "plausible": False, "why": "-"}]})
    assert R.score(answer, probe_row(False)).terms["probe"] == -1.0
    assert R.score(answer, probe_row(True)).terms["probe"] == 1.0


def test_case18d_one_constant_answer_cannot_win_both_halves():
    for answer in (
            json.dumps({"explained": True, "cause": "x",
                        "alternatives": [{"cause": "none", "plausible": False, "why": "-"}]}),
            json.dumps({"explained": "uncertain", "cause": None,
                        "alternatives": [{"cause": "offscreen_interaction", "plausible": True,
                                          "why": "-"}]})):
        a = R.score(answer, probe_row(True)).terms["probe"]
        b = R.score(answer, probe_row(False)).terms["probe"]
        assert not (a == 1.0 and b == 1.0)


# =================================================================================================
# 19. contrast: the clip choice and the placement are separate terms
# =================================================================================================

def contrast_row() -> Row:
    return Row(row_id="c", schema_id="contrast", tier="K", duration_s=4.83,
               clip_duration_s=4.83, implausible="B", events=[ev(t=1.5)],
               video_ids=["clean", "glitched"], supervises_explanation=False)


def test_case19_naming_the_clean_sibling_is_minus_one():
    answer = json.dumps({"implausible": "A", "event": ev(t=1.5).to_dict(with_explanation=False)})
    assert R.score(answer, contrast_row()).terms["contrast"] == -1.0


def test_case19b_right_clip_wrong_place_is_contrast_plus_one_and_loc_minus_one():
    answer = json.dumps({"implausible": "B",
                         "event": ev(t=4.8).to_dict(with_explanation=False)})
    scored = R.score(answer, contrast_row())
    assert scored.terms["contrast"] == 1.0
    assert scored.terms["loc"] == -1.0


# =================================================================================================
# 20. injected edits must be named as edits
# =================================================================================================

def edit_row() -> Row:
    return Row(row_id="e", schema_id="salient_one", tier="R+", duration_s=4.83,
               clip_duration_s=4.83, events=[ev(t=1.5, category="C6",
                                                mechanism="sudden_start")],
               gold_alternative="edit_or_cut", supervises_explanation=True,
               flags={"injected_edit": True})


def test_case20_an_edit_explained_without_the_edit_alternative_loses_the_check():
    without = json.dumps({"anomalies": [ev(t=1.5, explanation=expl(
        alternatives=(("none", False, "nothing else explains it"),))).to_dict()]})
    with_edit = json.dumps({"anomalies": [ev(t=1.5, explanation=expl(
        alternatives=(("edit_or_cut", True, "the frame jumps at 1.5 s"),))).to_dict()]})
    r = edit_row()
    assert R.score(with_edit, r).terms["expl_struct"] > R.score(without, r).terms["expl_struct"]
    checks = R.score(without, r).detail["expl_checks"][0]["checks"]
    assert checks["gold_alternative_marked"] is False


# =================================================================================================
# 21. the opt-in verdict decision term (O1, 2026-10-05)
# =================================================================================================

def decision_cfg(**extra):
    base = R.load_reward_config()
    cfg = dict(base, **extra)
    cfg["weights"] = dict(base["weights"], decision=1.0)
    return cfg


def say(anomalous, severity, dominant):
    return json.dumps({"anomalous": anomalous, "severity": severity,
                       "dominant_category": dominant})


def verdict_rows():
    anomalous = row(schema_id="verdict", tier="C", exhaustive=False, events=[ev(severity=1)])
    clean = row(schema_id="verdict", tier="N", events=[], exhaustive=False)
    return anomalous, clean


def test_case21_the_decision_term_is_off_by_default():
    anomalous, clean = verdict_rows()
    for r in (anomalous, clean):
        for ans in (say(False, 0, None), say(True, 1, "C6")):
            assert "decision" not in R.score(ans, r).terms


def test_case21b_a_wrong_call_scores_below_a_right_call_with_the_wrong_category():
    # Without the term the two are near-tied (-0.2 vs 0.0): the drift every RL run showed.
    anomalous, _ = verdict_rows()
    cfg = decision_cfg()
    wrong_call = R.score(say(False, 0, None), anomalous, reward_cfg=cfg)
    wrong_cat = R.score(say(True, 1, "C1"), anomalous, reward_cfg=cfg)
    assert wrong_call.terms["decision"] == -1.0 and wrong_cat.terms["decision"] == 1.0
    assert wrong_call.total < wrong_cat.total - 1.0 + 1e-9


def test_case21c_a_wrong_call_forfeits_the_severity_credit():
    anomalous, clean = verdict_rows()
    assert R.score(say(False, 0, None), anomalous).terms["sev"] > 0         # default: partial credit
    gated = R.score(say(False, 0, None), anomalous, reward_cfg=decision_cfg())
    assert gated.terms["sev"] == -1.0
    ungated = R.score(say(False, 0, None), anomalous,
                      reward_cfg=decision_cfg(verdict_gate_sev=False))
    assert ungated.terms["sev"] > 0
    assert R.score(say(True, 1, "C6"), clean, reward_cfg=decision_cfg()).terms["decision"] == -1.0


def test_case21d_no_constant_call_wins_both_classes():
    anomalous, clean = verdict_rows()
    cfg = decision_cfg()
    for ans in (say(False, 0, None), say(True, 1, "C6"), say(True, 1, "C1")):
        totals = [R.score(ans, r, reward_cfg=cfg).total for r in (anomalous, clean)]
        assert min(totals) <= -1.0 + 1e-9                    # each constant fails one class fully
        assert all(-1.25 <= t <= 1.0 for t in totals)
