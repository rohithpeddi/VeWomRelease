"""Layer 5: warp, assignment, precedence, timing, diff and the verdict (§7)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.comparison import (
    VERDICT_DIFFERENT_OUTCOME, VERDICT_SAME_EVENT, VERDICT_UNDECIDABLE, assign_spans, build_warp,
    classify_entries, collapse_nested, compose_explanation, fold_by_family, match_events,
    match_links, order_agreement, pair_cost, pair_verdict, timing_report,
)
from evaluation.agentic_pro.participants import MATCH_LEVEL_CLASS, MATCH_LEVEL_INSTANCE, match_level
from evaluation.agentic_pro.records import (
    ENTRY_HALLUCINATED, ENTRY_MATCHED, ENTRY_MISSING, ENTRY_SUBSTITUTED, ENTRY_UNOBSERVABLE,
    IDENTITY_AMBIGUOUS, IDENTITY_MATCHED, OBSERVED, UNOBSERVABLE, DiffEntry, Judgement,
)
from evaluation.agentic_pro.taxonomy import load_config
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
COMP = {**(CFG.get("comparison") or {}), "window_s": 1.0}


# ---------------------------------------------------------------------------------------------
# The warp (time only)
# ---------------------------------------------------------------------------------------------


def test_the_warp_maps_time_and_nothing_else():
    warp = build_warp([(0.0, 0.0), (2.0, 3.0)], 1.5)
    assert warp.to_gen(0.0) == pytest.approx(0.0)
    assert warp.to_gen(2.0) == pytest.approx(3.0)
    assert warp.to_gen(1.0) == pytest.approx(1.5)
    assert warp.to_orig(warp.to_gen(1.3)) == pytest.approx(1.3, abs=1e-6)


def test_a_tempo_ratio_outside_the_range_is_kept_and_flagged():
    warp = build_warp(None, 9.0, max_ratio=3.0)
    assert not warp.in_range
    assert warp.to_dict()["ratio"] == 9.0


# ---------------------------------------------------------------------------------------------
# §7.1 step 2-3 Assignment and entries
# ---------------------------------------------------------------------------------------------


def _pair(primary_o, primary_g, **kw):
    o = fx.span("I-o-1", 0, 30, tup=fx.tuple_(primary=primary_o))
    g = fx.span("I-g-1", 0, 30, tup=fx.tuple_(primary=primary_g))
    warp = build_warp(None, 1.0)
    assignment = assign_spans([o], [g], warp, COMP)
    return classify_entries([o], [g], assignment, warp, COMP, **kw)


def test_two_same_class_objects_are_never_silently_the_same_object():
    """§13.5: the swapped object is ``substituted`` with ``what_differs: [instance]``, never
    ``matched``.  A comparison that treats two cups as one reports a pour into the wrong cup as a
    success."""
    a = fx.entity("cup_1", "cup", "P2", IDENTITY_MATCHED)
    b = fx.entity("cup_9", "cup", "P5", IDENTITY_MATCHED)
    entries = _pair(a, b)
    matched = [e for e in entries if e.entry_type == ENTRY_MATCHED]
    subs = [e for e in entries if e.entry_type == ENTRY_SUBSTITUTED]
    assert not matched
    assert subs and "instance" in subs[0].what_differs


def test_an_instance_matched_pair_is_matched():
    a = fx.entity("cup_1", "cup", "P2", IDENTITY_MATCHED)
    b = fx.entity("cup_1g", "cup", "P2", IDENTITY_MATCHED)
    entries = _pair(a, b)
    assert [e.entry_type for e in entries] == [ENTRY_MATCHED]


def test_an_ambiguous_identity_is_only_class_level():
    a = fx.entity("cup_1", "cup", "P2", IDENTITY_MATCHED)
    b = fx.entity("cup_1g", "cup", "P2", IDENTITY_AMBIGUOUS)
    assert match_level(a, b) == MATCH_LEVEL_CLASS


def test_concurrent_interactions_both_match():
    """§13.5: the assignment matches both; neither is ``missing``."""
    warp = build_warp(None, 1.0)
    o = [fx.span("I-o-1", 0, 30, tup=fx.tuple_("pour", fx.entity("milk_2", "milk", "P3"))),
         fx.span("I-o-2", 0, 30, tup=fx.tuple_("hold", fx.entity("bowl_1", "bowl", "P4"),
                                               sct="contact/hold"))]
    g = [fx.span("I-g-1", 0, 30, tup=fx.tuple_("pour", fx.entity("milk_2g", "milk", "P3"))),
         fx.span("I-g-2", 0, 30, tup=fx.tuple_("hold", fx.entity("bowl_1g", "bowl", "P4"),
                                               sct="contact/hold"))]
    entries = classify_entries(o, g, assign_spans(o, g, warp, COMP), warp, COMP)
    assert sorted(e.entry_type for e in entries) == [ENTRY_MATCHED, ENTRY_MATCHED]


def test_a_repeated_interaction_matches_occurrence_by_occurrence():
    """pour, pause, pour: a generation with ONE pour has one ``missing``."""
    warp = build_warp(None, 1.0)
    o = [fx.span("I-o-1", 0, 30, occurrence=0), fx.span("I-o-2", 90, 120, occurrence=1)]
    g = [fx.span("I-g-1", 0, 30, occurrence=0)]
    entries = classify_entries(o, g, assign_spans(o, g, warp, COMP), warp, COMP,
                               gen_end_s=10.0)
    kinds = sorted(e.entry_type for e in entries)
    assert kinds == [ENTRY_MATCHED, ENTRY_MISSING]
    assert [e.orig_id for e in entries if e.entry_type == ENTRY_MISSING] == ["I-o-2"]


def test_a_generated_span_with_no_counterpart_is_hallucinated():
    warp = build_warp(None, 1.0)
    o = []
    g = [fx.span("I-g-1", 0, 30)]
    entries = classify_entries(o, g, assign_spans(o, g, warp, COMP), warp, COMP)
    assert [e.entry_type for e in entries] == [ENTRY_HALLUCINATED]


def test_a_participant_outside_the_generated_vocabulary_is_unobservable_not_missing():
    warp = build_warp(None, 1.0)
    o = [fx.span("I-o-1", 0, 30, tup=fx.tuple_(primary=fx.entity("x_1", "sauce", "P7")))]
    entries = classify_entries(o, [], assign_spans(o, [], warp, COMP), warp, COMP,
                               absent_participants={"P7"})
    assert entries[0].entry_type == ENTRY_UNOBSERVABLE
    assert entries[0].reason == "perception_gap"
    assert entries[0].evidence_status == UNOBSERVABLE


def test_the_time_gate_forbids_matches_across_the_clip():
    warp = build_warp(None, 1.0)
    o = [fx.span("I-o-1", 0, 30)]
    g = [fx.span("I-g-1", 600, 630)]
    entries = classify_entries(o, g, assign_spans(o, g, warp, COMP), warp, COMP)
    assert sorted(e.entry_type for e in entries) == [ENTRY_HALLUCINATED, ENTRY_MISSING]


def test_pair_cost_rises_with_the_timing_residual():
    o = fx.span("I-o-1", 0, 30)
    near = fx.span("I-g-1", 0, 30)
    far = fx.span("I-g-2", 60, 90)
    warp = build_warp(None, 1.0)
    assert pair_cost(o, near, warp, COMP)[0] < pair_cost(o, far, warp, COMP)[0]


# ---------------------------------------------------------------------------------------------
# §7.1 steps 4-5 Precedence and timing
# ---------------------------------------------------------------------------------------------


def test_order_is_measured_on_matched_pairs_and_not_read_from_the_warp():
    """A monotone warp path cannot represent a reordering, so order is counted afterwards."""
    orig = {"I-o-1": fx.span("I-o-1", 0, 20), "I-o-2": fx.span("I-o-2", 60, 80)}
    gen = {"I-g-1": fx.span("I-g-1", 60, 80), "I-g-2": fx.span("I-g-2", 0, 20)}
    entries = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1"), DiffEntry(ENTRY_MATCHED, "I-o-2", "I-g-2")]
    tau, inverted = order_agreement(entries, orig, gen, build_warp(None, 1.0))
    assert tau == -1.0
    assert inverted == [("I-o-1", "I-o-2")]


def test_order_is_not_applicable_under_two_matched_pairs():
    tau, inverted = order_agreement([DiffEntry(ENTRY_MATCHED, "a", "b")], {}, {},
                                    build_warp(None, 1.0))
    assert tau is None and inverted == []


def test_timing_is_reported_apart_from_matching():
    entries = [DiffEntry(ENTRY_MATCHED, "a", "b", onset_residual_s=0.1),
               DiffEntry(ENTRY_MATCHED, "c", "d", onset_residual_s=0.9)]
    out = timing_report(entries, tol=0.25)
    assert out["n"] == 2
    assert out["residual_over_tol"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# §7.1 step 6 Events and links
# ---------------------------------------------------------------------------------------------


def test_events_are_matched_by_interaction_membership_not_by_description():
    entries = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1"), DiffEntry(ENTRY_MATCHED, "I-o-2", "I-g-2")]
    o = [fx.event("E-o-1", interactions=["I-o-1", "I-o-2"])]
    g = [fx.event("E-g-1", interactions=["I-g-1", "I-g-2"])]
    out = match_events(o, g, entries, jaccard_min=0.5)
    assert [e.entry_type for e in out] == [ENTRY_MATCHED]


def test_a_link_whose_endpoint_has_no_counterpart_is_unobservable():
    out = match_links([fx.link("L-o-1", "I-o-1", "I-o-2")], [], [])
    assert out[0].entry_type == ENTRY_UNOBSERVABLE
    assert out[0].reason == "perception_gap"


def test_a_link_with_matched_endpoints_and_the_same_family_matches():
    entries = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1"), DiffEntry(ENTRY_MATCHED, "I-o-2", "I-g-2")]
    o = [fx.link("L-o-1", "I-o-1", "I-o-2", family="transfer")]
    g = [fx.link("L-g-1", "I-g-1", "I-g-2", family="transfer")]
    out = match_links(o, g, entries)
    assert [e.entry_type for e in out] == [ENTRY_MATCHED]


# ---------------------------------------------------------------------------------------------
# §7.4 Verdict
# ---------------------------------------------------------------------------------------------


def test_a_family_folds_its_judgements_to_one_vote():
    js = [Judgement("a", "different", "contact", ["contact"]),
          Judgement("b", "different", "contact", ["contact"]),
          Judgement("c", "same", "contact", ["contact"])]
    groups = fold_by_family(js)
    assert set(groups) == {"contact"}
    assert groups["contact"]["vote"] == "different"


def test_a_tied_family_does_not_vote():
    js = [Judgement("a", "different", "contact", ["contact"]),
          Judgement("b", "same", "contact", ["contact"])]
    assert fold_by_family(js) == {}


def test_an_unobserved_judgement_does_not_vote():
    js = [Judgement("a", "different", "contact", ["contact"], evidence_status=UNOBSERVABLE)]
    assert fold_by_family(js) == {}


def test_three_families_with_a_two_thirds_majority_do_not_reach_the_threshold():
    js = [Judgement("a", "different", "contact", ["contact"]),
          Judgement("b", "different", "relation", ["relation"]),
          Judgement("c", "same", "pose", ["pose"])]
    out = pair_verdict(js, min_sources=2, majority=0.7)
    assert out["outcome"] == VERDICT_UNDECIDABLE


def test_the_verdict_has_only_three_values():
    for js in ([], [Judgement("a", "same", "contact", ["contact"])],
               [Judgement("a", "same", "contact", ["contact"]),
                Judgement("b", "same", "relation", ["relation"])]):
        assert pair_verdict(js)["outcome"] in (VERDICT_SAME_EVENT, VERDICT_DIFFERENT_OUTCOME,
                                               VERDICT_UNDECIDABLE)


def test_the_composition_names_every_failed_predicate_and_implausible_verdict():
    """The paraphrase is checked against this: an omission is how a summary turns a failure into
    a success."""
    from evaluation.agentic_pro.records import SemanticDiff
    diff = SemanticDiff("o", "g")
    diff.interactions = [DiffEntry(ENTRY_MISSING, "I-o-1", "", reason="never_started")]
    text = compose_explanation(diff, ["P3 inside P4"], ["P-g-03"])
    assert "P3 inside P4" in text and "P-g-03" in text and "never_started" in text
