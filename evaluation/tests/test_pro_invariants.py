"""
The invariant fixtures of §13.5 — every one must pass before any run.

These are not unit tests of convenience.  Each one asserts a property the design promises and
that r0.1 or r0.2 got wrong, and the reason the property matters is stated in the test, because a
failing assertion here means a number could be reported that the evidence does not support.
"""

from __future__ import annotations

import random

import pytest

from evaluation.agentic_pro import comparison as L5
from evaluation.agentic_pro import scores as SC
from evaluation.agentic_pro.execution import CapLedger, ExecutionProfile, ProfileMismatch, require_same_profile
from evaluation.agentic_pro.records import (
    ENTRY_HALLUCINATED, ENTRY_MATCHED, ENTRY_MISSING, ENTRY_UNOBSERVABLE, IMPACT_EVENT,
    IMPACT_NONE, OBSERVED, OMITTED, STATUS_CONFIRMED, STATUS_OMITTED, STATUS_UNRESOLVED,
    UNOBSERVABLE, UNRESOLVED, VERDICT_IMPLAUSIBLE, VERDICT_PLAUSIBLE, VERDICT_UNDETERMINED,
    DiffEntry, Judgement, PlausibilityVerdict,
)
from evaluation.agentic_pro.taxonomy import CATEGORIES, load_config, load_taxonomy
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
TAX = load_taxonomy()
WE, WI = TAX.w_extent, TAX.w_impact


# ---------------------------------------------------------------------------------------------
# Bounded rates (§8.1)
# ---------------------------------------------------------------------------------------------


def test_every_rate_is_in_zero_one_with_overlapping_defects_at_max_severity():
    """Random overlapping defects at the maximum multiplier must still give a rate in [0, 1].

    The construction that guarantees it: a cell contributes ONCE with the largest multiplier
    touching it, and every multiplier is <= 1.  Without the cap, a cup that hovers and flickers in
    one second would contribute twice for one second of footage.
    """
    rng = random.Random(7)
    for trial in range(25):
        exp = fx.exposure({"cup_1": 1.0, "table_1": 1.0}, n_frames=20,
                          unprocessed=[f for f in range(20) if rng.random() < 0.3])
        anns = []
        for k in range(rng.randint(1, 8)):
            a, b = sorted(rng.sample(range(20), 2))
            anns.append(fx.annotation(f"A-{k}", category="C4", mechanism="hover", start=a, end=b,
                                      extent=3, impact=IMPACT_EVENT))
        b = SC.rate(exp, anns, "C4", WE, WI)
        assert 0.0 <= b.lower <= b.upper <= 1.0, (trial, b.to_dict())
        m, cells = SC.mass(exp, anns, "C4", WE, WI)
        u, _ = SC.mass(exp, anns, "C4", WE, WI, pending=True, exclude=cells)
        assert m + u <= exp.E_observed + 1e-9


# ---------------------------------------------------------------------------------------------
# Missing evidence never improves a headline (§0.2 rule 2)
# ---------------------------------------------------------------------------------------------


def _pipeline_headlines(unprocessed, annotations, verdicts, entries, n_unknown_gen=0.0):
    """Run records -> eligibility -> aggregation and return the headline of every score."""
    exp = fx.exposure({"cup_1": 0.5, "table_1": 0.8}, n_frames=30, unprocessed=unprocessed)
    orig_exp = fx.exposure({"cup_1": 0.5, "table_1": 0.8}, n_frames=30)
    pv = SC.per_video(exp, annotations, verdicts, CFG, orig_exposure=orig_exp,
                      orig_annotations=[], n_unknown_interactions=n_unknown_gen)
    prf = SC.prf(entries, n_unknown_gen=n_unknown_gen)
    return {
        "anomaly_quality": pv["anomaly_quality"]["headline"],          # UP: lower bound
        "plausibility_rate": pv["plausibility_rate"]["headline"],      # UP: lower bound
        "rate_excess_C4": pv["rate_excess"]["C4"]["headline"],         # DOWN: upper bound
        "interaction_f1": prf["f1"].headline,                          # UP: lower bound
    }


def test_removing_evidence_never_improves_headline():
    """Delete caches, windows, looks and budget; every headline must move the conservative way.

    Higher-is-better headlines may only fall, lower-is-better ones may only rise.  This is the
    mechanism behind "missing evidence never raises a score"; before r0.2 it was a sentence.
    """
    anns = [fx.annotation("A-1", "C4", "hover", 0, 10, impact=IMPACT_NONE),
            fx.annotation("A-2", "C6", "antigravity", 12, 18, impact=IMPACT_NONE)]
    verdicts = [PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE),
                PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_PLAUSIBLE)]
    entries = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1"), DiffEntry(ENTRY_MATCHED, "I-o-2", "I-g-2")]
    base = _pipeline_headlines([], anns, verdicts, entries)

    # (a) a cache went missing: frames become unprocessed on the TIMELINE
    degraded_cache = _pipeline_headlines(range(10, 20), anns, verdicts, entries)
    # (b) the confirmation looks did not settle: a confirmed annotation becomes unresolved
    anns_unresolved = [fx.annotation("A-1", "C4", "hover", 0, 10, status=STATUS_UNRESOLVED,
                                     evidence_status=UNRESOLVED, impact=IMPACT_NONE),
                       anns[1]]
    degraded_looks = _pipeline_headlines([], anns_unresolved, verdicts, entries)
    # (c) a cap stopped a rubric: a decided verdict becomes undetermined/omitted
    verdicts_capped = [verdicts[0],
                       PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_UNDETERMINED,
                                           "cap:l4.max_rubrics", evidence_status=OMITTED)]
    degraded_budget = _pipeline_headlines([], anns, verdicts_capped, entries)
    # (d) windows the generation never processed: unknown mass from the timeline, no entry at all
    degraded_windows = _pipeline_headlines([], anns, verdicts, entries, n_unknown_gen=2.0)
    # (e) an entry became a perception gap
    entries_gap = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1"),
                   DiffEntry(ENTRY_UNOBSERVABLE, "I-o-2", "", evidence_status=UNOBSERVABLE, side="gen")]
    degraded_entry = _pipeline_headlines([], anns, verdicts, entries_gap)

    up = ("anomaly_quality", "plausibility_rate", "interaction_f1")
    down = ("rate_excess_C4",)
    for name, degraded in (("cache", degraded_cache), ("looks", degraded_looks),
                           ("budget", degraded_budget), ("windows", degraded_windows),
                           ("entry", degraded_entry)):
        for key in up:
            assert degraded[key] <= base[key] + 1e-9, f"{name}: {key} rose from {base[key]} to {degraded[key]}"
        for key in down:
            assert degraded[key] >= base[key] - 1e-9, f"{name}: {key} fell from {base[key]} to {degraded[key]}"


def test_unprocessed_windows_add_unknown_mass_although_no_entry_exists():
    """Three generated windows set ``not_processed`` put ``ρ_o · 3`` into the conservative bound.

    A window the caches never processed produced no tuple, so there is nothing to mark
    ``unobservable``; counting the unknown from the RECORDS would treat it as empty footage.
    """
    rho = 0.8
    n_unknown = SC.unknown_interactions(rho, 3)
    assert n_unknown == pytest.approx(2.4)
    entries = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1")]
    with_unknown = SC.prf(entries, n_unknown_gen=n_unknown)["f1"]
    without = SC.prf(entries)["f1"]
    assert with_unknown.lower < without.lower
    assert with_unknown.point == without.point       # the point estimate is untouched


def test_known_empty_window_adds_nothing():
    """A PROCESSED window with no tuple is ``known_empty`` and carries no unknown mass."""
    rec = fx.window("W-0", 0, 29, interactions=[])
    assert rec.known_empty and rec.processed
    assert SC.unknown_interactions(0.8, 0) == 0.0


# ---------------------------------------------------------------------------------------------
# Caps (§9.3)
# ---------------------------------------------------------------------------------------------


def test_cap_exhaustion_is_recorded_and_never_favourable():
    ledger = CapLedger()
    kept, dropped = ledger.take("l1.max_candidates", list(range(10)), 4)
    assert len(kept) == 4 and len(dropped) == 6
    assert ledger.to_dict()["caps_fired"]["l1.max_candidates"] == 6
    assert ledger.any_fired

    uncapped = [fx.annotation(f"A-{i}", "C4", "hover", i, i + 2, impact=IMPACT_NONE) for i in range(4)]
    capped = list(uncapped[:2]) + [
        fx.annotation(f"A-{i}", "C4", "hover", i, i + 2, status=STATUS_OMITTED,
                      evidence_status=OMITTED, impact=IMPACT_NONE) for i in (2, 3)]
    exp = fx.exposure(n_frames=30)
    base = SC.rate(exp, uncapped, "C4", WE, WI)
    with_cap = SC.rate(exp, capped, "C4", WE, WI)
    assert with_cap.upper >= base.upper - 1e-9       # a lower-is-better headline may only rise


def test_l4_verdict_whose_backlink_was_omitted_stays_undetermined():
    """§9.2: a verdict is never decided on a confirmation that did not run."""
    from evaluation.agentic_pro.plausibility import back_link
    ann = fx.annotation("A-L4-1", "C4", "no_response", 0, 5, status=STATUS_OMITTED,
                        evidence_status=OMITTED)
    v = PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_IMPLAUSIBLE, "precheck:no_response",
                            anomaly_ids=["A-L4-1"])
    back_link([v], [ann])
    assert v.verdict == VERDICT_UNDETERMINED
    assert v.evidence_status == OMITTED
    assert "omitted" in v.explanation


def test_rejected_backlink_never_becomes_plausible():
    """The looks rejecting a candidate says nothing about the interaction being SOUND."""
    from evaluation.agentic_pro.records import STATUS_REJECTED
    from evaluation.agentic_pro.plausibility import back_link
    ann = fx.annotation("A-L4-2", "C4", "no_response", 0, 5, status=STATUS_REJECTED)
    v = PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_IMPLAUSIBLE, "precheck:no_response",
                            anomaly_ids=["A-L4-2"])
    back_link([v], [ann])
    assert v.verdict == VERDICT_UNDETERMINED
    assert v.verdict != VERDICT_PLAUSIBLE


# ---------------------------------------------------------------------------------------------
# Premature termination (§3.1, §7.1 step 3)
# ---------------------------------------------------------------------------------------------


def test_premature_termination_is_observed_absence_not_unknown():
    """A generation ending at 40 % of ``H_ref``: the original's later spans are ``missing /
    not_reached`` — observed absent — and none of it is unknown mass."""
    warp = L5.build_warp(None, 1.0)
    orig = [fx.span("I-o-1", 0, 20), fx.span("I-o-2", 60, 80)]
    gen = [fx.span("I-g-1", 0, 20)]
    assignment = L5.assign_spans(orig, gen, warp, dict(CFG.get("comparison") or {}))
    entries = L5.classify_entries(orig, gen, assignment, warp, dict(CFG.get("comparison") or {}),
                                  gen_end_s=1.0)
    missed = [e for e in entries if e.orig_id == "I-o-2"]
    assert missed, "the unreached original span must appear in the diff"
    e = missed[0]
    assert e.entry_type == ENTRY_MISSING
    assert e.reason == "not_reached"
    assert e.evidence_status == OBSERVED and e.outcome == "absent"
    # and it counts against recall in EVERY scenario, including the optimistic one
    for scenario in (SC.SCENARIO_POINT, SC.SCENARIO_CONSERVATIVE, SC.SCENARIO_OPTIMISTIC):
        assert SC.soft_counts(entries, scenario).fn >= 1.0


# ---------------------------------------------------------------------------------------------
# Structural inapplicability (§8.2)
# ---------------------------------------------------------------------------------------------


def test_component_drops_out_only_under_full_coverage_on_both_sides():
    assert SC.structurally_inapplicable(0, 0, True, True)[0] is True
    assert SC.structurally_inapplicable(0, 0, False, True)[0] is False   # unprocessed windows
    assert SC.structurally_inapplicable(0, 3, True, True)[0] is False    # hallucinations exist


def test_removing_the_contact_cache_widens_causal_f1_without_dropping_it():
    """A fixture with links loses the contact cache: ``causal_f1`` stays APPLICABLE with a wider
    interval, no weight is renormalised, and the fidelity headline does not rise."""
    full = [DiffEntry(ENTRY_MATCHED, "L-o-1", "L-g-1"), DiffEntry(ENTRY_MATCHED, "L-o-2", "L-g-2")]
    degraded = [DiffEntry(ENTRY_MATCHED, "L-o-1", "L-g-1"),
                DiffEntry(ENTRY_UNOBSERVABLE, "L-o-2", "", evidence_status=UNOBSERVABLE, side="gen")]
    a = SC.prf(full)["f1"]
    b = SC.prf(degraded)["f1"]
    assert b.applicable, "an unknown link must not remove the component"
    assert b.width >= a.width
    assert b.headline <= a.headline + 1e-9

    inter = SC.prf([DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1")])["f1"]
    fid_a = SC.semantic_fidelity(inter, SC.Bounds.exact(1.0), SC.Bounds.exact(1.0), a, CFG)
    fid_b = SC.semantic_fidelity(inter, SC.Bounds.exact(1.0), SC.Bounds.exact(1.0), b, CFG)
    assert "renormalised" not in (fid_b.note or "")
    assert fid_b.headline <= fid_a.headline + 1e-9


# ---------------------------------------------------------------------------------------------
# One judgement, one vote (§7.4)
# ---------------------------------------------------------------------------------------------


def test_one_judgement_never_satisfies_min_sources():
    """With every judgement but one removed, the verdict is ``undecidable`` whatever its lineage.

    r0.2 let a judgement vote in every family it descended from, so a single MLLM reading with
    lineage ``{contact, relation, mllm}`` carried three groups and decided a pair by itself.
    """
    for lineage in ([], ["mllm"], ["contact", "mllm"], ["contact", "relation", "pose", "mllm"]):
        j = Judgement("only", "different", "mllm", list(lineage))
        out = L5.pair_verdict([j])
        assert out["outcome"] == L5.VERDICT_UNDECIDABLE, lineage


def test_nested_lineage_counts_once():
    """Three CLIP-derived checks plus one MLLM reading shown only those checks' frames = ONE family."""
    clip = [Judgement(f"clip_{i}", "different", "clip", ["clip"]) for i in range(3)]
    mllm = Judgement("reading", "different", "mllm", ["clip", "mllm"])
    out = L5.pair_verdict(clip + [mllm])
    assert out["outcome"] == L5.VERDICT_UNDECIDABLE
    assert out["collapsed"] == [["clip", "mllm"]]


def test_two_genuinely_different_families_decide():
    contact = Judgement("event_onset_f1", "different", "contact", ["contact"])
    relation = Judgement("relation_transition_f1", "different", "relation", ["relation"])
    out = L5.pair_verdict([contact, relation])
    assert out["outcome"] == L5.VERDICT_DIFFERENT_OUTCOME
    assert sorted(out["families_against"]) == ["contact", "relation"]


def test_mllm_with_broader_lineage_is_not_absorbed():
    """An MLLM reading shown MORE than one family's evidence is its own family, not a duplicate."""
    contact = Judgement("event_onset_f1", "different", "contact", ["contact"])
    mllm = Judgement("reading", "different", "mllm", ["contact", "relation", "mllm"])
    out = L5.pair_verdict([contact, mllm])
    assert out["outcome"] == L5.VERDICT_DIFFERENT_OUTCOME
    assert out["collapsed"] == []


# ---------------------------------------------------------------------------------------------
# Execution profiles (§9.3)
# ---------------------------------------------------------------------------------------------


def test_benchmark_table_refuses_two_profiles():
    with pytest.raises(ProfileMismatch):
        require_same_profile(["aaa", "bbb"])
    assert require_same_profile(["aaa", "aaa"]) == "aaa"


def test_changing_a_cap_changes_the_profile_hash():
    a = ExecutionProfile.load()
    b = ExecutionProfile.load(overrides={"caps.l1.max_looks": 2})
    assert a.profile_hash != b.profile_hash
    # ... but an ablation that DECLARES the varied field sees them as the same table
    from evaluation.agentic_pro.execution import ablation_key
    assert ablation_key(a, ["caps.l1.max_looks"]) == ablation_key(b, ["caps.l1.max_looks"])


def test_layers_must_be_a_prefix():
    p = ExecutionProfile.load(overrides={"layers": ["L1", "L3"]})
    assert p.runs_layer("L1")
    assert not p.runs_layer("L3"), "L3 without L2 is not a configuration, it is a bug"


# ---------------------------------------------------------------------------------------------
# Brief consequential defect (§2.3, §8.1)
# ---------------------------------------------------------------------------------------------


def test_brief_event_breaking_defect_is_counted_while_a_long_bystander_defect_is_not():
    """A 0.2 s ``no_response`` on the event's patient enters ``event_breaking``; a 2 s
    ``outline_jitter`` on a bystander does not.

    The fixture does NOT claim the brief one outweighs the long one in the exposure rates — it
    claims they are different measurements, which is why ``event_breaking`` is a count.
    """
    brief = fx.annotation("A-brief", "C4", "no_response", 0, 6, extent=1, impact=IMPACT_EVENT)
    long_bystander = fx.annotation("A-long", "C2", "outline_jitter", 0, 60, extent=3,
                                   impact=IMPACT_NONE)
    b = SC.event_breaking([brief, long_bystander], n_event_scale=2.0)
    assert b.point == pytest.approx(0.5)
    only_long = SC.event_breaking([long_bystander], n_event_scale=2.0)
    assert only_long.point == 0.0


# ---------------------------------------------------------------------------------------------
# requires vs exception (§0.3 rule 12)
# ---------------------------------------------------------------------------------------------


def test_unmet_requires_is_unobservable_and_an_exception_is_not_applicable():
    """A ``hover`` candidate with no support-class detection could not be LOOKED at; one whose
    object is held by a hand has nothing to say.  Only the first carries unknown mass."""
    from evaluation.agentic_pro.anomaly_rules import (
        INAPPLICABLE, RuleContext, StationaryGap, UNOBSERVED,
    )
    rule = StationaryGap()
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))

    # the caches are all present and processed; the only thing missing is a support-class
    # DETECTION, so the rule could not measure a gap to anything: `requires` is unmet
    base = {"contact_detector": fx.contacts([]),
            "depth_estimator": {"frame_depths": {f: {"object_depths": {"cup_1": 0.5}}
                                                 for f in range(30)}},
            "spatial_relation": fx.relations({})}
    view = fx.make_view(caches={**base, "object_tracker": fx.tracker({
        "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(30)})})})
    out = rule.run(view, ctx, 0, 29)
    assert out.status == UNOBSERVED
    assert "support_class_object" in out.reason
    assert not out.candidates, "an unobservable rule never produces a confirmed candidate"

    # a support surface IS detected, but the cup is held by a hand: the rule does not apply, and
    # that carries no mass in either direction
    held = fx.make_view(caches={
        **base,
        "spatial_relation": fx.relations({f: [("cup", "held_by", "person")] for f in range(30)}),
        "object_tracker": fx.tracker({
            "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(30)}),
            "table_1": ("table", {f: [0, 200, 640, 400] for f in range(30)})})})
    out_held = rule.run(held, ctx, 0, 29)
    assert out_held.status == INAPPLICABLE
    assert out_held.status != UNOBSERVED, "an exception is not unknown mass"


def test_a_rule_that_cannot_look_is_named_in_the_report():
    from evaluation.agentic_pro.annotation import unobservable_rules
    from evaluation.agentic_pro.anomaly_rules import RULES, RuleContext, run_rules
    view = fx.make_view(caches={})            # every cache empty
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))
    anns, outcomes = run_rules(view, ctx, 0, 29, "future", RULES)
    named = unobservable_rules(outcomes)
    assert named, "with no caches at all, every rule must be recorded as unable to look"
    assert not anns, "a rule that could not look must not produce an annotation"


# ---------------------------------------------------------------------------------------------
# r0.4 regressions — each of these produced a WRONG NUMBER, not merely a missing guard
# ---------------------------------------------------------------------------------------------


def test_a_component_that_failed_completely_is_scored_zero_not_dropped():
    """A generation that reproduced NOTHING must not score 1.0.

    The harmonic mean of precision and recall is undefined when either is, and both are undefined
    at exactly the moments a generation fails hardest.  Reading that ``None`` as "not applicable"
    removed the failed component from `semantic_fidelity` and renormalised its weight onto the
    components that happened to be fine.
    """
    all_missing = [DiffEntry(ENTRY_MISSING, f"I-o-{i}", "", evidence_status=OBSERVED,
                             outcome="absent") for i in range(3)]
    f1 = SC.prf(all_missing)["f1"]
    assert f1.applicable, "a total failure is a score of zero, not an absence of a score"
    assert f1.headline == 0.0

    one = SC.Bounds.exact(1.0)
    fidelity = SC.semantic_fidelity(f1, one, one, one, CFG)
    assert "renormalised" not in (fidelity.note or "")
    w = float((CFG.get("scores") or {}).get("semantic_fidelity_weights", {}).get("interaction_f1", 0.35))
    assert fidelity.headline == pytest.approx(1.0 - w)


def test_only_hallucinations_also_score_zero():
    only_fp = [DiffEntry(ENTRY_HALLUCINATED, "", "I-g-1", evidence_status=OBSERVED)]
    assert SC.prf(only_fp)["f1"].headline == 0.0


def test_a_genuinely_empty_comparison_is_the_only_undefined_one():
    assert SC.prf([])["f1"].applicable is False


def test_every_component_receives_its_own_unknown_window_mass():
    """An unprocessed window must widen the EVENT and CAUSAL intervals too, at their own density.

    r0.3 passed the unknown mass only to the interaction component, so an unprocessed window
    widened one interval and left the other two looking fully observed — and an empty causal
    comparison under partial coverage dropped out of the composite entirely.
    """
    from evaluation.agentic_pro.records import SemanticDiff
    diff = SemanticDiff("o", "g")
    diff.interactions = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1")]
    diff.events = [DiffEntry(ENTRY_MATCHED, "E-o-1", "E-g-1")]
    diff.causal_links = []

    tight = SC.per_pair(diff, CFG)
    loose = SC.per_pair(diff, CFG, n_unknown_orig=2.0, n_unknown_gen=2.0,
                        orig_full_coverage=False, gen_full_coverage=False,
                        event_unknown=(1.0, 1.0), link_unknown=(1.0, 1.0))

    assert loose["event_f1"]["lower"] < tight["event_f1"]["lower"]
    assert loose["causal_f1"]["applicable"] is True, \
        "an empty causal comparison under partial coverage keeps its weight"
    assert loose["semantic_fidelity"]["headline"] <= tight["semantic_fidelity"]["headline"] + 1e-9


def test_an_empty_component_drops_out_only_under_full_coverage_on_both_sides():
    from evaluation.agentic_pro.records import SemanticDiff
    diff = SemanticDiff("o", "g")
    diff.interactions = [DiffEntry(ENTRY_MATCHED, "I-o-1", "I-g-1")]
    full = SC.per_pair(diff, CFG, orig_full_coverage=True, gen_full_coverage=True)
    assert full["causal_f1"]["applicable"] is False, "genuinely structurally empty"
    partial = SC.per_pair(diff, CFG, orig_full_coverage=False, gen_full_coverage=True,
                          link_unknown=(0.5, 0.0))
    assert partial["causal_f1"]["applicable"] is True


# ---------------------------------------------------------------------------------------------
# r0.5 regressions — the second implementation review
# ---------------------------------------------------------------------------------------------


def test_a_generated_track_with_a_different_id_still_carries_its_anomaly_mass():
    """Renaming the SAME entity must not change its rate.

    The exposure universe is frozen on the original, so its keys are the original's identities.
    A generated tracker names the same cup something else; looking an annotation's own id up in
    that map found nothing, every generated annotation landed on zero cells, and the category's
    mass became 0 — which reads as a clean generation.  On real footage the ids ALWAYS differ, so
    this silently zeroed every generated anomaly rate.
    """
    frozen = {"P2": 0.5, "P3": 0.8}
    frames = list(range(30))

    def exposure_for(local_id: str):
        return SC.Exposure.build(frames, frozen, alias={local_id: "P2", "other_1": "P3"})

    ann_orig = fx.annotation("A-1", "C4", "hover", 0, 10,
                             entities=[fx.entity("cup_1", "cup", "P2")])
    ann_gen = fx.annotation("A-1", "C4", "hover", 0, 10,
                            entities=[fx.entity("cup_99", "cup", "P2")])
    a = SC.rate(exposure_for("cup_1"), [ann_orig], "C4", WE, WI)
    b = SC.rate(exposure_for("cup_99"), [ann_gen], "C4", WE, WI)
    assert a.point == pytest.approx(b.point)
    assert b.point > 0, "a renamed entity must still carry mass"


def test_a_participant_is_resolved_by_its_pid_without_any_alias():
    """A frozen participant carries its pid on both sides, so it needs no per-video mapping."""
    exp = SC.Exposure.build(list(range(10)), {"P2": 1.0})
    ann = fx.annotation("A-1", "C4", "hover", 0, 5,
                        entities=[fx.entity("whatever_the_tracker_called_it", "cup", "P2")])
    assert exp.cells_of(ann)
    assert SC.rate(exp, [ann], "C4", WE, WI).point > 0


def test_an_entity_the_frozen_universe_lacks_is_recorded_as_additional():
    """A generated hallucination must not be free: dropping an unknown entity from the exposure
    would make a defect on an invented object cost nothing."""
    exp = SC.Exposure.build(list(range(10)), {"P2": 1.0, "other:ghost#0": 0.4},
                            alias={"ghost_1": "other:ghost#0"},
                            additional={"other:ghost#0"})
    ann = fx.annotation("A-1", "C1", "appear", 0, 5,
                        entities=[fx.entity("ghost_1", "ghost", "")])
    assert exp.cells_of(ann)
    assert SC.rate(exp, [ann], "C1", WE, WI).point > 0
    assert exp.to_dict()["n_additional"] == 1


def test_a_frozen_identity_absent_from_this_video_is_unobservable_not_absent():
    """Its cells stay in E_total and become unknown mass, widening the upper bound."""
    present = SC.Exposure.build(list(range(10)), {"P2": 1.0, "P3": 1.0}, alias={})
    missing = SC.Exposure.build(list(range(10)), {"P2": 1.0, "P3": 1.0}, alias={},
                                unmatched={"P3"})
    assert missing.E_total == pytest.approx(present.E_total), "the denominator must not move"
    assert missing.E_unknown > present.E_unknown
    assert SC.rate(missing, [], "C4", WE, WI).upper > SC.rate(present, [], "C4", WE, WI).upper


@pytest.mark.parametrize("payload,answered", [
    ({}, False),
    ({"interactions": []}, True),                       # an explicit empty list IS an observation
    ({"no_interaction": True}, True),
    ({"no_interaction": False}, False),                 # asserts interactions with none listed
    ({"interactions": [42]}, False),                    # a list of things that are not objects
    ({"interactions": "pour"}, False),                  # not a list at all
    ({"interactions": [{"verb": "pour"}]}, True),
    ({"description": "stuff happened"}, False),         # answers a different question
])
def test_only_an_in_schema_answer_counts_as_an_observation(payload, answered):
    """Checking that a KEY exists is not checking that the question was answered."""
    from evaluation.agentic_pro.windows import _answered
    ok, _n, _why = _answered(payload)
    assert ok is answered, payload


# ---------------------------------------------------------------------------------------------
# r0.6 regressions — the third implementation review
# ---------------------------------------------------------------------------------------------


def test_an_additional_entity_cannot_dilute_an_existing_defect():
    """Adding a clean invented track must not lower an UNCHANGED defect's rate.

    r0.5 put additional identities into the denominator so a hallucinated object's defect would
    not be free.  That made `E_total` candidate-dependent in the worst direction: one clean
    invented track HALVED an unchanged defect's rate, so a generation could dilute its own
    penalties by inventing objects.  The denominator is frozen again (§8.1 "fixed for the region,
    both sides") and additional entities are reported on their own row.
    """
    ann = fx.annotation("A-1", "C4", "hover", 0, 10, entities=[fx.entity("cup_1", "cup", "P2")])
    plain = SC.Exposure.build(list(range(30)), {"P2": 1.0}, alias={"cup_1": "P2"})
    with_extra = SC.Exposure.build(
        list(range(30)), {"P2": 1.0}, alias={"cup_1": "P2", "ghost_1": "other:ghost#0"},
        additional={"other:ghost#0"}, additional_weight={"other:ghost#0": 1.0})
    assert with_extra.E_total == pytest.approx(plain.E_total)
    assert SC.rate(with_extra, [ann], "C4", WE, WI).point == \
        pytest.approx(SC.rate(plain, [ann], "C4", WE, WI).point)


def test_a_defect_on_an_invented_object_is_still_scored_on_its_own_row():
    """It must not be free either: dropping it would make inventing objects costless."""
    exp = SC.Exposure.build(list(range(30)), {"P2": 1.0},
                            alias={"ghost_1": "other:ghost#0"},
                            additional={"other:ghost#0"},
                            additional_weight={"other:ghost#0": 1.0})
    ghost = fx.annotation("A-1", "C1", "appear", 0, 10,
                          entities=[fx.entity("ghost_1", "ghost", "")])
    assert SC.rate_additional(exp, [ghost], "C1", WE, WI).point > 0
    assert SC.rate(exp, [ghost], "C1", WE, WI).point == 0.0, \
        "the headline rate counts the frozen universe only"


def test_the_floor_distribution_survives_a_round_trip():
    """`from_dict` rebuilds the floor from `rates`; emitting only the summary reconstructed an
    EMPTY distribution that was still marked measured, and a resumed run then reported zero
    baseline uncertainty."""
    from evaluation.agentic_pro import calibration as cal
    thr = cal.Thresholds(segment="seg")
    f = cal.FloorDistribution("C4")
    f.rates = [0.1, 0.2, 0.3, 0.4]
    thr.floors = {"C4": f}
    thr.reliability = {"C4": cal.RELIABLE}

    back = cal.Thresholds.from_dict(thr.to_dict())
    g = back.floors["C4"]
    assert g.rates == pytest.approx(f.rates)
    assert g.median == pytest.approx(f.median)
    assert g.iqr == pytest.approx(f.iqr)
    assert g.measured is f.measured
    assert back.baseline_width("C4") == pytest.approx(thr.baseline_width("C4"))


def test_an_unmeasured_floor_survives_a_round_trip_as_unmeasured():
    from evaluation.agentic_pro import calibration as cal
    thr = cal.Thresholds(floors={"C4": cal.FloorDistribution("C4", measured=False)})
    assert cal.Thresholds.from_dict(thr.to_dict()).floors["C4"].measured is False


def test_calibration_validity_is_per_category():
    """One settled C4 candidate says nothing about whether the C1 proposers ever looked."""
    from evaluation.agentic_pro import calibration as cal
    exp = fx.exposure({"cup_1": 1.0}, n_frames=30)
    anns = {"b": [fx.annotation("A-1", "C4", "hover", 0, 9)]}
    floors = cal.floor_distribution(anns, {"b": exp}, measured={"C4": True, "C1": False})
    assert floors["C4"].measured and floors["C4"].rates
    assert not floors["C1"].measured and not floors["C1"].rates

    reliability = cal.assign_reliability(floors, CFG)
    # C4 was MEASURED, so it gets a real verdict (reliable or unreliable, depending on the rate);
    # C1 was never measured, so its verdict is `unknown` and it is reported, not scored.
    assert reliability["C4"] in (cal.RELIABLE, cal.UNRELIABLE)
    assert reliability["C1"] == cal.UNKNOWN
    thr = cal.Thresholds(floors=floors, reliability=reliability)
    assert not thr.scorable("C1"), "a category whose floor was never measured is not scorable"


def test_a_calibrated_rule_without_a_threshold_did_not_look():
    """A disabled rule must not certify a clean span — on the bank that is how a category with no
    working rule certified a zero noise floor."""
    from evaluation.agentic_pro.anomaly_rules import (
        UNOBSERVED, ColourInstability, RuleContext, UnexplainedEntry,
    )
    view = fx.make_view(n_frames=30, caches={"instance_appearance": {
        "tracks": {"cup_1": {"frames": list(range(30)),
                             "lab_mean": [[50, 10, 10] for _ in range(30)]}}, "frame_luma": {}}})
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))
    out = ColourInstability().run(view, ctx, 0, 29)
    assert out.status == UNOBSERVED and "no threshold" in out.reason
    assert not UnexplainedEntry().calibrated, "an uncalibrated rule needs no threshold"
