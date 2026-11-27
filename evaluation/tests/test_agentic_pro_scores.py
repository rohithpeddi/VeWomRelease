"""§8: exposure, bounds, soft-match accounting and aggregation."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro import scores as SC
from evaluation.agentic_pro.records import (
    DOWN, ENTRY_HALLUCINATED, ENTRY_MATCHED, ENTRY_MISSING, ENTRY_SUBSTITUTED, ENTRY_UNOBSERVABLE,
    IMPACT_EVENT, IMPACT_NONE, OMITTED, STATUS_OMITTED, STATUS_UNRESOLVED, UNOBSERVABLE,
    UNRESOLVED, UP, Bounds, DiffEntry, PlausibilityVerdict, VERDICT_IMPLAUSIBLE,
    VERDICT_NOT_APPLICABLE, VERDICT_PLAUSIBLE, VERDICT_UNDETERMINED,
)
from evaluation.agentic_pro.execution import ProfileMismatch
from evaluation.agentic_pro.taxonomy import load_config, load_taxonomy
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
TAX = load_taxonomy()
WE, WI = TAX.w_extent, TAX.w_impact


# ---------------------------------------------------------------------------------------------
# Exposure
# ---------------------------------------------------------------------------------------------


def test_exposure_total_does_not_move_when_a_cache_goes_missing():
    """``E_total`` is a property of the region and the entity set.  If it shrank with the evidence,
    a rate whose denominator shrank could improve when a cache was deleted."""
    full = fx.exposure({"cup_1": 0.5, "table_1": 0.5}, n_frames=10)
    degraded = fx.exposure({"cup_1": 0.5, "table_1": 0.5}, n_frames=10, unprocessed=range(5))
    assert full.E_total == degraded.E_total
    assert degraded.E_observed < full.E_observed
    assert degraded.E_unknown == pytest.approx(full.E_observed - degraded.E_observed)


def test_coverage_is_the_observed_share_of_the_exposure():
    exp = fx.exposure({"a": 1.0}, n_frames=10, unprocessed=range(2))
    assert exp.coverage == pytest.approx(0.8)


def test_a_cell_counts_once_with_the_largest_multiplier():
    exp = fx.exposure({"cup_1": 1.0}, n_frames=10)
    one = fx.annotation("A-1", "C4", "hover", 0, 9, extent=1, impact=IMPACT_NONE,
                        entities=[fx.entity("cup_1")])
    two = fx.annotation("A-2", "C4", "hover", 0, 9, extent=3, impact=IMPACT_EVENT,
                        entities=[fx.entity("cup_1")])
    m_single, _ = SC.mass(exp, [two], "C4", WE, WI)
    m_both, _ = SC.mass(exp, [one, two], "C4", WE, WI)
    assert m_both == pytest.approx(m_single), "two annotations on one cell contribute once"


def test_pending_mass_lands_only_on_processed_cells_outside_the_confirmed_mass():
    exp = fx.exposure({"cup_1": 1.0}, n_frames=10, unprocessed=[9])
    confirmed = fx.annotation("A-1", "C4", "hover", 0, 4, entities=[fx.entity("cup_1")])
    pending = fx.annotation("A-2", "C4", "hover", 0, 9, status=STATUS_UNRESOLVED,
                            evidence_status=UNRESOLVED, entities=[fx.entity("cup_1")])
    m, cells = SC.mass(exp, [confirmed, pending], "C4", WE, WI)
    u, ucells = SC.mass(exp, [confirmed, pending], "C4", WE, WI, pending=True, exclude=cells)
    assert not (cells & ucells)
    assert all(exp.processed[c] for c in ucells)
    assert m + u <= exp.E_observed + 1e-9


# ---------------------------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------------------------


def test_the_rate_headline_is_the_upper_bound():
    exp = fx.exposure({"cup_1": 1.0}, n_frames=10, unprocessed=range(5))
    b = SC.rate(exp, [], "C4", WE, WI)
    assert b.direction == DOWN
    assert b.headline == b.upper
    assert b.upper == pytest.approx(0.5), "every unknown cell may hold the anomaly"
    assert b.point == 0.0


def test_the_excess_propagates_both_sides_bounds():
    gen = Bounds(0.2, 0.2, 0.6, 0.8, DOWN)
    orig = Bounds(0.1, 0.1, 0.3, 0.9, DOWN)
    e = SC.excess(gen, orig)
    assert e.lower == pytest.approx(0.0)         # max(0, 0.2 - 0.3)
    assert e.upper == pytest.approx(0.5)         # max(0, 0.6 - 0.1)
    assert e.headline == e.upper


def test_provisional_annotations_get_their_own_row():
    from evaluation.agentic_pro.records import EntityRef
    exp = fx.exposure({"visual:spoon@3": 1.0}, n_frames=10)
    visual = EntityRef("visual", "visual:spoon@3", "spoon", "subject", "provisional")
    ann = fx.annotation("A-1", "C1", "appear", 0, 9, entities=[visual])
    assert SC.rate_provisional(exp, [ann], "C1", WE, WI).point > 0
    assert SC.rate_provisional(exp, [fx.annotation("A-2", "C1", "appear", 0, 9)], "C1",
                               WE, WI).point == 0


def test_event_breaking_is_a_count_not_an_exposure_rate():
    brief = fx.annotation("A-1", "C4", "no_response", 0, 2, extent=1, impact=IMPACT_EVENT)
    assert SC.event_breaking([brief], n_event_scale=2.0).point == pytest.approx(0.5)
    assert SC.event_breaking([brief] * 10, n_event_scale=2.0).point == 1.0, "capped at 1"


def test_anomaly_quality_lower_bound_comes_from_the_upper_bound_of_every_input():
    tight = {c: Bounds(0.0, 0.0, 0.0, 1.0, DOWN) for c in TAX.categories}
    wide = {c: Bounds(0.0, 0.0, 1.0, 0.5, DOWN) for c in TAX.categories}
    zero = SC.event_breaking([])
    assert SC.anomaly_quality(tight, zero, CFG).lower > SC.anomaly_quality(wide, zero, CFG).lower


def test_an_unreliable_category_is_excluded_and_the_renormalisation_is_reported():
    """§3.6: a category that fires on real footage is REPORTED, not scored."""
    excesses = {c: Bounds(0.0, 0.0, 0.0, 1.0, DOWN) for c in TAX.categories}
    scorable = {c: (c != "C2") for c in TAX.categories}
    out = SC.anomaly_quality(excesses, SC.event_breaking([]), CFG, scorable)
    assert "renormalised" in out.note and "C2" not in out.note.split(": ")[-1]


def test_plausibility_rate_excludes_not_applicable_from_every_denominator():
    verdicts = [PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE),
                PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_IMPLAUSIBLE),
                PlausibilityVerdict("P-3", "interaction", "I-3", VERDICT_NOT_APPLICABLE)]
    b = SC.plausibility_rate(verdicts)
    assert b.point == pytest.approx(0.5)
    assert b.lower == pytest.approx(0.5) and b.upper == pytest.approx(0.5)


def test_undetermined_verdicts_and_unknown_windows_widen_plausibility():
    base = SC.plausibility_rate([PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE)])
    with_u = SC.plausibility_rate(
        [PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE),
         PlausibilityVerdict("P-2", "interaction", "I-2", VERDICT_UNDETERMINED)])
    with_windows = SC.plausibility_rate(
        [PlausibilityVerdict("P-1", "interaction", "I-1", VERDICT_PLAUSIBLE)], n_unknown=3.0)
    assert with_u.lower < base.lower
    assert with_windows.lower < base.lower
    assert with_windows.point == base.point


# ---------------------------------------------------------------------------------------------
# Soft-match accounting
# ---------------------------------------------------------------------------------------------


def test_a_substituted_entry_costs_precision_and_recall():
    """r0.1 counted only one of them, which made a substitution cheaper than it is."""
    e = DiffEntry(ENTRY_SUBSTITUTED, "I-o-1", "I-g-1", d=0.4)
    c = SC.soft_counts([e], SC.SCENARIO_POINT)
    assert c.tp == pytest.approx(0.6)
    assert c.fp == pytest.approx(0.4) and c.fn == pytest.approx(0.4)


def test_a_single_window_span_contributes_half():
    full = SC.soft_counts([DiffEntry(ENTRY_MATCHED, "a", "b")], SC.SCENARIO_POINT)
    half = SC.soft_counts([DiffEntry(ENTRY_MATCHED, "a", "b", single_window=True)],
                          SC.SCENARIO_POINT)
    assert half.tp == pytest.approx(full.tp / 2)


def test_an_unknown_entry_is_excluded_from_the_point_and_bounds_the_rest():
    entries = [DiffEntry(ENTRY_MATCHED, "a", "b"),
               DiffEntry(ENTRY_UNOBSERVABLE, "c", "", evidence_status=UNOBSERVABLE, side="gen")]
    point = SC.soft_counts(entries, SC.SCENARIO_POINT)
    cons = SC.soft_counts(entries, SC.SCENARIO_CONSERVATIVE)
    opt = SC.soft_counts(entries, SC.SCENARIO_OPTIMISTIC)
    assert point.tp == 1 and point.fn == 0
    assert cons.fn == 1, "conservative: an unknown original-side entry is treated as missing"
    assert opt.tp == 2


def test_an_unknown_entry_on_the_generated_side_costs_precision_conservatively():
    entries = [DiffEntry(ENTRY_UNOBSERVABLE, "", "g", evidence_status=UNOBSERVABLE, side="orig")]
    cons = SC.soft_counts(entries, SC.SCENARIO_CONSERVATIVE)
    assert cons.fp == 1 and cons.fn == 0


def test_prf_returns_three_endpoints_with_the_headline_as_the_lower_bound():
    entries = [DiffEntry(ENTRY_MATCHED, "a", "b"),
               DiffEntry(ENTRY_UNOBSERVABLE, "c", "", evidence_status=UNOBSERVABLE, side="gen")]
    out = SC.prf(entries)
    assert out["f1"].direction == UP
    assert out["f1"].headline == out["f1"].lower
    assert out["f1"].lower <= (out["f1"].point or 1.0) <= out["f1"].upper
    assert out["f1"].coverage == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# Outcome and fidelity
# ---------------------------------------------------------------------------------------------


def test_a_not_reached_predicate_is_failed_not_unknown():
    """The generation ended before it: an observed absence, and a fact about the generation."""
    report = {"matched": 2, "failed": 0, "unknown": 2}
    base = SC.outcome_agreement(report)
    with_nr = SC.outcome_agreement(report, not_reached_predicates=["P3 inside P4"])
    assert with_nr.point < base.point
    assert with_nr.coverage > base.coverage, "it moves from unknown into decided"


def test_semantic_fidelity_is_a_fixed_weight_combination():
    one = Bounds.exact(1.0)
    zero = Bounds.exact(0.0)
    out = SC.semantic_fidelity(zero, one, one, one, CFG)
    assert out.point == pytest.approx(0.65, abs=1e-6)   # 1 - 0.35


def test_an_empty_component_is_dropped_only_under_full_coverage():
    na = Bounds.not_applicable(UP, "structurally empty")
    one = Bounds.exact(1.0)
    out = SC.semantic_fidelity(one, one, na, one, CFG)
    assert out.point == pytest.approx(1.0)
    assert "renormalised:event_f1" in out.note


# ---------------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------------


def _row(video, source, headline, profile="p1"):
    return {"video_id": video, "source_video": source, "execution_profile": profile,
            "scores": {"semantic_fidelity": {"headline": headline, "point": headline,
                                             "coverage": 0.9}}}


def test_a_benchmark_table_refuses_two_execution_profiles():
    with pytest.raises(ProfileMismatch):
        SC.aggregate([_row("a", "s1", 0.5), _row("b", "s2", 0.6, profile="p2")], CFG)


def test_skipped_rows_are_listed_never_averaged():
    rows = [_row("a", "s1", 0.5),
            {"video_id": "b", "skipped": True, "skip_reason": "future below min_future_s",
             "future_s": 0.4, "execution_profile": "p1"}]
    out = SC.aggregate(rows, CFG)
    assert out["n_rows"] == 1 and out["n_skipped"] == 1
    assert out["skipped"][0]["reason"].startswith("future")


def test_a_cell_below_the_coverage_floor_is_not_tabulated():
    rows = [{"video_id": "a", "source_video": "s1", "execution_profile": "p1",
             "scores": {"semantic_fidelity": {"headline": 0.5, "point": 0.5, "coverage": 0.2}}}]
    out = SC.aggregate(rows, CFG)
    assert out["scores"]["semantic_fidelity"]["tabulated"] is False


def test_bootstrap_is_at_the_source_video_level():
    """Two generations of one source video are not two independent observations."""
    lo, hi = SC.bootstrap_ci([0.1, 0.9, 0.5, 0.5], ["s1", "s1", "s2", "s2"], resamples=200, seed=1)
    assert lo is not None and hi is not None and lo <= hi
    assert SC.bootstrap_ci([0.5], ["s1"], resamples=50) == (None, None)


def test_overlapping_intervals_make_the_comparison_abstain():
    a = {"execution_profile": "p1",
         "scores": {"f": {"ci_low": 0.4, "ci_high": 0.7, "coverage": 0.9}}}
    b = {"execution_profile": "p1",
         "scores": {"f": {"ci_low": 0.6, "ci_high": 0.9, "coverage": 0.9}}}
    assert SC.compare_cells(a, b, "f")["outcome"] == "abstain"
    c = {"execution_profile": "p1",
         "scores": {"f": {"ci_low": 0.8, "ci_high": 0.95, "coverage": 0.9}}}
    assert SC.compare_cells(a, c, "f")["outcome"] == "b_higher"


def test_two_profiles_are_never_compared():
    a = {"execution_profile": "p1", "scores": {"f": {"ci_low": 0.1, "ci_high": 0.2}}}
    b = {"execution_profile": "p2", "scores": {"f": {"ci_low": 0.8, "ci_high": 0.9}}}
    assert SC.compare_cells(a, b, "f")["outcome"] == "undecidable"
