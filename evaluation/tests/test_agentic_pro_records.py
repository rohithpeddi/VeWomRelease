"""Records, the four-status algebra and the bounds triple (§0.2, §0.3)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.records import (
    ABSENT, DOWN, OBSERVED, OMITTED, PRESENT, STATUS_CONFIRMED, STATUS_OMITTED, STATUS_UNRESOLVED,
    UNOBSERVABLE, UNRESOLVED, UP, AnomalyAnnotation, Bounds, CausalLink, DiffEntry, EntityRef,
    InteractionSpan, Span, WindowRecord, combine_weighted, families_of, merge_lineage,
    worst_status,
)
from evaluation.tests import agentic_pro_fixtures as fx


def test_headline_is_the_conservative_endpoint_in_each_direction():
    """"Headline = conservative", never "headline = lower" — r0.2 stated the rule the wrong way
    round for lower-is-better scores, which would have published the most flattering rate."""
    up = Bounds(0.4, 0.6, 0.9, 1.0, UP)
    down = Bounds(0.1, 0.2, 0.7, 1.0, DOWN)
    assert up.headline == 0.4
    assert down.headline == 0.7


def test_crossed_bounds_are_repaired_and_flagged():
    b = Bounds(0.9, 0.5, 0.2)
    assert b.lower == 0.2 and b.upper == 0.9
    assert "bounds_crossed" in b.note


def test_worst_status_prefers_the_most_informative_unknown():
    assert worst_status([OBSERVED, OBSERVED]) == OBSERVED
    assert worst_status([OBSERVED, OMITTED]) == OMITTED
    assert worst_status([OMITTED, UNRESOLVED]) == UNRESOLVED
    assert worst_status([UNRESOLVED, UNOBSERVABLE]) == UNOBSERVABLE
    assert worst_status([]) == UNOBSERVABLE


def test_lineage_is_a_closed_set():
    assert families_of(["contact_detector", "depth_estimator", "nonsense"]) == ["contact", "depth"]
    assert merge_lineage(["contact"], ["mllm", "not_a_family"]) == ["contact", "mllm"]


def test_severity_multiplier_is_never_above_one():
    """Every factor <= 1 by construction, so the per-cell contribution of §8.1 is bounded."""
    a = fx.annotation(extent=3, impact="event")
    w_extent = {1: 1 / 3, 2: 2 / 3, 3: 1.0}
    w_impact = {"none": 0.4, "interaction": 0.6, "event": 1.0}
    assert a.severity_multiplier(w_extent, w_impact) == pytest.approx(1.0)
    small = fx.annotation(extent=1, impact="none")
    assert small.severity_multiplier(w_extent, w_impact) == pytest.approx(1 / 3 * 0.4)


def test_only_confirmed_observed_annotations_enter_the_point_estimate():
    assert fx.annotation(status=STATUS_CONFIRMED, evidence_status=OBSERVED).counts_in_point
    assert not fx.annotation(status=STATUS_UNRESOLVED, evidence_status=UNRESOLVED).counts_in_point
    assert fx.annotation(status=STATUS_UNRESOLVED, evidence_status=UNRESOLVED).counts_in_unknown
    assert fx.annotation(status=STATUS_OMITTED, evidence_status=OMITTED).counts_in_unknown


def test_looks_agree_is_not_verified():
    """Two agreeing looks establish CONSISTENCY on one judge, and the record says only that."""
    a = fx.annotation(looks=2)
    assert a.looks_agree
    a.looks[1].reading = "no_response"
    assert not a.looks_agree


def test_known_empty_is_distinct_from_not_observed():
    processed = fx.window("W-0", 0, 9, interactions=[])
    unprocessed = fx.window("W-1", 10, 19, interactions=[], processed=False)
    assert processed.known_empty and processed.processed
    assert not unprocessed.known_empty and not unprocessed.processed


def test_span_iou_and_overlap():
    a, b = Span(0, 9), Span(5, 14)
    assert a.overlaps(b)
    assert a.iou(b) == pytest.approx(5 / 15)
    assert not a.overlaps(Span(20, 30))


def test_provisional_entity_may_never_be_primary():
    """§3.4: an object-sensitive comparison on an entity the detector never tracked is not one."""
    visual = EntityRef("visual", "visual:cup@3", "cup", "subject", "provisional")
    assert visual.identity_uncertain
    assert not visual.may_be_primary
    assert fx.entity().may_be_primary


def test_soft_score_of_a_substituted_entry():
    e = DiffEntry("substituted", "I-o-1", "I-g-1", d=0.4)
    assert e.soft_score == pytest.approx(0.6)
    assert DiffEntry("matched", "a", "b").soft_score == 1.0
    assert DiffEntry("missing", "a", "").soft_score == 0.0


def test_single_window_span_carries_half_weight():
    e = DiffEntry("matched", "a", "b", single_window=True)
    assert e.weight == 0.5


def test_combine_weighted_renormalises_only_over_applicable_parts():
    parts = {"a": (Bounds(0.8, 0.9, 1.0), 0.5),
             "b": (Bounds.not_applicable(UP, "structurally empty"), 0.5)}
    out = combine_weighted(parts)
    assert out.lower == pytest.approx(0.8)
    assert "renormalised:b" in out.note


def test_round_trip_serialisation():
    for rec in (fx.annotation(), fx.span(), fx.window(), fx.link(), fx.event()):
        d = rec.to_dict()
        back = type(rec).from_dict(d)
        assert back.to_dict() == d


def test_causal_link_family_comes_from_the_mechanism_id():
    assert fx.link(family="transfer").family == "transfer"
    assert CausalLink("L-1").family == ""
