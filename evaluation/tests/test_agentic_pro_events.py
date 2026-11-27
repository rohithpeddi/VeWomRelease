"""Layer 3: change points, event records and causal links as mechanism hypotheses (§5)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.events import (
    change_points, latency_by_family, mechanism_support, segment_events, temporal_order,
    thin_boundaries, _parse_link,
)
from evaluation.agentic_pro.records import (
    ORDER_INVERTED, ORDER_SIMULTANEOUS, ORDER_UNRESOLVED, ORDER_VALID, SUPPORT_ASSUMED,
    SUPPORT_OBSERVED, SUPPORT_UNKNOWN, UNOBSERVABLE, CausalLink,
)
from evaluation.agentic_pro.taxonomy import load_mechanisms
from evaluation.tests import agentic_pro_fixtures as fx

MECH = load_mechanisms()


def test_change_points_come_from_the_records_not_the_model():
    view = fx.make_view(n_frames=120)
    spans = [fx.span("I-1", 0, 30), fx.span("I-2", 60, 90)]
    recs = [fx.window(f"W-{i}", i * 15, i * 15 + 29) for i in range(6)]
    pts = change_points(view, spans, recs)
    assert 0 in pts and 30 in pts and 60 in pts and 90 in pts


def test_boundaries_are_thinned_to_min_event_s():
    """Without thinning, a busy second produces five one-frame "events" and the granularity of the
    event structure becomes a property of the detector's noise."""
    view = fx.make_view(n_frames=120, fps=30.0)
    pts = thin_boundaries(view, [0, 2, 5, 40, 42, 80], min_event_s=1.0)
    assert pts == [0, 40, 80]


def test_a_clip_with_no_change_point_gets_one_event_covering_the_future():
    """A static generation has no change points at all; producing zero events for it would report
    no event structure rather than a frozen one."""
    view = fx.make_view(n_frames=90)
    out = segment_events(view, [], [], min_event_s=1.0)
    assert len(out) == 1
    assert out[0].start_frame == 0 and out[0].end_frame == 89


def test_events_partition_the_future():
    view = fx.make_view(n_frames=180, fps=30.0)
    spans = [fx.span("I-1", 0, 30), fx.span("I-2", 90, 150)]
    recs = [fx.window(f"W-{i}", i * 15, i * 15 + 29) for i in range(11)]
    out = segment_events(view, spans, recs, min_event_s=1.0)
    assert out[0].start_frame == 0
    assert out[-1].end_frame == 179
    for a, b in zip(out, out[1:]):
        assert b.start_frame >= a.end_frame


# ---------------------------------------------------------------------------------------------
# §5.3 Causal links
# ---------------------------------------------------------------------------------------------


def test_latency_is_signed_and_computed_by_code():
    """r0.1 read the latency from the model; a model that could state it could state the verdict."""
    view = fx.make_view(n_frames=120, fps=30.0)
    cause, effect = fx.span("I-1", 30, 60), fx.span("I-2", 0, 20)
    link = _parse_link(view, {"cause": "I-1", "effect": "I-2", "mechanism": "tilt releases liquid",
                              "cause_cites": ["B:x@1.00s"], "effect_cites": ["B:y@0.10s"]},
                       {"I-1": cause, "I-2": effect}, MECH, {"B:x@1.00s", "B:y@0.10s"},
                       link_id="L-1")
    assert link is not None
    assert link.latency_s == pytest.approx(effect.span.start_s - cause.span.start_s)
    assert link.latency_s < 0


def test_an_inverted_link_is_kept_not_discarded():
    """r0.1 discarded effect-before-cause links, and §6.2 then had nothing to detect
    ``effect_before_cause`` with — the evaluator threw away the evidence it needed."""
    view = fx.make_view(n_frames=120, fps=30.0)
    cause, effect = fx.span("I-1", 60, 90), fx.span("I-2", 0, 20)
    link = _parse_link(view, {"cause": "I-1", "effect": "I-2", "mechanism": "tilt releases liquid",
                              "cause_cites": [], "effect_cites": []},
                       {"I-1": cause, "I-2": effect}, MECH, set(), link_id="L-1")
    assert link is not None
    assert link.temporal_order == ORDER_INVERTED


def test_a_link_with_an_ungrounded_endpoint_is_not_a_hypothesis():
    view = fx.make_view()
    assert _parse_link(view, {"cause": "I-nope", "effect": "I-1", "mechanism": "x"},
                       {"I-1": fx.span("I-1")}, MECH, set(), link_id="L-1") is None


def test_temporal_order_uses_a_stride_aware_tolerance():
    view = fx.make_view(n_frames=120, fps=30.0)
    a, b = fx.span("I-1", 0, 30), fx.span("I-2", 2, 32)
    assert temporal_order(view, a, b, tolerance_s=0.15) == ORDER_SIMULTANEOUS
    assert temporal_order(view, a, fx.span("I-3", 60, 90), tolerance_s=0.15) == ORDER_VALID
    unresolved = fx.span("I-4", 60, 90, status=UNOBSERVABLE)
    assert temporal_order(view, a, unresolved) == ORDER_UNRESOLVED


def test_mechanism_support_distinguishes_observed_assumed_and_unknown():
    """An ``assumed`` link is supported only by "it happened afterwards", which is not evidence of
    a mechanism — and §6.2 will not let it bind an ``implausible`` verdict."""
    spec = (MECH.get("mechanisms") or {}).get("contact_transfers_momentum")
    observed = CausalLink("L-1", evidence_cause=["B:contact_detector:a,b@1.00s"],
                          evidence_effect=["B:patient_speed_change@1.20s"])
    assert mechanism_support(observed, spec)[0] == SUPPORT_OBSERVED

    assumed = CausalLink("L-2", evidence_cause=["B:frame@1.00s"], evidence_effect=["B:frame@1.20s"])
    support, assumptions = mechanism_support(assumed, spec)
    assert support == SUPPORT_ASSUMED and assumptions

    blind = CausalLink("L-3")
    assert mechanism_support(blind, spec)[0] == SUPPORT_UNKNOWN
    assert mechanism_support(blind, None)[0] == SUPPORT_UNKNOWN


def test_an_unknown_mechanism_is_queued_as_a_proposal_never_adopted():
    view = fx.make_view(n_frames=120, fps=30.0)
    sink = []
    _parse_link(view, {"cause": "I-1", "effect": "I-2", "mechanism": "quantum tunnelling",
                       "cause_cites": [], "effect_cites": []},
                {"I-1": fx.span("I-1", 0, 20), "I-2": fx.span("I-2", 30, 50)}, MECH, set(),
                link_id="L-1", proposals_sink=sink)
    assert sink and sink[0]["kind"] == "mechanism"


def test_latency_by_family_ignores_inverted_links():
    """A ceiling fitted on inverted links would be a ceiling on impossible physics."""
    links = [fx.link("L-1", latency_s=0.4, order=ORDER_VALID, family="transfer"),
             fx.link("L-2", latency_s=-0.9, order=ORDER_INVERTED, family="transfer")]
    out = latency_by_family(links)
    assert out["transfer"] == [pytest.approx(0.4)]
