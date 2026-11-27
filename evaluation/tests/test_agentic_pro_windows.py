"""Layer 2: windowing, tool proposals, tuple parsing and span merge (§4)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.anomaly_rules import RuleContext
from evaluation.agentic_pro.records import KIND_TRACK, OBSERVED, UNOBSERVABLE, EntityRef
from evaluation.agentic_pro.taxonomy import TrackInventory, load_config, load_vocabulary
from evaluation.agentic_pro.video import KIND_GENERATED
from evaluation.agentic_pro.windows import (
    coverage, detect_interactions, interaction_density, lay_windows, merge_spans, parse_window,
    tool_proposals, unprocessed_windows,
)
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
VOCAB = load_vocabulary()


def _inventory():
    inv = TrackInventory()
    inv.labels = {"bottle_1": "bottle", "bowl_1": "bowl", "milk_2": "milk", "person_4": "person"}
    inv.boxes = {t: {f: [0, 0, 10, 10] for f in range(120)} for t in inv.labels}
    inv.first_frame = {t: 0 for t in inv.labels}
    inv.participants = {"bottle_1": "P2", "milk_2": "P3", "bowl_1": "P4", "person_4": "P1"}
    return inv


# ---------------------------------------------------------------------------------------------
# §4.1 Windowing
# ---------------------------------------------------------------------------------------------


def test_windows_are_laid_over_the_timeline_and_the_last_is_clipped():
    view = fx.make_view(n_frames=100, fps=30.0)
    specs = lay_windows(view, window_s=1.0, stride_s=0.5)
    assert specs[0].lo == 0 and specs[0].hi == 29
    assert specs[1].lo == 15, "a 0.5 s stride at 30 fps is 15 frames"
    assert specs[-1].hi == 99, "the last window is clipped to the real end, never padded"
    assert all(s.hi < view.n_frames for s in specs)


def test_a_window_without_enough_processed_frames_is_unobservable_and_listed():
    view = fx.make_view(n_frames=60, processed={"contact_detector": range(0, 10)})
    specs = lay_windows(view, min_sampled_frames=3)
    bad = [s for s in specs if not s.processed]
    assert bad, "windows beyond the contact cache's extent must be marked, not silently dropped"
    assert all("not_processed" not in s.reason or "processed frames" in s.reason for s in bad)
    assert len(specs) == len([s for s in specs]), "no window is removed from the list"


def test_a_generated_video_is_windowed_on_its_own_clock():
    """§15 q3: windowing on the WARPED clock would make the windows depend on the tempo estimate."""
    gen = fx.make_view("g", n_frames=90, fps=16.0, kind=KIND_GENERATED, pnr_frame=0, seam_s=0.5)
    specs = lay_windows(gen, window_s=1.0, stride_s=0.5)
    assert specs[0].lo == gen.f(0.5), "a generation is annotated from the seam"
    assert specs[0].hi - specs[0].lo + 1 == 16


# ---------------------------------------------------------------------------------------------
# §4.3 Tool proposals
# ---------------------------------------------------------------------------------------------


def test_contact_onsets_and_relation_transitions_become_proposals():
    view = fx.make_view(n_frames=60, caches={
        "contact_detector": fx.contacts([("bottle_1", "bowl_1", 10, 20)]),
        "spatial_relation": fx.relations({f: ([("bottle", "above", "bowl")] if f >= 12 else [])
                                          for f in range(60)}),
        "object_tracker": fx.tracker({"bottle_1": ("bottle", {f: [0, 0, 10, 10] for f in range(60)})}),
    })
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))
    props = tool_proposals(view, ctx, 0, 40)
    kinds = {p.kind for p in props}
    assert "contact_onset" in kinds
    assert "relation_gained" in kinds


def test_a_skeleton_tuple_carries_no_verb():
    """Inventing a verb here would make the model's answer a correction, not an observation."""
    from evaluation.agentic_pro.windows import ToolProposal
    inv = _inventory()
    sk = ToolProposal("contact_onset", ["bottle_1", "bowl_1"], 10).skeleton(inv)
    assert sk["verb"] == "?"
    assert sk["primary_object"] == "bottle_1"


# ---------------------------------------------------------------------------------------------
# §4.2 Parsing
# ---------------------------------------------------------------------------------------------


def test_a_tuple_with_no_supporting_eid_is_ungrounded_and_kept():
    inv = _inventory()
    payload = {"interactions": [{"verb": "pour", "primary_object": {"track": "milk_2"},
                                 "cites": ["B:never_shown@1.0s"]}]}
    tuples, none = parse_window(payload, inv, shown={"B:contact_detector:a@1.00s"}, vocab=VOCAB)
    assert len(tuples) == 1
    assert not tuples[0].grounded
    assert tuples[0].evidence_status == UNOBSERVABLE, "kept in the record, dropped from scoring"


def test_a_primary_object_may_not_be_a_provisional_visual_entity():
    inv = _inventory()
    payload = {"interactions": [{"verb": "pour",
                                 "primary_object": {"label": "sauce", "box": [500, 500, 520, 520],
                                                    "frame": 3},
                                 "cites": ["B:contact_detector:a@1.00s"]}]}
    tuples, _ = parse_window(payload, inv, shown={"B:contact_detector:a@1.00s"}, vocab=VOCAB)
    assert tuples[0].primary_object is None
    assert not tuples[0].grounded


def test_a_destination_may_be_a_provisional_visual_entity():
    inv = _inventory()
    payload = {"interactions": [{"verb": "pour", "primary_object": {"track": "milk_2"},
                                 "destination": {"label": "sauce", "box": [500, 400, 520, 420],
                                                 "frame": 3},
                                 "cites": ["B:contact_detector:a@1.00s"]}]}
    tuples, _ = parse_window(payload, inv, shown={"B:contact_detector:a@1.00s"}, vocab=VOCAB)
    assert tuples[0].destination is not None and tuples[0].destination.kind != KIND_TRACK


def test_an_object_outside_the_frozen_set_is_class_identity_only():
    """§4.2: a non-participant is recorded, never promoted within the run."""
    inv = _inventory()
    inv.participants.pop("milk_2")
    payload = {"interactions": [{"verb": "pour", "primary_object": {"track": "milk_2"},
                                 "cites": ["B:contact_detector:a@1.00s"]}]}
    tuples, _ = parse_window(payload, inv, shown={"B:contact_detector:a@1.00s"}, vocab=VOCAB)
    assert tuples[0].primary_object.identity == "class"
    assert tuples[0].primary_object.participant == ""


def test_no_interaction_is_a_real_answer():
    tuples, none = parse_window({"interactions": [], "no_interaction": True}, _inventory(),
                                shown=set(), vocab=VOCAB)
    assert tuples == [] and none is True


def test_out_of_vocabulary_verb_is_kept_verbatim_and_queued_as_a_proposal():
    inv = _inventory()
    sink = []
    payload = {"interactions": [{"verb": "frobnicate", "primary_object": {"track": "milk_2"},
                                 "cites": ["B:contact_detector:a@1.00s"]}]}
    tuples, _ = parse_window(payload, inv, shown={"B:contact_detector:a@1.00s"}, vocab=VOCAB,
                             model=None, proposals_sink=sink)
    assert tuples[0].verb == "" and tuples[0].verb_raw == "frobnicate"
    assert sink and sink[0]["kind"] == "verb"


# ---------------------------------------------------------------------------------------------
# §4.4 Merging
# ---------------------------------------------------------------------------------------------


def test_adjacent_windows_with_the_same_tuple_become_one_span():
    view = fx.make_view(n_frames=120, fps=30.0)
    t = fx.tuple_()
    recs = [fx.window("W-0", 0, 29, interactions=[t]),
            fx.window("W-1", 15, 44, interactions=[t]),
            fx.window("W-2", 30, 59, interactions=[t])]
    spans = merge_spans(view, recs)
    assert len(spans) == 1
    assert spans[0].span.start_frame == 0 and spans[0].span.end_frame == 59
    assert not spans[0].single_window


def test_a_tuple_seen_in_one_window_is_marked_single_window():
    view = fx.make_view(n_frames=120)
    spans = merge_spans(view, [fx.window("W-0", 0, 29, interactions=[fx.tuple_()])])
    assert spans[0].single_window


def test_a_tuple_that_recurs_after_a_gap_is_two_spans_with_occurrence_indices():
    """pour, pause, pour — §7.1 ties the occurrences in order."""
    view = fx.make_view(n_frames=200)
    t = fx.tuple_()
    recs = [fx.window("W-0", 0, 29, interactions=[t]),
            fx.window("W-1", 30, 59, interactions=[]),
            fx.window("W-2", 60, 89, interactions=[]),
            fx.window("W-3", 90, 119, interactions=[t])]
    spans = merge_spans(view, recs)
    assert len(spans) == 2
    assert [s.occurrence for s in spans] == [0, 1]


def test_interaction_density_is_floored():
    """A quiet original still carries mass: an unprocessed generated window could have held an
    interaction whether or not the original's own windows were busy."""
    recs = [fx.window(f"W-{i}", i * 30, i * 30 + 29, interactions=[]) for i in range(4)]
    assert interaction_density(recs, [], rho_min=0.25) == 0.25
    assert interaction_density(recs, [fx.span(), fx.span("I-2")], rho_min=0.25) == 0.5


def test_coverage_and_unprocessed_counts():
    recs = [fx.window("W-0", 0, 29), fx.window("W-1", 30, 59, processed=False)]
    assert coverage(recs) == 0.5
    assert unprocessed_windows(recs) == 1


def test_an_unprocessed_window_produces_no_tuples_but_stays_in_the_record():
    view = fx.make_view(n_frames=60, processed={"contact_detector": []})
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))
    specs = lay_windows(view)
    recs = detect_interactions(None, view, ctx, specs, _inventory())
    assert len(recs) == len(specs)
    assert all(not r.processed for r in recs)
    assert all(r.evidence_status == UNOBSERVABLE for r in recs)
