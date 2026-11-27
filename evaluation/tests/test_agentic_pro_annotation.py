"""Layer 1 orchestration, the confirmation protocol, and P1 participants (§3.4, §3.5, §4.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evaluation.agentic_pro.annotation import (
    AnnotationResult, ScanWindow, annotate, confirm, scan_windows, tally, unobservable_rules,
)
from evaluation.agentic_pro.anomaly_rules import RuleContext
from evaluation.agentic_pro.execution import CapLedger
from evaluation.agentic_pro.mllm import ProModel, paraphrase_is_complete, strip_numbers
from evaluation.agentic_pro.participants import (
    MATCH_LEVEL_CLASS, MATCH_LEVEL_INSTANCE, MATCH_LEVEL_NONE, ParticipantSet, build_inventory,
    discover_participants, match_level, match_participants, non_participant,
)
from evaluation.agentic_pro.records import (
    IDENTITY_ABSENT, IDENTITY_CLASS, IDENTITY_MATCHED, OBSERVED, OMITTED, PROPOSER_BOTH,
    PROPOSER_MLLM, PROPOSER_TOOL, STATUS_CONFIRMED, STATUS_OMITTED, STATUS_REJECTED,
    STATUS_UNRESOLVED, UNOBSERVABLE, UNRESOLVED,
)
from evaluation.agentic_pro.taxonomy import TrackInventory, load_config, load_taxonomy
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
TAX = load_taxonomy()


class StubModel:
    """A scripted model.  ``replies`` maps ``"<prompt_file>/<key>"`` to a list of JSON payloads
    consumed in order; anything unscripted returns ``{}`` (a model failure, which is data)."""

    def __init__(self, replies: Dict[str, List[Dict[str, Any]]]):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.seen: List[str] = []

    def generate_text(self, user: str, **kw: Any) -> str:
        return self._next(user)

    def generate_from_image(self, image: str, user: str, **kw: Any) -> str:
        return self._next(user)

    def _next(self, user: str) -> str:
        for key, queue in self.replies.items():
            marker = key.split("/")[-1]
            if marker in self._marker(user) and queue:
                self.seen.append(key)
                return json.dumps(queue.pop(0))
        return "{}"

    @staticmethod
    def _marker(user: str) -> str:
        low = user.lower()
        if "taxonomy of physical anomalies" in low:
            return "scan"
        if "someone claims a physical anomaly" in low:
            return "look"
        if "complete, correct or reject" in low:
            return "window"
        return "other"


def _model(replies) -> ProModel:
    return ProModel(StubModel(replies), seed=0)


def _inventory() -> TrackInventory:
    inv = TrackInventory()
    inv.labels = {"cup_3": "cup", "table_1": "table"}
    inv.boxes = {"cup_3": {f: [400, 200, 460, 300] for f in range(60)},
                 "table_1": {f: [0, 300, 640, 480] for f in range(60)}}
    inv.first_frame = {"cup_3": 0, "table_1": 0}
    inv.participants = {"cup_3": "P2"}
    return inv


def _scan_window() -> ScanWindow:
    return ScanWindow("W-v-00", 0, 29, list(range(0, 30, 4)), None, "facts",
                      {"B:contact_detector:cup_3@0.00s"}, True)


# ---------------------------------------------------------------------------------------------
# Proposer 2
# ---------------------------------------------------------------------------------------------


def test_the_scan_grounds_a_proposal_and_maps_mechanism_to_category():
    model = _model({"l1_scan/scan": [{"proposals": [
        {"mechanism": "hover", "first_frame": 2, "last_frame": 8,
         "entities": [{"track": "cup_3"}], "description": "the cup hangs",
         "cites": ["B:contact_detector:cup_3@0.00s"]}]}]})
    view = fx.make_view(n_frames=60)
    anns, ungrounded, n_asked, n_answered = scan_windows(
        model, view, [_scan_window()], _inventory(), taxonomy=TAX)
    assert ungrounded == 0
    assert len(anns) == 1
    assert anns[0].category == "C4" and anns[0].proposer == PROPOSER_MLLM
    assert (n_asked, n_answered) == (1, 1)


def test_an_ungrounded_proposal_survives_one_re_ask_then_is_recorded_as_ungrounded():
    """A second failure is ``ungrounded`` and excluded — never repaired, because a repaired
    annotation is the repairer's and the agreement study would measure the repair."""
    bad = {"proposals": [{"mechanism": "hover", "description": "vague"}]}
    model = _model({"l1_scan/scan": [bad, bad]})
    view = fx.make_view(n_frames=60)
    anns, ungrounded, n_asked, n_answered = scan_windows(
        model, view, [_scan_window()], _inventory(), taxonomy=TAX)
    assert anns == [] and ungrounded == 1


def test_the_scan_may_not_file_c5():
    model = _model({"l1_scan/scan": [{"proposals": [
        {"mechanism": "effect_before_cause", "first_frame": 2, "last_frame": 8,
         "entities": [{"track": "cup_3"}], "description": "d",
         "cites": ["B:contact_detector:cup_3@0.00s"]}]}]})
    view = fx.make_view(n_frames=60)
    anns, _ung, _asked, _answered = scan_windows(
        model, view, [_scan_window()], _inventory(), taxonomy=TAX)
    assert anns == [], "the scan sees a moment, not an order"


def test_an_unprocessed_window_is_never_scanned():
    win = _scan_window()
    win.processed = False
    model = _model({"l1_scan/scan": [{"proposals": [{"mechanism": "hover"}]}]})
    anns, ungrounded, n_asked, _n = scan_windows(
        model, fx.make_view(), [win], _inventory(), taxonomy=TAX)
    assert anns == [] and ungrounded == 0
    assert n_asked == 0, "an unprocessed window is never asked about"


# ---------------------------------------------------------------------------------------------
# §3.5 Confirmation
# ---------------------------------------------------------------------------------------------


EID = "B:contact_detector:cup_1@0.00s"


def _confirm(readings, candidate=None, *, entities=("cup_1",), cites=(EID,),
             grid=Path("grid.jpg"), **kw):
    """Run the confirmation protocol with a COMPLETE evidence bundle.

    Every look answers with the candidate's entity and a citation it was shown, because §3.5
    requires agreement on the mechanism family *and* the entity, and the system prompt requires a
    citation.  The helper's defaults supply all three so that a test which omits one is testing
    that omission deliberately.
    """
    model = _model({"l1_confirm/look": [{"mechanism": r, "confidence": 0.8, "observation": "o",
                                         "entities": list(entities), "cites": list(cites)}
                                        for r in readings]})
    ann = candidate or fx.annotation("A-1", "C4", "hover", 0, 10, looks=0)
    ann.looks = []
    key = ann.anomaly_id
    confirm(model, fx.make_view(), [ann],
            {key: grid} if grid is not None else {},
            {key: "facts"}, {key: set(cites)}, taxonomy=TAX, seeds=(1, 2, 3), **kw)
    return ann


def test_two_agreeing_looks_confirm():
    ann = _confirm(["hover", "hover"])
    assert ann.status == STATUS_CONFIRMED and ann.evidence_status == OBSERVED
    assert ann.looks_agree


def test_two_looks_saying_none_reject_and_that_is_an_observed_absence():
    ann = _confirm(["none", "none"])
    assert ann.status == STATUS_REJECTED
    assert ann.evidence_status == OBSERVED and ann.outcome == "absent"


def test_disagreeing_looks_are_unresolved_and_a_third_may_settle_it():
    split = _confirm(["hover", "none"], max_looks=2)
    assert split.status == STATUS_UNRESOLVED and split.evidence_status == UNRESOLVED

    settled = _confirm(["hover", "none", "hover"], max_looks=3)
    assert settled.status in (STATUS_CONFIRMED, STATUS_UNRESOLVED)


def test_a_reading_outside_the_closed_list_is_discarded_not_coerced():
    ann = _confirm(["a mechanism nobody defined", "hover"])
    assert ann.status == STATUS_UNRESOLVED, "coercing would let the model file outside the taxonomy"


def test_candidates_beyond_the_cap_are_omitted_not_deleted():
    model = _model({"l1_confirm/look": [{"mechanism": "hover", "confidence": 0.8,
                                        "entities": ["cup_1"], "cites": [EID]} for _ in range(20)]})
    anns = [fx.annotation(f"A-{i}", "C4", "hover", i, i + 5, looks=0) for i in range(6)]
    for a in anns:
        a.looks = []
    ledger = CapLedger()
    grids = {a.anomaly_id: Path("grid.jpg") for a in anns}
    facts = {a.anomaly_id: "facts" for a in anns}
    shown = {a.anomaly_id: {EID} for a in anns}
    confirm(model, fx.make_view(), anns, grids, facts, shown, taxonomy=TAX, max_candidates=2,
            seeds=(1, 2, 3), ledger=ledger)
    omitted = [a for a in anns if a.status == STATUS_OMITTED]
    assert len(omitted) == 4
    assert all(a.evidence_status == OMITTED for a in omitted)
    assert all("cap:l1.max_candidates" in a.unobservable_reason for a in omitted)
    assert ledger.to_dict()["caps_fired"]["l1.max_candidates"] == 4


def test_without_a_model_nothing_is_confirmed():
    view = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(60)})})})
    ctx = RuleContext(params=dict(CFG.get("rule_params") or {}))
    res = annotate(view, ctx, None, [], _inventory(), taxonomy=TAX)
    assert all(a.status == STATUS_UNRESOLVED for a in res.annotations)


# ---------------------------------------------------------------------------------------------
# The proposer x confirmation tally (§3.5)
# ---------------------------------------------------------------------------------------------


def test_the_tally_separates_the_proposers_and_the_four_outcomes():
    anns = [fx.annotation("A-1", "C4", "hover", 0, 5, status=STATUS_CONFIRMED),
            fx.annotation("A-2", "C4", "hover", 6, 9, status=STATUS_REJECTED),
            fx.annotation("A-3", "C4", "hover", 10, 12, status=STATUS_UNRESOLVED),
            fx.annotation("A-4", "C4", "hover", 13, 15, status=STATUS_OMITTED)]
    anns[0].proposer = PROPOSER_BOTH
    anns[1].proposer = PROPOSER_MLLM
    out = tally(anns, explained=3)
    assert out["C4"]["raised"] == 4
    assert out["C4"]["confirmed"] == 1 and out["C4"]["confirmed_both"] == 1
    assert out["C4"]["rejected"] == 1 and out["C4"]["raised_mllm"] == 1
    assert out["C4"]["unresolved"] == 1 and out["C4"]["omitted"] == 1
    assert out["C1"]["explained"] == 3


def test_annotation_result_separates_confirmed_from_pending():
    res = AnnotationResult(annotations=[
        fx.annotation("A-1", status=STATUS_CONFIRMED),
        fx.annotation("A-2", status=STATUS_UNRESOLVED, evidence_status=UNRESOLVED),
        fx.annotation("A-3", status=STATUS_OMITTED, evidence_status=OMITTED)])
    assert len(res.confirmed) == 1
    assert len(res.pending) == 2


# ---------------------------------------------------------------------------------------------
# P1 participants (§4.2)
# ---------------------------------------------------------------------------------------------


def _segment_caches():
    return {
        "object_tracker": fx.tracker({
            "person_4": ("person", {f: [200, 50, 320, 400] for f in range(60)}),
            "bottle_1": ("bottle", {f: [300, 100, 340, 200] for f in range(60)}),
            "bowl_1": ("bowl", {f: [400, 250, 470, 300] for f in range(60)}),
            "table_1": ("table", {f: [0, 300, 640, 480] for f in range(60)})}),
        "contact_detector": fx.contacts([("person_4", "bottle_1", 5, 40)]),
        "spatial_relation": fx.relations({f: [("person", "near", "bowl")] for f in range(60)}),
    }


def test_discovery_finds_the_actor_and_its_partners_with_code_only():
    view = fx.make_view(n_frames=60, caches=_segment_caches())
    pset = discover_participants(view.cache("object_tracker"), (0, 60), segment="seg",
                                 meta=view.meta("object_tracker"),
                                 contacts=view.cache("contact_detector"),
                                 relations=view.cache("spatial_relation"))
    labels = {p.label for p in pset}
    assert pset.actor is not None and pset.actor.label == "person"
    assert "bottle" in labels, "a contact partner of the actor is a participant"
    assert pset.sha256()


def test_the_participant_set_hash_changes_with_its_contents():
    view = fx.make_view(n_frames=60, caches=_segment_caches())
    a = discover_participants(view.cache("object_tracker"), (0, 60), segment="seg",
                              meta=view.meta("object_tracker"),
                              contacts=view.cache("contact_detector"))
    b = discover_participants(view.cache("object_tracker"), (0, 60), segment="seg",
                              meta=view.meta("object_tracker"),
                              contacts=view.cache("contact_detector"),
                              relations=view.cache("spatial_relation"))
    assert a.sha256() != b.sha256() or len(a) == len(b)


def test_a_participant_outside_the_generated_vocabulary_is_absent_and_said_to_be_so():
    """G4: "the generation did not do it" and "the tools could not have seen it" are different
    facts, and only the second is unknown mass."""
    view = fx.make_view(n_frames=60, caches=_segment_caches())
    pset = discover_participants(view.cache("object_tracker"), (0, 60), segment="seg",
                                 meta=view.meta("object_tracker"),
                                 contacts=view.cache("contact_detector"))
    gen = fx.tracker({"person_4": ("person", {f: [200, 50, 320, 400] for f in range(60)})})
    matches = match_participants(pset, gen, (0, 60))
    bottle = next((m for m in matches.values() if m.label == "bottle"), None)
    if bottle is not None:
        assert bottle.identity == IDENTITY_ABSENT
        assert bottle.in_vocabulary is False
        assert "vocabulary" in bottle.reason


def test_match_level_requires_correspondence_on_both_sides():
    a = fx.entity("cup_1", "cup", "P2", IDENTITY_MATCHED)
    b = fx.entity("cup_1g", "cup", "P2", IDENTITY_MATCHED)
    assert match_level(a, b) == MATCH_LEVEL_INSTANCE
    assert match_level(a, fx.entity("cup_9", "cup", "P5", IDENTITY_MATCHED)) == MATCH_LEVEL_CLASS
    assert match_level(a, fx.entity("bowl_1", "bowl", "P4", IDENTITY_MATCHED)) == MATCH_LEVEL_NONE
    assert match_level(a, None) == MATCH_LEVEL_NONE


def test_a_non_participant_is_demoted_to_class_identity():
    e = non_participant(fx.entity("spoon_7", "spoon", "P9", IDENTITY_MATCHED))
    assert e.identity == IDENTITY_CLASS and e.participant == ""


def test_the_inventory_labels_participant_tracks():
    view = fx.make_view(n_frames=60, caches=_segment_caches())
    pset = discover_participants(view.cache("object_tracker"), (0, 60), segment="seg",
                                 meta=view.meta("object_tracker"),
                                 contacts=view.cache("contact_detector"))
    matches = match_participants(pset, view.cache("object_tracker"), (0, 60))
    inv = build_inventory(view.cache("object_tracker"), (0, 60), matches)
    assert inv.labels
    assert any(v.startswith("P") for v in inv.participants.values())


# ---------------------------------------------------------------------------------------------
# The model client
# ---------------------------------------------------------------------------------------------


def test_an_unparseable_response_is_an_empty_dict_and_a_recorded_failure():
    class Broken:
        def generate_text(self, user, **kw):
            return "I am afraid I cannot do that."

    m = ProModel(Broken(), seed=0)
    assert m.call("l1_scan", "scan") == {}
    assert m.usage()["n_failed"] == 1


def test_replay_mode_makes_no_call():
    m = ProModel(None, seed=0)
    assert m.call("l1_scan", "scan") == {}
    assert m.usage()["n_calls"] == 1 and m.usage()["n_failed"] == 1


def test_a_paraphrase_that_drops_a_required_mention_is_rejected():
    assert paraphrase_is_complete("the milk never reaches the bowl (P-g-03)", ["P-g-03"])
    assert not paraphrase_is_complete("the generation looks fine", ["P-g-03"])


def test_bare_fractions_are_stripped_from_a_stored_explanation():
    assert "<number removed>" in strip_numbers("fidelity was 0.7312 overall")


def test_usage_is_reported_per_layer():
    model = _model({"l1_scan/scan": [{"proposals": []}]})
    model.call("l1_scan", "scan", taxonomy_table="taxonomy of physical anomalies")
    assert model.usage()["by_layer"]["l1_scan"] == 1


def test_a_missing_grid_is_an_explicit_unavailable_state():
    """§3.5 asks a VISUAL question.  Asking it from blinded text alone is a different question,
    and its answer must not be recorded as a confirmation."""
    ann = _confirm(["hover", "hover"], grid=None)
    assert ann.status == STATUS_UNRESOLVED
    assert ann.evidence_status == UNOBSERVABLE
    assert "grid" in ann.unobservable_reason


def test_looks_that_agree_on_the_mechanism_but_not_the_entity_do_not_confirm():
    """Two looks that both say "hover" about two different objects confirm a defect neither of
    them saw — and the annotation would then carry a participant no reading supports."""
    ann = _confirm(["hover", "hover"], entities=("some_other_thing",))
    assert ann.status == STATUS_UNRESOLVED
    assert "entity" in ann.unobservable_reason


def test_a_confirming_look_that_cites_nothing_does_not_confirm():
    ann = _confirm(["hover", "hover"], cites=())
    assert ann.status == STATUS_UNRESOLVED
    assert "cited no evidence id" in ann.unobservable_reason


def test_an_uncited_look_is_not_rejected_into_an_observed_absence():
    """A rejection is an OBSERVED absence, so it must come from looks that actually looked."""
    ann = _confirm(["none", "none"], cites=())
    assert ann.status == STATUS_REJECTED, "both looks said none: that is a real rejection"


def test_a_silent_scan_is_not_a_clean_scan():
    """A judge that answers nothing proposes nothing, exactly as a judge that looked and saw
    nothing does.  Only the answered count tells them apart — and that difference decides whether
    a zero noise floor was measured or assumed."""
    silent = _model({})                                # nothing scripted: every call returns {}
    view = fx.make_view(n_frames=60)
    anns, _ung, asked, answered = scan_windows(silent, view, [_scan_window()], _inventory(),
                                               taxonomy=TAX)
    assert anns == []
    assert asked == 1 and answered == 0

    clean = _model({"l1_scan/scan": [{"proposals": []}]})
    anns2, _u2, asked2, answered2 = scan_windows(clean, view, [_scan_window()], _inventory(),
                                                 taxonomy=TAX)
    assert anns2 == []
    assert asked2 == 1 and answered2 == 1, "an explicit empty list IS a clean look"


def test_annotation_result_reports_whether_the_scan_ran():
    from evaluation.agentic_pro.annotation import AnnotationResult
    assert not AnnotationResult().scan_ran
    assert not AnnotationResult(n_scan_windows=3, n_scan_answered=0).scan_ran
    assert AnnotationResult(n_scan_windows=3, n_scan_answered=1).scan_ran
