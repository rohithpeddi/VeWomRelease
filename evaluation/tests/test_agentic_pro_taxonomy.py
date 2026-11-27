"""Precedence, defect identity, extent and grounding (§2, §3.4)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro.records import (
    PROPOSER_BOTH, PROPOSER_MLLM, PROPOSER_TOOL, EntityRef, Span,
)
from evaluation.agentic_pro.taxonomy import (
    CATEGORIES, DefectFeatures, GroundingError, TrackInventory, apply_precedence, canonical_verb,
    dedup, ground_entity, is_support_class, is_undetected_support, load_taxonomy,
    parse_scan_proposal, reconcile_provisional, same_defect, stamp_extent, tier_of,
)
from evaluation.tests import agentic_pro_fixtures as fx

TAX = load_taxonomy()


def _inventory() -> TrackInventory:
    inv = TrackInventory()
    inv.labels = {"cup_3": "cup", "table_1": "table"}
    inv.boxes = {"cup_3": {f: [400, 200, 460, 300] for f in range(60)},
                 "table_1": {f: [0, 300, 640, 480] for f in range(60)}}
    inv.first_frame = {"cup_3": 0, "table_1": 0}
    inv.participants = {"cup_3": "P2"}
    return inv


# ---------------------------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------------------------


def test_every_category_has_a_definition_an_exclusion_and_mechanisms():
    for cid in CATEGORIES:
        spec = TAX.categories[cid]
        assert spec.get("definition")
        assert spec.get("exclusion")
        assert spec.get("mechanisms")


def test_mechanisms_are_unique_across_categories():
    """A mechanism that belonged to two categories would make mechanism -> category ambiguous,
    and the model is asked for the mechanism precisely so code can decide the category."""
    seen = {}
    for cid in CATEGORIES:
        for m in TAX.mechanisms_of(cid):
            assert m not in seen or m == "other", f"{m} in {cid} and {seen.get(m)}"
            seen[m] = cid


def test_c5_is_never_mllm_proposable():
    """C5 is raised through L3 links and the L4 pre-checks: the scan sees a moment, not an ORDER."""
    assert not TAX.may_propose("C5", PROPOSER_MLLM)
    assert TAX.may_propose("C5", PROPOSER_TOOL)


def test_c8_is_never_tool_proposable():
    assert TAX.may_propose("C8", PROPOSER_MLLM)
    assert not TAX.may_propose("C8", PROPOSER_TOOL)


def test_tiers_and_support_classes():
    assert tier_of("cup") == "rigid"
    assert tier_of("towel") == "deformable"
    assert tier_of("table") == "immovable"
    assert tier_of("nonexistent_thing") == "unknown"
    assert is_support_class("table") and not is_support_class("cup")
    assert is_undetected_support("floor")


def test_out_of_vocabulary_verb_is_not_guessed():
    assert canonical_verb("pouring") == ("pour", "transfer/pour")
    assert canonical_verb("frobnicate") == ("", "")


# ---------------------------------------------------------------------------------------------
# §2.2 Precedence
# ---------------------------------------------------------------------------------------------


def test_existence_change_is_c1_never_c2():
    cat, mech = apply_precedence("colour_shift", DefectFeatures(existence_change=True))
    assert cat == "C1"


def test_unsupported_stationary_is_hover_and_unsupported_accelerating_is_antigravity():
    assert apply_precedence("other", DefectFeatures(unsupported=True, stationary=True)) == ("C4", "hover")
    assert apply_precedence("other", DefectFeatures(unsupported=True, accelerating_wrongly=True)) \
        == ("C6", "antigravity")


def test_response_present_wrong_time_is_c5_wrong_dynamics_is_c6_absent_is_c4():
    assert apply_precedence("other", DefectFeatures(response_present=True,
                                                    response_timing_wrong=True))[0] == "C5"
    assert apply_precedence("other", DefectFeatures(response_present=True,
                                                    response_dynamics_wrong=True))[0] == "C6"
    assert apply_precedence("other", DefectFeatures(response_present=False)) == ("C4", "no_response")


def test_shape_change_routes_by_material_versus_rigid_versus_detail():
    assert apply_precedence("other", DefectFeatures(shape_change=True, material_class=True))[0] == "C3"
    assert apply_precedence("other", DefectFeatures(shape_change=True, rigid_class=True)) \
        == ("C7", "structure_inconsistency")
    assert apply_precedence("other", DefectFeatures(fine_detail_only=True))[0] == "C2"


def test_unknown_mechanism_with_no_features_falls_to_c8():
    assert apply_precedence("something new entirely") == ("C8", "other")


def test_known_mechanism_keeps_its_category_when_no_rule_matches():
    assert apply_precedence("hover", DefectFeatures()) == ("C4", "hover")


# ---------------------------------------------------------------------------------------------
# §2.2 Defect identity
# ---------------------------------------------------------------------------------------------


def test_one_object_two_mechanisms_in_one_second_is_two_defects():
    """A cup that both hovers and flickers in the same second is TWO defects (§2.2)."""
    a = fx.annotation("A-1", "C4", "hover", 0, 30)
    b = fx.annotation("A-2", "C2", "outline_jitter", 0, 30)
    assert not same_defect(a, b, TAX)
    assert len(dedup([a, b], TAX)) == 2


def test_same_mechanism_participant_and_evidence_merges_with_proposer_both():
    a = fx.annotation("A-1", "C4", "hover", 0, 30, proposer_check="contact.stationary_gap")
    b = fx.annotation("A-2", "C4", "hover", 5, 35, proposer_check="contact.stationary_gap")
    a.proposer, b.proposer = PROPOSER_TOOL, PROPOSER_MLLM
    assert same_defect(a, b, TAX)
    merged = dedup([a, b], TAX)
    assert len(merged) == 1
    assert merged[0].proposer == PROPOSER_BOTH
    assert merged[0].span.end_frame == 35


def test_different_participants_never_merge():
    a = fx.annotation("A-1", "C4", "hover", 0, 30, entities=[fx.entity("cup_1", "cup", "P2")])
    b = fx.annotation("A-2", "C4", "hover", 0, 30, entities=[fx.entity("cup_9", "cup", "P5")])
    assert not same_defect(a, b, TAX)


def test_span_overlap_alone_does_not_merge():
    a = fx.annotation("A-1", "C4", "hover", 0, 30, proposer_check="x", evidence=["e1"])
    b = fx.annotation("A-2", "C4", "hover", 0, 30, proposer_check="y", evidence=["e2"])
    assert not same_defect(a, b, TAX), "no common eid and no common check: not the same evidence"


# ---------------------------------------------------------------------------------------------
# §2.3 Extent
# ---------------------------------------------------------------------------------------------


def test_extent_is_decided_by_code_from_the_record():
    assert TAX.extent_of(0.2, 0.1) == 1            # brief AND small
    assert TAX.extent_of(1.5, 0.1) == 3            # long
    assert TAX.extent_of(0.2, 0.6) == 3            # large
    assert TAX.extent_of(0.5, 0.3) == 2


def test_stamp_extent_uses_the_largest_entity_weight():
    a = fx.annotation("A-1", start=0, end=6, entities=[fx.entity("cup_1"), fx.entity("table_1", "table")])
    stamp_extent([a], {"cup_1": 0.1, "table_1": 0.9}, TAX)
    assert a.extent == 3
    assert a.impact == "none"                      # L1 leaves impact for L4 to stamp


# ---------------------------------------------------------------------------------------------
# §3.4 Grounding
# ---------------------------------------------------------------------------------------------


def test_grounding_by_track_id_and_by_box():
    inv = _inventory()
    assert ground_entity({"track": "cup_3"}, inv).id == "cup_3"
    hit = ground_entity({"label": "cup", "box": [405, 205, 455, 295], "frame": 10}, inv)
    assert hit.kind == "track" and hit.id == "cup_3"


def test_a_box_matching_nothing_becomes_a_provisional_visual_entity():
    inv = _inventory()
    e = ground_entity({"label": "spoon", "box": [10, 10, 30, 30], "frame": 5}, inv)
    assert e.kind == "visual" and e.identity == "provisional" and e.identity_uncertain


def test_an_unknown_track_id_is_not_grounded():
    assert ground_entity({"track": "ghost_9"}, _inventory()) is None


@pytest.mark.parametrize("raw,why", [
    ({}, "no mechanism"),
    ({"mechanism": "hover"}, "no frame span"),
    ({"mechanism": "hover", "first_frame": 0, "last_frame": 5}, "no grounded entity"),
    ({"mechanism": "hover", "first_frame": 0, "last_frame": 5,
      "entities": [{"track": "cup_3"}]}, "no cited eid"),
    ({"mechanism": "hover", "first_frame": 0, "last_frame": 5, "entities": [{"track": "cup_3"}],
      "cites": ["B:x@0.00s"]}, "no description"),
])
def test_the_parser_refuses_an_unconcrete_annotation(raw, why):
    """Concreteness is enforced by the PARSER, not requested in the prompt (§0.3 rule 8)."""
    with pytest.raises(GroundingError):
        parse_scan_proposal(raw, _inventory(), video_id="v", index=1, region="future", fps=30.0,
                            timeline_span=(0, 59), shown_eids={"B:x@0.00s"}, taxonomy=TAX)


def test_a_cited_eid_that_was_never_shown_does_not_ground_anything():
    raw = {"mechanism": "hover", "first_frame": 0, "last_frame": 5,
           "entities": [{"track": "cup_3"}], "cites": ["B:invented@9.99s"], "description": "x"}
    with pytest.raises(GroundingError):
        parse_scan_proposal(raw, _inventory(), video_id="v", index=1, region="future", fps=30.0,
                            timeline_span=(0, 59), shown_eids={"B:x@0.00s"}, taxonomy=TAX)


def test_a_span_outside_the_timeline_is_refused_and_one_partly_outside_is_clipped():
    inv = _inventory()
    base = {"mechanism": "hover", "entities": [{"track": "cup_3"}], "cites": ["B:x@0.00s"],
            "description": "the cup hangs above the table"}
    with pytest.raises(GroundingError):
        parse_scan_proposal({**base, "first_frame": 100, "last_frame": 120}, inv, video_id="v",
                            index=1, region="future", fps=30.0, timeline_span=(0, 59),
                            shown_eids={"B:x@0.00s"}, taxonomy=TAX)
    ann = parse_scan_proposal({**base, "first_frame": 50, "last_frame": 90}, inv, video_id="v",
                              index=1, region="future", fps=30.0, timeline_span=(0, 59),
                              shown_eids={"B:x@0.00s"}, taxonomy=TAX)
    assert ann.span.end_frame == 59


def test_a_free_text_mechanism_becomes_c8_and_keeps_the_text():
    ann = parse_scan_proposal(
        {"mechanism": "the shadow is detached from the object", "first_frame": 0, "last_frame": 5,
         "entities": [{"track": "cup_3"}], "cites": ["B:x@0.00s"], "description": "d"},
        _inventory(), video_id="v", index=1, region="future", fps=30.0, timeline_span=(0, 59),
        shown_eids={"B:x@0.00s"}, taxonomy=TAX)
    assert ann.category == "C8" and ann.mechanism == "other"
    assert ann.mechanism_raw.startswith("the shadow")


def test_a_free_text_mechanism_over_the_word_budget_is_refused():
    with pytest.raises(GroundingError):
        parse_scan_proposal(
            {"mechanism": " ".join(["word"] * 20), "first_frame": 0, "last_frame": 5,
             "entities": [{"track": "cup_3"}], "cites": ["B:x@0.00s"], "description": "d"},
            _inventory(), video_id="v", index=1, region="future", fps=30.0, timeline_span=(0, 59),
            shown_eids={"B:x@0.00s"}, taxonomy=TAX)


def test_the_models_own_category_is_recorded_but_not_used():
    ann = parse_scan_proposal(
        {"mechanism": "hover", "category": "C7", "first_frame": 0, "last_frame": 5,
         "entities": [{"track": "cup_3"}], "cites": ["B:x@0.00s"], "description": "d"},
        _inventory(), video_id="v", index=1, region="future", fps=30.0, timeline_span=(0, 59),
        shown_eids={"B:x@0.00s"}, taxonomy=TAX)
    assert ann.category == "C4", "the closed list decides, not the model"
    assert ann.mllm_category == "C7"


def test_a_provisional_entity_is_reconciled_to_a_late_detection():
    inv = _inventory()
    inv.labels["spoon_2"] = "spoon"
    inv.boxes["spoon_2"] = {f: [10, 10, 30, 30] for f in range(20, 60)}
    inv.first_frame["spoon_2"] = 20
    ann = fx.annotation(entities=[EntityRef("visual", "visual:spoon@10", "spoon", "subject",
                                            "provisional", "", [10, 10, 30, 30], 10)])
    reconcile_provisional([ann], inv)
    assert ann.entities[0].kind == "track" and ann.entities[0].id == "spoon_2"
