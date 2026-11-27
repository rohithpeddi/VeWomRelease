"""The §1 contract: the parser rules, the duplicate rule, the prompt and the matcher.

These are the rules that decide whether an answer is an *answer*.  Each test names the failure
it prevents, because "the parser accepted it" is the kind of thing that only shows up later as
an unexplainable metric.
"""

from __future__ import annotations

import json

import pytest

from training.physics import matching as M
from training.physics.contracts import (CATEGORIES, EntityRef, Event, Explanation, canonical_dump,
                                        contract_version, duplicate_pairs, extract_json,
                                        load_contract, load_mechanisms, parse, schema_ids,
                                        schema_spec, split_think)
from training.physics.prompts import assert_blind, build_system, build_user, sampling_fps
from training.physics.rows import Row

C = load_contract()


def event_json(**kw):
    base = {"t": 1.5, "category": "C6", "mechanism": "sudden_start",
            "entity": {"class": "item", "instance": "purple item on the left"},
            "explanation": {"observed": "the item moves at 1.5 s while visible",
                            "expected": "a resting object stays at rest",
                            "violation": "it starts moving with no contact",
                            "alternatives": [{"cause": "occlusion", "plausible": False,
                                              "why": "it is fully visible"}],
                            "confidence": 0.7},
            "severity": 3}
    base.update(kw)
    return base


def audit(events, severity=None, dominant=None, **kw):
    sev = severity if severity is not None else max((e.get("severity", 0) for e in events),
                                                    default=0)
    dom = dominant if dominant is not None else (events[0]["category"] if events else None)
    body = {"anomalies": events, "severity": sev, "dominant_category": dom}
    body.update(kw)
    return json.dumps(body)


# =================================================================================================
# The contract file itself
# =================================================================================================

def test_the_taxonomy_is_PROs_verbatim():
    """§3.  If the fine-tune kept its own copy of the taxonomy, the annotators and the model
    would eventually be working from different definitions."""
    mechs = load_mechanisms()
    assert set(mechs) >= set(CATEGORIES)
    assert "hover" in mechs["C4"] and "antigravity" in mechs["C6"]
    assert C["taxonomy"]["source"].endswith("agentic_pro_taxonomy.yaml")


def test_every_schema_declares_its_reward_terms_and_has_a_published_file():
    from pathlib import Path
    sft_only = {"caption"}          # free text has no verifiable reward term (by design)
    for sid in schema_ids(C, include_extension=True):
        spec = schema_spec(sid, C)
        assert spec.get("reward") or sid in sft_only, sid
        assert (Path(spec["file"]).name == "%s.json" % sid)


def test_extension_schemas_are_marked_and_carry_the_provenance_terms():
    """§E is optional and 0 % of the mixture; it must be impossible to run it by accident."""
    for sid in ("full_audit_ext", "provenance", "seam"):
        assert schema_spec(sid, C).get("extension") is True
    assert "prov" not in (schema_spec("full_audit", C).get("reward") or [])


def test_contract_version_changes_with_the_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("version: x\n", encoding="utf-8")
    a = contract_version(str(p))
    p.write_text("version: y\n", encoding="utf-8")
    contract_version.cache_clear()
    assert contract_version(str(p)) != a


# =================================================================================================
# Parser rules (§1.1)
# =================================================================================================

@pytest.mark.parametrize("payload,reason", [
    (audit([event_json(t=9.9)]), "time_out_of_range"),
    (audit([event_json(span=[2.0, 1.0])]), "span_disordered"),
    (audit([event_json(t=1.0, span=[1.5, 2.0])]), "span_disordered"),
    (audit([event_json(category="C9")]), "bad_category"),
    (audit([event_json(mechanism="wobbles")]), "bad_mechanism"),
    (audit([event_json(entity={})]), "missing_entity"),
    (audit([event_json(severity=0)]), "bad_severity"),
    (audit([event_json()], severity=5), "clip_severity_mismatch"),
    (audit([event_json()], dominant="C1"), "dominant_category_mismatch"),
    (audit([], severity=2), "clip_severity_mismatch"),
    (audit([event_json()], extra="x"), "unknown_field"),
    ("{not json", "bad_json"),
    ("", "no_json"),
])
def test_parser_rule_violations_are_invalid_outputs(payload, reason):
    got = parse(payload, schema_id="full_audit", duration_s=4.83, contract=C)
    assert not got.valid
    assert got.reason == reason, (reason, got.reason, got.detail)


def test_a_valid_audit_parses_and_keeps_its_events():
    got = parse(audit([event_json()], rationale="brief"), schema_id="full_audit",
                duration_s=4.83, contract=C)
    assert got.valid
    assert len(got.events) == 1
    assert got.events[0].explanation.confidence == 0.7


def test_a_free_text_C8_mechanism_is_allowed_within_the_word_limit():
    ok = audit([event_json(category="C8", mechanism="shadow detaches from the object")])
    assert parse(ok, schema_id="full_audit", duration_s=4.83, contract=C).valid
    too_long = audit([event_json(category="C8", mechanism=" ".join(["word"] * 13))])
    assert parse(too_long, schema_id="full_audit", duration_s=4.83,
                 contract=C).reason == "bad_mechanism"


def test_an_empty_audit_is_a_real_answer():
    got = parse(audit([]), schema_id="full_audit", duration_s=4.83, contract=C)
    assert got.valid and got.events == ()


def test_windowed_rows_are_parsed_on_the_window_clock():
    """§1.1.  The window is 1.5 s long; a witness at 3.0 s would be on the clip clock, which is
    the mistake that makes a model look like it localised badly when it localised fine."""
    inside = json.dumps({"present": True, "event": event_json(t=1.0)})
    outside = json.dumps({"present": True, "event": event_json(t=3.0)})
    assert parse(inside, schema_id="verify_window", duration_s=1.5, contract=C).valid
    assert parse(outside, schema_id="verify_window", duration_s=1.5,
                 contract=C).reason == "time_out_of_range"


def test_rationale_over_eighty_words_is_invalid():
    long = audit([event_json()], rationale=" ".join(["word"] * 81))
    assert parse(long, schema_id="full_audit", duration_s=4.83,
                 contract=C).reason == "rationale_too_long"


def test_a_code_fence_is_tolerated_but_prose_around_an_object_is_not():
    fenced = "```json\n%s\n```" % audit([event_json()])
    assert parse(fenced, schema_id="full_audit", duration_s=4.83, contract=C).valid
    obj, err = extract_json("garbage without an object")
    assert err == "no_json"


def test_think_blocks_are_split_and_counted():
    body, think, n = split_think("<think>one two three</think>{}")
    assert body.strip() == "{}"
    assert think == "one two three"
    assert n > 0


# =================================================================================================
# §1.4 duplicates and identity
# =================================================================================================

def test_the_same_defect_twice_is_one_defect():
    a = Event(t=1.5, category="C6", mechanism="sudden_start",
              entity=EntityRef(cls="cup", instance="the left cup"), severity=3)
    b = Event(t=1.7, category="C6", mechanism="sudden_start",
              entity=EntityRef(cls="cup", instance="left cup"), severity=3)
    assert duplicate_pairs([a, b], C) == [(0, 1)]


def test_two_instances_of_one_class_are_two_defects():
    a = Event(t=1.5, category="C6", mechanism="sudden_start",
              entity=EntityRef(cls="cup", instance="the left cup"), severity=3)
    b = Event(t=1.6, category="C6", mechanism="sudden_start",
              entity=EntityRef(cls="cup", instance="the right cup"), severity=3)
    assert duplicate_pairs([a, b], C) == []


def test_canonical_label_is_never_used_for_identity():
    """§1.4 and §C.4: ``canonical_label`` collapses person-like labels and strips instance
    suffixes.  Using it for identity would merge two people into one."""
    a = Event(t=1.0, category="C4", mechanism="hover",
              entity=EntityRef(cls="man", instance="the man on the left"), severity=2)
    b = Event(t=1.1, category="C4", mechanism="hover",
              entity=EntityRef(cls="woman", instance="the woman on the right"), severity=2)
    assert duplicate_pairs([a, b], C) == []
    ok, _, grounding = M.entity_compatible(a, b)
    assert ok and grounding == M.CLASS_LEVEL       # class level, and flagged as such


# =================================================================================================
# Serialisation
# =================================================================================================

def test_canonical_dump_orders_keys_and_rounds_seconds():
    payload = {"dominant_category": "C6", "severity": 3,
               "anomalies": [{"severity": 3, "category": "C6", "mechanism": "sudden_start",
                              "t": 1.4999, "entity": {"instance": "x", "class": "cup"}}]}
    text = canonical_dump(payload)
    assert text.index('"anomalies"') < text.index('"severity"') < text.index('"dominant_category"')
    assert '"t": 1.5' in text
    assert json.loads(text)["anomalies"][0]["t"] == 1.5


# =================================================================================================
# The prompt (§3)
# =================================================================================================

def test_the_prompt_is_blind():
    row = Row(row_id="r", schema_id="full_audit", tier="X", duration_s=4.83,
              generator="hailuo23", scene_id="P01_scene", split="test", cell="test-both")
    text = build_system(4.83) + "\n" + build_user(row)
    assert_blind(text, row)                       # raises if it leaks
    with pytest.raises(ValueError):
        assert_blind(text + " generated by hailuo23", row)


def test_the_prompt_states_the_taxonomy_and_the_closed_alternatives():
    text = build_system(4.83)
    for cid in CATEGORIES:
        assert cid in text
    for alt in C["alternatives"]:
        assert alt in text


def test_sampling_fps_follows_the_frame_budget():
    assert sampling_fps(4.83, C) == 8          # min(8, floor(64 / 4.83))
    assert sampling_fps(30.0, C) == 2          # long clips fall back to the budget
    assert sampling_fps(0.0, C) == 8


# =================================================================================================
# Matching (§5.3)
# =================================================================================================

def test_a_ranged_gold_is_zero_distance_inside_the_range():
    gold = Event(span=(1.0, 2.0), t=1.5, category="C6", mechanism="sudden_start",
                 entity=EntityRef(cls="cup"), severity=2)
    assert M.gold_distance(1.2, gold) == 0.0
    assert M.gold_distance(2.5, gold) == pytest.approx(0.5)


def test_a_whole_clip_gold_covers_the_clip():
    """2,484 annotations say "throughout".  Scoring them as an instant at 0 s would make every
    correct answer look mislocalised."""
    gold = Event(whole_clip=True, category="C2", mechanism="texture_flicker",
                 entity=EntityRef(cls="shirt"), severity=2)
    assert M.gold_distance(3.0, gold, 4.83) == 0.0


def test_boundary_score_needs_spans_on_both_sides():
    pred = Event(t=1.5, span=(1.0, 2.0), category="C6", mechanism="sudden_start",
                 entity=EntityRef(cls="cup"), severity=2)
    instant_gold = Event(t=1.5, category="C6", mechanism="sudden_start",
                         entity=EntityRef(cls="cup"), severity=2)
    assert M.boundary_score(pred, instant_gold) is None
    ranged_gold = Event(t=1.5, span=(1.0, 2.0), category="C6", mechanism="sudden_start",
                        entity=EntityRef(cls="cup"), severity=2)
    assert M.boundary_score(pred, ranged_gold) == pytest.approx(1.0)


def test_incompatible_categories_never_match():
    pred = Event(t=1.5, category="C1", mechanism="vanish", entity=EntityRef(cls="cup"),
                 severity=2)
    gold = Event(t=1.5, category="C6", mechanism="sudden_start", entity=EntityRef(cls="cup"),
                 severity=2)
    assert not M.match([pred], [gold], duration_s=4.83, contract=C).pairs
    assert M.categories_adjacent("C4", "C6", C)          # a precedence rule separates these


def test_precision_is_not_computed_on_partial_rows():
    a = M.Assignment(pairs=[], unmatched_pred=[0], unmatched_gold=[0], tau=0.5)
    exhaustive = M.counts(a, n_pred=1, n_gold=1, exhaustive=True)
    partial = M.counts(a, n_pred=1, n_gold=1, exhaustive=False)
    assert exhaustive.fp == 1
    assert partial.fp == 0
