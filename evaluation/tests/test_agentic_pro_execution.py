"""The execution profile, caps and the layout contract (§9.3, §10, §12)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.agentic_pro.execution import (
    LAYERS, PROFILE_FIELDS, TABLE_ABLATION, CapLedger, ExecutionProfile, ProfileMismatch,
    ablation_key, check_ablation, require_same_profile,
)
from evaluation.agentic_pro.layout import ProLayout, append_proposal, proposal_tally, write_records
from evaluation.agentic_pro.records import AnomalyAnnotation
from evaluation.tests import agentic_pro_fixtures as fx


# ---------------------------------------------------------------------------------------------
# The profile
# ---------------------------------------------------------------------------------------------


def test_the_default_profile_loads_and_covers_every_declared_field():
    p = ExecutionProfile.load()
    fields = p.fields()
    assert set(fields) == set(PROFILE_FIELDS)
    missing = [k for k, v in fields.items() if v is None]
    assert not missing, f"the execution config does not set {missing}"


def test_the_hash_is_stable_across_loads_and_changes_with_any_covered_field():
    a = ExecutionProfile.load()
    b = ExecutionProfile.load()
    assert a.profile_hash == b.profile_hash
    for field, value in (("caps.l1.max_candidates", 3), ("sampling.frames_per_grid", 2),
                         ("model.seed", 1), ("timeline.source", "cache_extent")):
        c = ExecutionProfile.load(overrides={field: value})
        assert c.profile_hash != a.profile_hash, field


def test_caps_are_read_through_the_profile():
    p = ExecutionProfile.load(overrides={"caps.l4.max_rubrics": 2})
    assert p.cap("l4.max_rubrics", 8) == 2
    assert p.cap("l5.max_explanations", 7) == 7


def test_look_seeds_cycle():
    p = ExecutionProfile.load()
    seeds = [p.look_seed(i) for i in range(4)]
    assert seeds[0] != seeds[1]
    assert seeds[3] == seeds[0], "a fourth look reuses the first seed rather than inventing one"


def test_layers_must_be_a_prefix_and_the_default_is_all_five():
    assert ExecutionProfile.load().layers == list(LAYERS)
    p = ExecutionProfile.load(overrides={"layers": ["L1", "L2"]})
    assert p.runs_layer("L1") and p.runs_layer("L2") and not p.runs_layer("L3")


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------


def test_a_benchmark_table_refuses_two_profiles_with_an_explanatory_message():
    with pytest.raises(ProfileMismatch) as e:
        require_same_profile(["a", "b"])
    assert "not the same measurement" in str(e.value)


def test_an_ablation_must_declare_a_field_inside_the_profile():
    p = ExecutionProfile.load()
    with pytest.raises(ProfileMismatch):
        ablation_key(p, ["something.not.in.the.profile"])


def test_an_ablation_key_is_equal_across_the_varied_field_and_unequal_otherwise():
    a = ExecutionProfile.load()
    b = ExecutionProfile.load(overrides={"caps.l1.max_looks": 1})
    c = ExecutionProfile.load(overrides={"caps.l1.max_looks": 1, "model.seed": 99})
    assert ablation_key(a, ["caps.l1.max_looks"]) == ablation_key(b, ["caps.l1.max_looks"])
    assert ablation_key(a, ["caps.l1.max_looks"]) != ablation_key(c, ["caps.l1.max_looks"])


def test_check_ablation_stamps_the_table_and_refuses_rows_that_differ_elsewhere():
    a = ExecutionProfile.load()
    b = ExecutionProfile.load(overrides={"caps.l1.max_looks": 1})
    varied = ["caps.l1.max_looks"]
    rows = [{"execution_profile": a.profile_hash, "ablation_key": ablation_key(a, varied)},
            {"execution_profile": b.profile_hash, "ablation_key": ablation_key(b, varied)}]
    stamp = check_ablation(rows, varied)
    assert stamp["table"] == TABLE_ABLATION
    assert stamp["varied"] == varied
    rows[1]["ablation_key"] = "different"
    with pytest.raises(ProfileMismatch):
        check_ablation(rows, varied)


# ---------------------------------------------------------------------------------------------
# Caps
# ---------------------------------------------------------------------------------------------


def test_the_ledger_records_both_what_was_kept_and_what_was_omitted():
    led = CapLedger()
    kept, dropped = led.take("l1.max_candidates", list(range(10)), 4)
    assert (len(kept), len(dropped)) == (4, 6)
    d = led.to_dict()
    assert d["caps_fired"]["l1.max_candidates"] == 6
    assert d["caps_considered"]["l1.max_candidates"] == 10


def test_a_cap_that_never_fires_is_still_listed_with_zero():
    """A reader must be able to tell "we looked at everything" from "we looked at everything we
    allowed ourselves to look at"."""
    led = CapLedger()
    led.take("l4.max_rubrics", [1, 2], 8)
    assert led.to_dict()["caps_considered"]["l4.max_rubrics"] == 2
    assert not led.any_fired


def test_a_negative_or_none_limit_means_no_cap():
    led = CapLedger()
    kept, dropped = led.take("x", list(range(5)), -1)
    assert len(kept) == 5 and not dropped


# ---------------------------------------------------------------------------------------------
# Layout (§10)
# ---------------------------------------------------------------------------------------------


def test_the_execution_profile_is_a_path_component():
    """Two runs with different caps must not share a cache entry: a record from a stricter run is
    not the record this run would have written."""
    a = ProLayout(Path("root"), "ver", "prof_a")
    b = ProLayout(Path("root"), "ver", "prof_b")
    assert a.root != b.root
    assert "prof_a" in str(a.anomalies_path("seg", "gen_1"))


def test_the_layout_matches_the_declared_contract(tmp_path):
    lay = ProLayout(tmp_path, "ver", "prof")
    assert lay.thresholds_path("seg").name == "thresholds.json"
    assert lay.participants_path("seg").name == "participants.json"
    assert lay.windows_path("seg").name == "windows.jsonl"
    assert lay.diff_path("seg", "g1").name == "diff.json"
    assert lay.report_path("seg", "g1").name == "report.json"
    assert lay.bank_dir("b1").parent.name == "bank"
    assert lay.aggregate_path("cell").parent.name == "aggregate"


def test_records_round_trip_through_the_layout(tmp_path):
    lay = ProLayout(tmp_path, "ver", "prof")
    anns = [fx.annotation("A-1"), fx.annotation("A-2", "C6", "antigravity", 5, 15)]
    path = write_records(lay.anomalies_path("seg", "g1"), anns, note="test")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    assert payload["n"] == 2 and payload["sha256"]
    back = [AnomalyAnnotation.from_dict(r) for r in payload["records"]]
    assert [a.anomaly_id for a in back] == ["A-1", "A-2"]


def test_the_proposals_queue_counts_recurrence_and_flags_promotable_entries(tmp_path):
    """§12: a C8 mechanism recurring across >= 3 source videos and >= 2 generators is the trigger
    to review it for promotion — adoption is a config edit and a new evaluator version."""
    lay = ProLayout(tmp_path, "ver", "prof")
    for stem in ("s1", "s2", "s3"):
        for gen in ("wan", "cosmos"):
            append_proposal(lay, "mechanism", {"name": "shadow detached", "stem": stem,
                                               "generator": gen})
    append_proposal(lay, "verb", {"name": "frobnicate", "stem": "s1", "generator": "wan"})
    tally = proposal_tally(lay)
    mech = tally["mechanism:shadow detached"]
    assert mech["count"] == 6 and mech["promotable"] is True
    assert tally["verb:frobnicate"]["promotable"] is False
