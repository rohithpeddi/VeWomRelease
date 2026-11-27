"""Contracts: manifests, vocabulary consistency, schema round-trips, Planner / Verifier parsing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import evidence as ev
from evaluation.agentic.calibration import assert_disjoint_corruptions
from evaluation.agentic.freeze import with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, Limits, parse_agenda, parse_finding, parse_observation
from evaluation.agentic.schema import (
    CA, PP, RF, VQ, Check, EvaluationAgenda, FEEDBACK_TYPES_PHASE_A, FEEDBACK_TYPES_PHASE_B, Window,
)

V1_SKILLS = {
    "object_permanence", "spatiotemporal_continuity", "size_constancy", "solidity_violation",
    "rcc8_consistency", "rcc8_transitive_closure", "depth_ordering", "topological_forecasting",
    "viewpoint_disambiguation", "material_consistency", "tunnel_effect",
}


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


@pytest.fixture
def inventory():
    return Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                                {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})


def sample_agenda_dict():
    return {
        "segment": "oops_1234_seg0",
        "focus": {"interaction": "grind"},
        "phenomena": [
            {"id": "p1", "type": "loss_of_support", "construct": "reference_fidelity",
             "subjects": ["person_3", "skateboard_1"], "onset_s": 0.0, "duration_s": 1.0, "weight": 0.4, "essential": True},
            {"id": "p2", "type": "contact_event", "construct": "reference_fidelity",
             "subjects": ["person_3", "ground"], "onset_s": 0.6, "duration_s": 0.5, "weight": 0.6, "essential": True},
            {"id": "p3", "type": "object_permanence", "construct": "physical_plausibility",
             "subjects": ["skateboard_1"], "onset_s": 0.3, "duration_s": 2.0, "weight": 1.0, "essential": False},
        ],
        "checks": [
            {"id": "c1", "phenomenon": "p2", "construct": "reference_fidelity", "kind": "metric",
             "metric": "contact_event_score", "scope": "instance_pair", "objects": [["person_3", "ground"]],
             "window": {"start_s": 0.5, "end_s": 1.3}, "dependency_group": "contact_detector:person_3__ground",
             "group_weight": 1.0, "member_weight": 0.6, "tools": ["object_detector", "depth_estimator", "contact_detector"],
             "rationale": "landing"},
            {"id": "c1b", "phenomenon": "p2", "construct": "reference_fidelity", "kind": "metric",
             "metric": "event_order_score", "scope": "instance_pair", "objects": [["person_3", "ground"]],
             "window": {"start_s": 0.0, "end_s": 1.5}, "dependency_group": "contact_detector:person_3__ground",
             "group_weight": 1.0, "member_weight": 0.4, "tools": ["contact_detector"]},
            {"id": "c2", "phenomenon": "p1", "construct": "reference_fidelity", "kind": "metric",
             "metric": "motion_profile_correlation", "scope": "instance", "objects": [["person_3"], ["skateboard_1"]],
             "window": {"start_s": 0.0, "end_s": 0.8}, "dependency_group": "object_tracker:person_3",
             "group_weight": 1.0, "member_weight": 1.0, "tools": ["object_tracker", "motion_estimator"]},
            {"id": "c3", "phenomenon": "p3", "construct": "physical_plausibility", "kind": "skill",
             "skill": "object_permanence", "skill_mode": "candidate_verdict", "scope": "instance",
             "params": {"object": "skateboard_1", "occluder": "person_3"},
             "window": {"start_s": 0.0, "end_s": 2.0}, "dependency_group": "object_tracker:skateboard_1",
             "group_weight": 1.0, "member_weight": 1.0, "tools": ["object_tracker", "point_tracker"]},
        ],
        "planner_confidence": 0.8,
    }


# ---------------------------------------------------------------------------
# manifests
# ---------------------------------------------------------------------------


class TestManifests:
    def test_v1_skill_vocabulary_matches_appendix(self, manifests):
        assert {s.name for s in manifests.v1_skills()} == V1_SKILLS
        assert len(manifests.skills) == 17

    def test_parameter_only_skills_excluded(self, manifests):
        for name in ("container_affordance", "support_relation", "shell_game", "invisible_displacement"):
            assert manifests.skill(name).status == "parameter_only"
            assert not manifests.skill(name).v1

    def test_phenomena_table_names_exist(self, manifests):
        for ptype, entry in manifests.phenomena["phenomena"].items():
            for c in entry["checks"]:
                if c["kind"] == "metric":
                    assert manifests.metric(c["metric"]) is not None, (ptype, c)
                    assert manifests.metric(c["metric"]).plannable, (ptype, c)
                else:
                    assert manifests.skill(c["skill"]).v1, (ptype, c)
                    assert c["skill_mode"] in manifests.skill(c["skill"]).modes
            for cache in entry.get("caches", []):
                assert manifests.resolve_cache(cache) is not None, (ptype, cache)

    def test_always_on_names_exist(self, manifests):
        for construct, entry in manifests.always_on["constructs"].items():
            for p in entry.get("phenomena") or []:
                for c in p["checks"]:
                    spec = manifests.metric(c["metric"])
                    assert spec is not None, c
                    assert spec.construct == construct, (c, spec.construct)

    def test_sides_from_manifest_not_construct(self, manifests):
        assert manifests.metric("quality_absolute").sides == "candidate"
        assert manifests.metric("quality_retention").sides == "both"
        for m in ("clip_adjacent_jump_match", "clip_longrange_drift_match", "vjepa2_longrange_drift_match"):
            assert manifests.metric(m).sides == "both"
        assert manifests.metric("boundary_lpips").sides == "seam"

    def test_ca_deferred_and_correctness_excluded(self, manifests):
        assert manifests.metric("prompt_adherence_gen").calibration == "deferred"
        assert manifests.metric("prompt_correctness_orig").construct is None
        assert not manifests.metric("prompt_correctness_orig").plannable

    def test_calibration_and_validation_corruptions_disjoint(self, manifests):
        assert_disjoint_corruptions(manifests)
        assert manifests.calibration_corruptions() and manifests.validation_corruptions()

    def test_alias_and_no_cache_tools(self, manifests):
        assert manifests.resolve_cache("pose_estimator") == "vitpose_poses"
        assert manifests.resolve_cache("segmentation") is None
        assert manifests.resolve_cache("nonexistent_tool") is None

    def test_manifest_sha_is_stable(self, manifests):
        assert manifests.manifest_sha256() == load_manifests().manifest_sha256()


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------


class TestSchema:
    def test_check_hash_ignores_weights(self):
        a = Check(id="c", phenomenon="p", construct=RF, metric="ade_2d", axis="D", group_weight=0.5, member_weight=1.0)
        b = Check(id="c", phenomenon="p", construct=RF, metric="ade_2d", axis="D", group_weight=1.0, member_weight=0.2)
        assert a.hash == b.hash
        c = Check(id="c", phenomenon="p", construct=RF, metric="ade_2d", axis="D", window=Window(start_s=0.5))
        assert c.hash != a.hash

    def test_agenda_round_trip(self, manifests, inventory):
        agenda = parse_agenda(sample_agenda_dict(), "oops_1234_seg0", manifests, inventory)
        assert agenda.valid, agenda.warnings
        # the only acceptable warnings are label -> unique-instance resolution notes
        assert all('resolved to its only instance' in w for w in agenda.warnings), agenda.warnings
        d = json.loads(json.dumps(agenda.to_dict()))
        back = EvaluationAgenda.from_dict(d)
        assert [c.hash for c in back.checks] == [c.hash for c in agenda.checks]
        assert back.compute_sha() == agenda.compute_sha()

    def test_requires_instance_match_only_rf_instance_scopes(self):
        assert Check(id="a", phenomenon="p", construct=RF, scope="instance").requires_instance_match
        assert not Check(id="b", phenomenon="p", construct=RF, scope="global").requires_instance_match
        assert not Check(id="c", phenomenon="p", construct=PP, scope="instance").requires_instance_match


# ---------------------------------------------------------------------------
# Planner parsing
# ---------------------------------------------------------------------------


class TestParseAgenda:
    def test_valid_agenda(self, manifests, inventory):
        agenda = parse_agenda(sample_agenda_dict(), "s", manifests, inventory)
        assert agenda.valid
        assert [c.id for c in agenda.checks] == ["c1", "c1b", "c2", "c3"]
        c3 = agenda.check_by_id("c3")
        assert c3.kind == "skill" and c3.skill_mode == "candidate_verdict" and c3.sides == "candidate"
        assert agenda.check_by_id("c1").sides == "both"
        assert agenda.check_by_id("c1").presence_check is False

    def test_json_text_with_fences_and_thinking(self, manifests, inventory):
        raw = "<think>hmm</think>\n```json\n" + json.dumps(sample_agenda_dict()) + "\n```"
        agenda = parse_agenda(raw, "s", manifests, inventory)
        assert agenda.valid and len(agenda.checks) == 4

    def test_construct_mismatch_dropped(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][2]["construct"] = "physical_plausibility"     # motion_profile_correlation is RF
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c2") is None
        assert any("c2" in w for w in agenda.warnings)

    def test_metric_construct_must_match_manifest(self, manifests, inventory):
        d = sample_agenda_dict()
        d["phenomena"][2]["construct"] = "reference_fidelity"
        d["phenomena"][2]["weight"] = 0.0
        d["phenomena"][0]["weight"], d["phenomena"][1]["weight"] = 0.4, 0.6
        d["checks"][3] = {"id": "c3", "phenomenon": "p3", "construct": "reference_fidelity", "kind": "metric",
                          "metric": "cng_transition_legality", "window": {"start_s": 0, "end_s": 1},
                          "group_weight": 1.0, "member_weight": 1.0}
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c3") is None

    def test_whole_clip_metric_needs_full_window(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][2].update({"metric": "video_caption_agreement", "scope": "global", "objects": [],
                               "window": {"start_s": 0.0, "end_s": 0.8}})
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c2") is None
        d["checks"][2]["window"] = {"full": True}
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c2") is not None and agenda.check_by_id("c2").window.full

    def test_weight_sum_rejected_not_defaulted(self, manifests, inventory):
        d = sample_agenda_dict()
        d["phenomena"][0]["weight"] = 0.5          # RF sums to 1.1
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert not agenda.valid and agenda.n_valid == 0
        d = sample_agenda_dict()
        d["checks"][0]["member_weight"] = 0.9      # group members sum to 1.3
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert not agenda.valid

    def test_missing_weights_rejected(self, manifests, inventory):
        d = sample_agenda_dict()
        del d["checks"][0]["group_weight"]; del d["checks"][0]["member_weight"]
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert not agenda.valid

    def test_unknown_metric_and_unavailable_skill_dropped(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][0]["metric"] = "object_motion_profile"
        d["checks"][3].update({"skill": "support_relation"})
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c1") is None and agenda.check_by_id("c3") is None

    def test_skill_mode_must_match_construct(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][3]["skill_mode"] = "agreement"         # PP phenomenon
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c3") is None

    def test_conditioning_not_plannable(self, manifests, inventory):
        d = sample_agenda_dict()
        d["phenomena"].append({"id": "p4", "type": "conditioning", "construct": "conditioning_adherence", "weight": 1.0})
        d["checks"].append({"id": "c9", "phenomenon": "p4", "construct": "conditioning_adherence", "kind": "metric",
                            "metric": "prompt_adherence_gen", "window": {"full": True}, "group_weight": 1, "member_weight": 1})
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.phenomenon_by_id("p4") is None and agenda.check_by_id("c9") is None

    def test_objects_resolved_or_dropped(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][2]["objects"] = [["persn_3"], ["skateboard_1"]]      # fuzzy: 'persn_3' -> no instance, label 'persn' ~ person
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c2") is not None
        d["checks"][2]["objects"] = [["unicorn"]]
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.check_by_id("c2") is None

    def test_pre_pnr_window_clipped_in_future_only(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][2]["window"] = {"start_s": -0.3, "end_s": 0.6}
        agenda = parse_agenda(d, "s", manifests, inventory, comparison_mode="future_only")
        assert agenda.check_by_id("c2").window.start_s == 0.0 and agenda.check_by_id("c2").window.clipped
        agenda = parse_agenda(d, "s", manifests, inventory, comparison_mode="full_video")
        assert agenda.check_by_id("c2").window.start_s == -0.3

    def test_min_samples_feasibility(self, manifests, inventory):
        d = sample_agenda_dict()
        d["checks"][2]["window"] = {"start_s": 0.0, "end_s": 0.1}     # 6 samples needed at 1/30 s -> only 4
        agenda = parse_agenda(d, "s", manifests, inventory, frame_step_s=1 / 30)
        assert agenda.check_by_id("c2") is None

    def test_limits(self, manifests, inventory):
        agenda = parse_agenda(sample_agenda_dict(), "s", manifests, inventory, Limits(max_checks=2))
        assert len(agenda.checks) == 2

    def test_fixed_set_appended_and_not_counted(self, manifests, inventory):
        agenda = parse_agenda(sample_agenda_dict(), "s", manifests, inventory)
        n = agenda.n_valid
        agenda = with_fixed(agenda, manifests, include_ca=False)
        assert agenda.n_valid == n
        fixed = [c for c in agenda.checks if c.fixed]
        assert {c.metric for c in fixed} == {"cng_transition_legality", "quality_absolute", "boundary_lpips",
                                             "clip_adjacent_jump_match",
                                             # the fixed semantic level (section 5.6.4, change-based since review 8)
                                             "video_caption_agreement", "event_onset_f1", "relation_transition_f1",
                                             "end_state_relation_f1", "clip_trajectory_dtw", "end_state_clip_similarity",
                                             # the generation-artefact set (section 5.7, r3.17)
                                             "unexplained_entry_rate", "unexplained_exit_rate", "shape_stability",
                                             "colour_stability", "motion_smoothness",
                                             # the ++ fallbacks (section 5.8, r3.19): massless, never voting
                                             "vjepa2_global_distance"}
        assert {c.id for c in fixed if c.is_fallback} == {"fb_vjepa2_global", "fb_relation_transitions_scene",
                                                          "fb_end_state_relations_scene"}
        assert all(c.weight_in_phenomenon == 0.0 for c in fixed if c.is_fallback)
        assert all(c.is_semantic for c in fixed if c.construct == "reference_fidelity")
        assert not any(c.construct == CA for c in agenda.checks)
        agenda = with_fixed(agenda, manifests, include_ca=True)
        assert {c.metric for c in agenda.checks if c.construct == CA} == {"prompt_adherence_gen", "conditioning_realisation"}
        assert all(c.calibration == "deferred" for c in agenda.checks if c.construct == CA)
        # idempotent
        before = len(agenda.checks)
        agenda = with_fixed(agenda, manifests, include_ca=True)
        assert len(agenda.checks) == before


# ---------------------------------------------------------------------------
# Verifier parsing + blinding
# ---------------------------------------------------------------------------


class TestVerifierParsing:
    def _records(self):
        ro = [ev.record("orig", "contact_detector", ["person_3", "ground"], 0.63, "onset EC")]
        rg = [ev.record("gen", "object_tracker", ["person_3"], 0.9, "track ends")]
        return ro, rg

    def test_blind_round_trip(self):
        ro, rg = self._records()
        a, b, mapping = ev.blind(ro, rg, "gen_left")
        assert a[0].eid.startswith("A:") and b[0].eid.startswith("B:")
        assert a[0].side == "" and "orig" not in a[0].eid and "gen" not in a[0].eid
        assert mapping[a[0].eid] == rg[0].eid and mapping[b[0].eid] == ro[0].eid
        assert ev.unblind([a[0].eid, "bogus"], mapping) == [rg[0].eid, "bogus"]

    def test_observation_maps_letters_back_and_validates_cites(self):
        ro, rg = self._records()
        a, b, mapping = ev.blind(ro, rg, "orig_left")
        shown = ev.shown_eids(a, b)
        raw = json.dumps({"sides": {"A": {"summary": "lands", "cites": [a[0].eid, "A:fabricated"]},
                                    "B": {"summary": "drifts", "cites": [b[0].eid]}},
                          "instance_match": "matched", "confidence": 0.7})
        obs = parse_observation(raw, "c1", shown, mapping, "orig_left")
        assert obs.sides["orig"]["cites"] == [ro[0].eid]
        assert obs.sides["gen"]["cites"] == [rg[0].eid]
        assert obs.confidence_stage1 == 0.7 and obs.instance_match == "matched"

    def test_finding_has_no_score_and_drops_uncited_feedback(self):
        ro, rg = self._records()
        shown = ev.shown_eids(ro, rg)
        raw = json.dumps({"agreement": "disagree", "mechanism": "detector_flood", "note": "n", "score": 0.99,
                          "verdict_reading": "fail", "confidence": 0.6,
                          "feedback": [{"type": "contested_result", "claim": "x", "evidence": [ro[0].eid], "severity": 0.5},
                                       {"type": "contested_result", "claim": "y", "evidence": ["made:up"], "severity": 0.9},
                                       {"type": "missing_phenomenon", "claim": "z", "evidence": [ro[0].eid]}]})
        f = parse_finding(raw, "c1", None, shown, FEEDBACK_TYPES_PHASE_B, "candidate")
        assert f.contested and not hasattr(f, "score")
        assert [x.claim for x in f.feedback] == ["x"]          # uncited and disallowed types dropped
        assert f.feedback[0].scope == "candidate"

    def test_phase_a_feedback_types(self):
        ro, rg = self._records()
        shown = ev.shown_eids(ro, rg)
        raw = json.dumps({"feedback": [{"type": "window_shift", "scope": "task", "check_id": "c1", "claim": "late",
                                        "evidence": [ro[0].eid], "severity": 0.4, "suggest": {"window": {"start_s": 0.5}}},
                                       {"type": "candidate_observation", "scope": "candidate", "claim": "no",
                                        "evidence": [rg[0].eid]}]})
        f = parse_finding(raw, "c1", None, shown, FEEDBACK_TYPES_PHASE_A, "task")
        assert [x.type for x in f.feedback] == ["window_shift"]


class TestPerCheckWeights:
    """Planner gives one weight_in_phenomenon per check; group / member weights are derived, not defaulted."""

    def test_group_and_member_weights_derived_from_per_check_weights(self, manifests, inventory):
        d = sample_agenda_dict()
        for c in d["checks"]:
            c.pop("group_weight", None); c.pop("member_weight", None)
        # p2: c1 (0.7) and c1b (0.3) share the contact_detector group; p1: c2 alone; p3: c3 alone
        d["checks"][0]["weight_in_phenomenon"] = 0.7
        d["checks"][1]["weight_in_phenomenon"] = 0.3
        d["checks"][2]["weight_in_phenomenon"] = 1.0
        d["checks"][3]["weight_in_phenomenon"] = 1.0
        agenda = parse_agenda(d, "s", manifests, inventory)
        assert agenda.valid, agenda.warnings
        c1, c1b = agenda.check_by_id("c1"), agenda.check_by_id("c1b")
        assert c1.dependency_group == c1b.dependency_group
        assert c1.group_weight == pytest.approx(1.0) and c1.member_weight == pytest.approx(0.7)
        assert c1b.member_weight == pytest.approx(0.3)
        assert c1.weight_in_phenomenon == pytest.approx(0.7) and c1b.weight_in_phenomenon == pytest.approx(0.3)

    def test_per_check_weights_must_still_sum_to_one_and_cannot_mix(self, manifests, inventory):
        d = sample_agenda_dict()
        for c in d["checks"]:
            c.pop("group_weight", None); c.pop("member_weight", None)
        d["checks"][0]["weight_in_phenomenon"] = 0.7
        d["checks"][1]["weight_in_phenomenon"] = 0.7            # 1.4 inside p2
        d["checks"][2]["weight_in_phenomenon"] = 1.0
        d["checks"][3]["weight_in_phenomenon"] = 1.0
        assert not parse_agenda(d, "s", manifests, inventory).valid
        d["checks"][1]["weight_in_phenomenon"] = 0.3
        d["checks"][1]["group_weight"] = 1.0; d["checks"][1]["member_weight"] = 0.3
        bad = parse_agenda(d, "s", manifests, inventory)
        assert not bad.valid and any("mixes weight_in_phenomenon" in w for w in bad.warnings)
