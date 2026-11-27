"""Real-executor regression tests for the 2026-09-15 implementation review (docs/AGENTIC_IMPLEMENTATION_REVIEW.md).

Each test reproduces one recorded probe through ``executor.execute_check`` on synthetic caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context
from evaluation.agentic.controller import AgenticConfig
from evaluation.agentic.executor import _run_skill, _skills, execute_check, usable_samples
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, parse_agenda
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, PP, RF, ST_OBSERVED, ST_UNAVAILABLE, ST_UNRESOLVED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring.aggregate import load_weights
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, static_box, write_cache
from evaluation.tests.test_agentic_contracts import sample_agenda_dict


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _record(check, floor=0.0, ceiling=1.0):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _metric(cid, metric, axis, scope, objects=None, window=None, construct=RF, tools=None, **kw):
    spec_tools = tools or []
    return Check(id=cid, phenomenon="p", construct=construct, metric=metric, axis=axis, scope=scope,
                 objects=objects or [], window=window or Window(full=True), tools=spec_tools, **kw)


class TestWindowEnforcement:
    """Finding 1: an object present only outside the selected window must not affect presence."""

    def test_presence_ignores_objects_outside_window(self, tmp_path, manifests):
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig_tracks = sc.default_tracks(generated=False)
        # a plate that exists ONLY in the first 0.5 s after the PNR (orig frames 20-24)
        orig_tracks["plate_1"] = ("plate", static_box(400, 20, 30, range(20, 25)))
        orig = sc.video("seg_orig", orig_tracks, generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))          # no plate at all
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        early = _metric("c", "object_presence_f1", "C", "set", window=Window(start_s=0.0, end_s=0.4), tools=["object_detector"], min_samples=2)
        late = _metric("c2", "object_presence_f1", "C", "set", window=Window(start_s=1.0, end_s=1.9), tools=["object_detector"], min_samples=2)
        r_early = apply_status(early, execute_check(build_check_context(base, early), early, _record(early), manifests))
        r_late = apply_status(late, execute_check(build_check_context(base, late), late, _record(late), manifests))
        assert r_early.status == ST_OBSERVED and r_early.value < 1.0          # plate vanished in the early window
        assert r_late.status == ST_OBSERVED and r_late.value == pytest.approx(1.0)   # plate never in the late window
        # invariance: perturbing frames OUTSIDE the late window does not change its score
        assert r_late.detail.get("vanished") == []


class TestScopeEnforcement:
    """Finding 2: a cup-only check must not be penalised by an unrelated plate."""

    def test_label_scoped_presence_ignores_other_labels(self, tmp_path, manifests):
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig_tracks = sc.default_tracks(generated=False)
        orig_tracks["plate_1"] = ("plate", static_box(400, 20, 30, range(40)))
        orig = sc.video("seg_orig", orig_tracks, generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))            # plate absent
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        all_labels = _metric("a", "object_presence_f1", "C", "set", tools=["object_detector"], min_samples=2)
        cup_only = _metric("b", "object_presence_f1", "C", "label", objects=[["skateboard"]], tools=["object_detector"], min_samples=2)
        r_all = apply_status(all_labels, execute_check(build_check_context(base, all_labels), all_labels, _record(all_labels), manifests))
        r_cup = apply_status(cup_only, execute_check(build_check_context(base, cup_only), cup_only, _record(cup_only), manifests))
        assert r_all.value < 1.0
        assert r_cup.value == pytest.approx(1.0) and r_cup.scope_level == "label"
        assert r_cup.detail.get("vanished") == []

    def test_instance_scope_filters_tracker_to_exact_ids(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig_tracks = sc.default_tracks(generated=False)
        orig_tracks["skateboard_2"] = ("skateboard", static_box(500, 250, 40, range(sc.n_orig)))
        orig = sc.video("seg_orig", orig_tracks, generated=False)
        gen_tracks = sc.default_tracks(generated=True)
        gen_tracks["skateboard_2"] = ("skateboard", static_box(500, 250, 40, range(sc.n_gen)))
        gen = sc.video("seg_gen_0", gen_tracks)
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "instance_iou", "C", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"])
        ctx = build_check_context(base, check)
        assert set(ctx.orig("object_tracker")["tracks"]) == {"skateboard_1"}
        assert set(ctx.gen("object_tracker")["tracks"]) == {"skateboard_1"}
        assert ctx.matched_gen == {"skateboard_1": "skateboard_1"}


class TestCorrespondence:
    """Finding 3: required correspondence must be established, or the check is unresolved."""

    def test_instance_metric_without_trackers_is_unresolved(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        (orig / "object_tracker.json").unlink(); (gen / "object_tracker.json").unlink()
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "instance_iou", "C", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"])
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_UNAVAILABLE and "object_tracker" not in res.reason or res.status == ST_UNRESOLVED
        # with the tracker declared as a dependency the cache is simply missing -> unavailable, never observed
        assert res.status != ST_OBSERVED

    def test_tracker_is_a_declared_dependency_of_instance_metrics(self, manifests):
        for m in ("instance_iou", "geometric_agreement", "track_similarity", "pose_fidelity", "contact_event_score"):
            assert "object_tracker" in manifests.metric(m).needs, m

    def test_matched_instances_are_observed(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "instance_iou", "C", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"])
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_OBSERVED and res.match_outcome == "matched" and res.scope_level == "instance"


class TestUsableSamples:
    """Finding 4: eligibility counts the metric's observations, not aligned pairs."""

    def test_geometric_agreement_with_one_frame_is_unresolved(self, tmp_path, manifests):
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen_tracks = {"skateboard_1": ("skateboard", static_box(110, 190, 40, [15]))}   # one populated frame
        gen = sc.video("seg_gen_0", gen_tracks)
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "geometric_agreement", "C", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.5), tools=["object_detector", "object_tracker"], min_samples=4)
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.samples_source == "num_samples" and res.samples <= 1
        assert res.status == ST_UNRESOLVED and res.reason.startswith("insufficient_samples")

    def test_usable_samples_prefers_metric_fields(self):
        assert usable_samples({"num_samples": 3, "num_pairs": 20}, 20) == (3, "num_samples")
        assert usable_samples({"evidence_coverage": 0.5, "num_pairs": 20}, 0) == (10, "evidence_coverage")
        assert usable_samples({"evidence_coverage": 0.5}, 7) == (7, "counted")      # coverage alone is not a count
        assert usable_samples({}, 20) == (20, "counted")                             # the caller's COUNTED evidence


class TestSideSpecificCaches:
    """Finding 12: paired caches stored under the generated video only."""

    def test_pixel_metrics_gen_only_is_scored(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True),
                       extra={"pixel_metrics": {"lpips_future_mean": 0.2, "num_pairs": 10}})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "lpips_future", "J", "global", tools=["pixel_metrics"], min_samples=1,
                        temporal_support="whole_clip")
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_OBSERVED and res.value == pytest.approx(0.8)

    def test_camera_metrics_depend_on_depth_cache(self, manifests):
        assert manifests.metric("camera_agreement").needs == ["depth_estimator"]
        assert manifests.metric("camera_rotation_geodesic").needs == ["depth_estimator"]

    def test_j_future_metrics_are_whole_clip(self, manifests):
        for m in ("lpips_future", "ssim_future", "tlp_ratio"):
            assert manifests.metric(m).whole_clip


class TestSkillDispatch:
    """Finding 13: every advertised v1 skill goes through a real dispatcher."""

    def test_all_v1_skills_are_registered(self, manifests):
        registry = _skills()
        for s in manifests.v1_skills():
            assert s.name in registry, s.name

    def test_tunnel_effect_and_transitive_closure_are_invoked(self, tmp_path, manifests):
        for name, params in (("tunnel_effect", {"object": "skateboard", "occluder": "person"}),
                             ("rcc8_transitive_closure", {"chain": [], "query_subject": "a", "query_object": "b"})):
            check = Check(id="s", phenomenon="p", construct=RF, kind="skill", skill=name, skill_mode="agreement", params=params)
            res = _run_skill({"spatial_relation": {}, "motion_estimator": {}, "optical_flow_estimator": {}}, check)
            assert res is not None and res.skill == name


class TestFullVideoSlicing:
    """Finding 14: skill facts are sliced to the context window in every mode."""

    def test_full_video_original_side_is_sliced(self, tmp_path, manifests):
        from evaluation.agentic.executor import _skill_facts
        sc = Scene(tmp_path, mode="full_video", gen_start=0, n_gen=120)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = Check(id="s", phenomenon="p", construct=PP, kind="skill", skill="object_permanence",
                      skill_mode="candidate_verdict", scope="instance", params={"object": "skateboard_1"},
                      window=Window(start_s=0.0, end_s=1.0), context_before_s=0.2, context_after_s=0.2,
                      tools=["object_tracker", "point_tracker"])
        ctx = build_check_context(base, check)
        facts = _skill_facts(ctx, "orig", check)
        frames = [p["frame"] for tr in facts["object_tracker"]["tracks"].values() for p in tr["trajectory"]]
        assert frames and max(frames) < 60                     # only the windowed slice, re-indexed from its start


class TestRawDiagnostics:
    def test_raw_ok_yields_a_flagged_score(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "object_presence_f1", "C", "set", tools=["object_detector"], min_samples=2)
        res = apply_status(check, execute_check(build_check_context(base, check), check, None, manifests, raw_ok=True))
        assert res.raw and res.status == ST_OBSERVED and res.score is not None
        plain = apply_status(check, execute_check(build_check_context(base, check), check, None, manifests))
        assert plain.status == ST_UNRESOLVED                    # no calibration, no raw permission -> no score


class TestParserAuthority:
    """Findings 7 and 8: weights are validated; capability fields come from the manifest."""

    def test_negative_or_nonfinite_weights_rejected(self, manifests):
        inv = Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                                   {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})
        d = sample_agenda_dict()
        d["checks"][0]["member_weight"], d["checks"][1]["member_weight"] = -1.0, 2.0
        assert not parse_agenda(d, "s", manifests, inv).valid
        d = sample_agenda_dict()
        d["phenomena"][0]["weight"] = float("nan")
        assert not parse_agenda(d, "s", manifests, inv).valid
        d = sample_agenda_dict()
        d["checks"][0]["window"] = {"start_s": float("inf"), "end_s": 1.0}
        assert parse_agenda(d, "s", manifests, inv).check_by_id("c1") is None

    def test_planner_cannot_relax_capabilities(self, manifests):
        inv = Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                                   {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})
        d = sample_agenda_dict()
        d["checks"][2].update({"metric": "video_caption_agreement", "scope": "global", "objects": [],
                               "temporal_support": "window", "window": {"start_s": 0.0, "end_s": 0.8}})
        agenda = parse_agenda(d, "s", manifests, inv)
        assert agenda.check_by_id("c2") is None                 # whole-clip stays whole-clip
        d = sample_agenda_dict()
        d["checks"][2]["min_samples"] = 1                       # spec says 6
        d["checks"][2]["presence_check"] = True
        d["checks"][2]["tools"] = ["vitpose_poses"]             # supplements, never replaces
        agenda = parse_agenda(d, "s", manifests, inv)
        c2 = agenda.check_by_id("c2")
        assert c2.min_samples == 6 and c2.presence_check is False
        assert set(c2.tools) >= {"object_tracker", "motion_estimator", "vitpose_poses"}
        assert any("override" in w for w in agenda.warnings)
        d = sample_agenda_dict()
        d["checks"][0]["scope"] = "set"                          # widening instance_pair -> set is refused
        assert parse_agenda(d, "s", manifests, inv).check_by_id("c1") is None


class TestEffectiveConfigHash:
    """Finding 9: score-affecting configuration changes the evaluator version."""

    def test_gen_fps_and_metric_params_change_version(self, manifests):
        base = AgenticConfig(gen_fps=16.0, weights={"metric_params": {"center_error_norm": 0.25}})
        v0 = base.evaluator_version(manifests)
        assert AgenticConfig(gen_fps=30.0, weights={"metric_params": {"center_error_norm": 0.25}}).evaluator_version(manifests) != v0
        assert AgenticConfig(gen_fps=16.0, weights={"metric_params": {"center_error_norm": 999}}).evaluator_version(manifests) != v0
        assert AgenticConfig(gen_fps=16.0, weights={"metric_params": {"center_error_norm": 0.25}}).evaluator_version(manifests) == v0
        assert AgenticConfig(comparison_mode="full_video").evaluator_version(manifests) != AgenticConfig().evaluator_version(manifests)
