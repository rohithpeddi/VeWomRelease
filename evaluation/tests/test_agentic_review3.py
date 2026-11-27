"""Regression tests for the third implementation review (2026-09-16, six findings)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context, point_track_keys_for_ids
from evaluation.agentic.controller import AgenticConfig
from evaluation.agentic.executor import count_evidence, execute_check, primary_cache, usable_samples
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, CAL_UNMEASURABLE, RF, ST_OBSERVED, ST_UNRESOLVED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, static_box
from evaluation.tests.test_agentic_controller import candidate, make_controller, make_segment


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _record(check, floor=0.0, ceiling=1.0):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _metric(cid, metric, axis, scope, objects=None, window=None, tools=None, **kw):
    return Check(id=cid, phenomenon="p", construct=RF, metric=metric, axis=axis, scope=scope,
                 objects=objects or [], window=window or Window(full=True), tools=tools or [], **kw)


class TestReplayVersion:
    """Finding 1: execution options must not change the evaluator identity."""

    def test_execution_options_do_not_change_the_version(self, manifests):
        on = AgenticConfig(verifier_enabled=True).evaluator_version(manifests)
        assert AgenticConfig(verifier_enabled=False).evaluator_version(manifests) == on
        assert AgenticConfig(mode="diagnostic").evaluator_version(manifests) == on
        assert AgenticConfig(max_diagnostic_checks=9).evaluator_version(manifests) == on

    def test_replay_finds_a_verified_agenda(self, tmp_path):
        ctrl_on, _, _ = make_controller(tmp_path, verifier=True)
        seg = make_segment(tmp_path)
        frozen = ctrl_on.build_agenda(seg)
        assert frozen.capabilities["anchor_review"] is True
        ctrl_off, _, _ = make_controller(tmp_path, verifier=False)
        assert ctrl_off.evaluator_version == ctrl_on.evaluator_version
        reused = ctrl_off.load_frozen(seg.stem, seg)
        assert reused is not None and reused.agenda_sha256 == frozen.agenda_sha256
        rep = ctrl_off.evaluate_candidate(reused, seg, candidate(tmp_path, "good"))
        assert rep.budget_used["verifier_enabled"] is False


class TestPrimaryEvidence:
    def test_unrelated_caches_do_not_inflate_samples(self, tmp_path, manifests):
        """Finding 2: one processed detector frame + a dense tracker = one sample for a detector metric."""
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        det = json.loads((gen / "object_detector.json").read_text())
        det["data"]["frame_detections"] = {"15": det["data"]["frame_detections"]["15"]}
        (gen / "object_detector.json").write_text(json.dumps(det))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "object_presence_f1", "C", "set", window=Window(start_s=0.0, end_s=1.9),
                        tools=["object_detector", "object_tracker"], min_samples=4)
        assert primary_cache(check, manifests) == "object_detector"
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.samples == 1 and res.samples_source == "counted_frames"
        assert res.status == ST_UNRESOLVED

    def test_confirmed_absence_is_an_observed_failure(self, tmp_path, manifests):
        """Finding 3: processed frames with empty detections are evidence of absence."""
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", {"cup_1": ("cup", static_box(100, 100, 40, range(40)))}, generated=False)
        gen = sc.video("seg_gen_0", {})                               # 30 processed frames, no objects at all
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "object_presence_f1", "C", "set", window=Window(start_s=0.0, end_s=1.9),
                        tools=["object_detector"], min_samples=4)
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.samples == 20 and res.status == ST_OBSERVED and res.value == 0.0
        assert res.verdict == "fail"

    def test_camera_metrics_count_pose_transitions(self, tmp_path, manifests):
        """Finding 6: camera checks count pose transitions (and read num_steps when reported)."""
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        def pose(z):                       # 4x4 camera-to-world matrix, as the depth cache stores it
            return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1]]
        poses_o = {str(f): pose(f * 0.01) for f in range(40)}
        poses_g = {str(f): pose((f + 10) * 0.01) for f in range(30)}
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"depth_estimator": {"num_frames": 40, "frame_depths": {}, "camera_poses": poses_o}})
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True),
                       extra={"depth_estimator": {"num_frames": 30, "frame_depths": {}, "camera_poses": poses_g}})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "camera_agreement", "D", "global", window=Window(start_s=0.0, end_s=1.9),
                        tools=["depth_estimator"], min_samples=4)
        ctx = build_check_context(base, check)
        n, src = count_evidence(ctx, check, "frames", manifests)
        assert n >= 4 and src == "counted_pose_transitions"
        assert usable_samples({"num_steps": 19}, 0, "frames") == (19, "num_steps")
        res = execute_check(ctx, check, _record(check), manifests)
        assert res.samples >= 4                                         # never zero for valid poses


class TestPointTrackAssociation:
    def test_seed_frame_one_to_one(self):
        """Finding 4: association happens at the seed frame and is one-to-one."""
        tracker = {"tracks": {
            "cup_1": {"label": "cup", "trajectory": [{"frame": f, "bbox": [100 + 10 * f, 100, 140 + 10 * f, 140], "visible": True} for f in range(40)]},
            "cup_2": {"label": "cup", "trajectory": [{"frame": f, "bbox": [400, 100, 440, 140], "visible": True} for f in range(40)]},
        }}
        pt = {"object_tracks": {"cup_0": {"label": "cup", "seed_bbox": [100, 100, 140, 140]},
                                "cup_1": {"label": "cup", "seed_bbox": [400, 100, 440, 140]}}}
        assert point_track_keys_for_ids(pt, tracker, {"cup_1"}) == {"cup_0"}      # cup_1 passes 400 later; irrelevant
        assert point_track_keys_for_ids(pt, tracker, {"cup_2"}) == {"cup_1"}
        assert point_track_keys_for_ids(pt, tracker, {"cup_1", "cup_2"}) == {"cup_0", "cup_1"}


class TestCalibrationExecutionParity:
    """Finding 5: pair-keyed caches are instance-exact when labels are unique; calibration applies the gate."""

    def test_unique_labels_make_pair_caches_instance_exact(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        contacts = {"num_frames": sc.n_orig,
                    "frame_contacts": {str(f): {"person_0__ground_0": {"in_contact": f > 60}} for f in range(sc.n_orig)},
                    "contact_events": [{"pair": ["person_0", "ground_0"], "start_frame": 61, "end_frame": 90, "duration_frames": 30}]}
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False, extra={"contact_detector": contacts})
        gen_contacts = {"num_frames": sc.n_gen,
                        "frame_contacts": {str(f): {"person_0__ground_0": {"in_contact": f > 40}} for f in range(sc.n_gen)},
                        "contact_events": [{"pair": ["person_0", "ground_0"], "start_frame": 41, "end_frame": 70, "duration_frames": 30}]}
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True), extra={"contact_detector": gen_contacts})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "contact_event_score", "E", "instance_pair", objects=[["person_3", "ground_0"]],
                        window=Window(start_s=0.5, end_s=2.5),
                        tools=["object_detector", "depth_estimator", "contact_detector", "object_tracker"],
                        min_samples=1, alignment_policy="event")
        ctx = build_check_context(base, check)
        assert ctx.scope_level == "instance"
        kept = ctx.gen("contact_detector")["contact_events"]
        assert kept and kept[0]["pair"] == ["person_0", "ground_0"]

    def test_ambiguous_labels_stay_label_level(self, tmp_path):
        sc = Scene(tmp_path)
        tracks = sc.default_tracks(generated=False)
        tracks["person_9"] = ("person", static_box(500, 50, 60, range(sc.n_orig)))
        orig = sc.video("seg_orig", tracks, generated=False)
        gtracks = sc.default_tracks(generated=True)
        gtracks["person_9"] = ("person", static_box(500, 50, 60, range(sc.n_gen)))
        rel = {"num_frames": sc.n_gen, "frame_relations": {str(f): {"person_0__ground_0": "EC"} for f in range(sc.n_gen)}}
        gen = sc.video("seg_gen_0", gtracks, extra={"spatial_relation": rel})
        (orig / "spatial_relation.json").write_bytes((gen / "spatial_relation.json").read_bytes())
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "rcc8_frame_agreement", "E", "instance_pair", objects=[["person_3", "ground_0"]],
                        window=Window(start_s=0.5, end_s=2.5), tools=["spatial_relation", "object_tracker"], min_samples=1)
        ctx = build_check_context(base, check)
        assert ctx.scope_level == "label"                      # two persons: the pair cache cannot be tied to person_3

    def test_calibration_applies_the_execution_gate(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        (seg.calibration_dirs["ceiling"] / "object_tracker.json").unlink()      # correspondence impossible
        check = _metric("c", "instance_iou", "C", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"])
        rec, _ = ctrl.calibrate_check(seg, check)
        assert rec.status == CAL_UNMEASURABLE and rec.reason == "matching_not_performed"
