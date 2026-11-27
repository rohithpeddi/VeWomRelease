"""Regression tests for docs/AGENTIC_IMPLEMENTATION_REVIEW_2026-09-16.md (eight findings)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import evidence as ev
from evaluation.agentic.context import build_check_context, filter_facts_window, window_pairs
from evaluation.agentic.controller import AgenticConfig, CandidateInputs
from evaluation.agentic.executor import count_evidence, execute_check, usable_samples
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, CAL_UNMEASURABLE, RF, ST_OBSERVED, ST_UNAVAILABLE, ST_UNRESOLVED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.run_agentic_scoring import aggregate, aggregate_replicates
from evaluation.scoring.alignment import build_alignment, series_start_row, slice_motion_post_pnr
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, static_box, write_cache
from evaluation.tests.test_agentic_controller import (
    FakeModel, TinyFrameSource, candidate, make_controller, make_segment,
)


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _record(check, floor=0.0, ceiling=1.0):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _metric(cid, metric, axis, scope, objects=None, window=None, tools=None, **kw):
    return Check(id=cid, phenomenon="p", construct=RF, metric=metric, axis=axis, scope=scope,
                 objects=objects or [], window=window or Window(full=True), tools=tools or [], **kw)


# ---------------------------------------------------------------------------
# 1. same-label instances in detector-based metrics
# ---------------------------------------------------------------------------


class TestSameLabelInstances:
    def _scene(self, tmp_path, cup2_orig_shift=0.0):
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", {
            "cup_1": ("cup", static_box(100, 100, 40, range(40))),
            "cup_2": ("cup", static_box(400 + cup2_orig_shift, 100, 40, range(40))),
        }, generated=False)
        gen = sc.video("seg_gen_0", {"cup_1": ("cup", static_box(100, 100, 40, range(30)))})   # cup_2 omitted
        return sc, orig, gen

    def test_cup1_scoped_check_ignores_cup2(self, tmp_path, manifests):
        sc, orig, gen = self._scene(tmp_path)
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "geometric_agreement", "C", "instance", objects=[["cup_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"], min_samples=4)
        ctx = build_check_context(base, check)
        # the scoped detector cache is re-derived from the selected tracks: cup_2 is gone
        assert {d["label"] for dets in ctx.orig("object_detector")["frame_detections"].values() for d in dets} == {"cup"}
        assert all(len(dets) <= 1 for dets in ctx.orig("object_detector")["frame_detections"].values())
        res = apply_status(check, execute_check(ctx, check, _record(check), manifests))
        assert res.status == ST_OBSERVED and res.scope_level == "instance"
        assert res.value == pytest.approx(1.0)

    def test_invariance_to_the_other_instance(self, tmp_path, manifests):
        scores = []
        for shift in (0.0, 60.0):
            sc, orig, gen = self._scene(tmp_path / f"s{int(shift)}", cup2_orig_shift=shift)
            base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
            check = _metric("c", "instance_iou", "C", "instance", objects=[["cup_1"]],
                            window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"], min_samples=4)
            res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
            assert res.status == ST_OBSERVED
            scores.append(res.value)
        assert scores[0] == pytest.approx(scores[1])

    def test_label_keyed_cache_downgrades_scope(self, tmp_path, manifests):
        sc, orig, gen = self._scene(tmp_path)
        pt = {"num_frames": 40, "object_tracks": {"cup_0": {"label": "cup", "tracks": [[[100, 100]]] * 40, "visibility": [[1]] * 40},
                                                  "cup_1": {"label": "cup", "tracks": [[[400, 100]]] * 40, "visibility": [[1]] * 40}}}
        write_cache(orig, "point_tracker", pt); write_cache(gen, "point_tracker", {"num_frames": 30, "object_tracks": {"cup_0": pt["object_tracks"]["cup_0"]}})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "track_similarity", "D", "instance", objects=[["cup_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["point_tracker", "object_tracker"], min_samples=4)
        ctx = build_check_context(base, check)
        # point tracks carry no seed_bbox here -> they cannot be tied to cup_1 -> weakest level is label
        assert ctx.scope_level == "label"
        res = apply_status(check, execute_check(ctx, check, _record(check), manifests))
        assert res.status != ST_OBSERVED and (res.reason.startswith("instance_scope_not_enforced") or res.status == ST_UNAVAILABLE)


# ---------------------------------------------------------------------------
# 2. full-video motion start row
# ---------------------------------------------------------------------------


class TestFullVideoStartRow:
    def test_series_start_row_honours_scored_window(self):
        spec = build_alignment({"pnr_frame_relative": 10, "fps": 10.0}, 40, 40, 10.0,
                               {"comparison_mode": "full_video", "gen_start": 0, "gen_fps": 10.0, "exact": True})
        assert series_start_row(spec, "orig") == 0
        w = spec.windowed(10, 20)
        assert series_start_row(w, "orig") == 10 and series_start_row(w, "gen") == 10
        motion = {"object_motion": {"cup": {"velocities": [[i, 0] for i in range(40)]}}}
        sliced = slice_motion_post_pnr(motion, w, "orig")
        assert [v[0] for v in sliced["object_motion"]["cup"]["velocities"]] == list(range(10, 20))


# ---------------------------------------------------------------------------
# 3. sample units
# ---------------------------------------------------------------------------


class TestSampleUnits:
    def test_presence_with_one_detector_frame_is_unresolved(self, tmp_path, manifests):
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", {"skateboard_1": ("skateboard", static_box(110, 190, 40, [15]))})
        # only ONE frame was actually processed by the detector (the others carry no key at all);
        # a processed-but-empty frame would count as evidence of absence (review-3 finding 3)
        det = json.loads((gen / "object_detector.json").read_text())
        det["data"]["frame_detections"] = {"15": det["data"]["frame_detections"]["15"]}
        (gen / "object_detector.json").write_text(json.dumps(det))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "object_presence_f1", "C", "set", window=Window(start_s=0.0, end_s=1.9),
                        tools=["object_detector"], min_samples=4)
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.samples_source == "counted_frames" and res.samples == 1
        assert res.status == ST_UNRESOLVED and res.reason.startswith("insufficient_samples")

    def test_object_counts_are_not_frames(self):
        assert usable_samples({"num_objects": 1}, 12, "frames") == (12, "counted")
        assert usable_samples({"num_objects": 3}, 12, "objects") == (3, "num_objects")
        assert usable_samples({"num_pairs": 7}, 0, "events") == (0, "counted")   # num_pairs is not an event count
        assert usable_samples({"num_events": 2}, 0, "events") == (2, "num_events")
        assert usable_samples({}, 0, "clip") == (0, "counted")

    def test_motion_profile_counts_trajectory_frames(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _metric("c", "motion_profile_correlation", "D", "instance", objects=[["skateboard_1"]],
                        window=Window(start_s=0.0, end_s=1.0), tools=["object_tracker", "motion_estimator"], min_samples=6)
        ctx = build_check_context(base, check)
        n, src = count_evidence(ctx, check, "frames")
        assert src == "counted_frames" and n >= 6            # one object, a long visible trajectory: many frames, not 1

    def test_calibration_applies_the_same_rule(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        original_execute = ctrl.execute

        def starved(ctx, check, record, manifests, raw_ok=False):
            res = original_execute(ctx, check, record, manifests, raw_ok=raw_ok)
            res.samples = 0
            return res
        ctrl.execute = starved
        check = _metric("c", "quality_absolute", "A", "global", window=Window(full=True), tools=["vbench"], min_samples=1)
        check.construct = "visual_quality"; check.sides = "candidate"
        rec, _ = ctrl.calibrate_check(seg, check)
        assert rec.status == CAL_UNMEASURABLE and rec.reason.startswith("insufficient_samples")   # no full-window bypass


# ---------------------------------------------------------------------------
# 4 + 5. replicate-aware, common-population aggregation
# ---------------------------------------------------------------------------


def _rep(seg, gen, cell, lower, cov=1.0, **flags):
    cs = {"construct": "reference_fidelity", "planned": 1.0, "lower": lower, "upper": lower, "coverage": cov}
    cs.update(flags)
    return {"segment": seg, "gen_video_id": gen, "evaluator_version": "ev", "agenda_sha256": "a", "anchors_sha256": "x",
            "adjudications_sha256": None, "cell": cell, "constructs": {"reference_fidelity": cs}}


class TestAggregation:
    def test_replicates_are_order_invariant(self):
        a0, a1, b = _rep("s1", "A_gen_0", "A", 0.0), _rep("s1", "A_gen_1", "A", 1.0), _rep("s1", "B_gen_0", "B", 0.5)
        o1 = aggregate([a0, a1, b])["pairwise_on_common_population"]["A vs B"]["reference_fidelity"]
        o2 = aggregate([a1, a0, b])["pairwise_on_common_population"]["A vs B"]["reference_fidelity"]
        assert o1 == o2
        agg = aggregate_replicates([a1, a0])["reference_fidelity"]
        assert agg.lower == pytest.approx(0.5) and agg.upper == pytest.approx(0.5)
        assert aggregate([a0, a1, b])["n_replicates"] == {"A/s1": 2}

    def test_summaries_use_the_common_population(self):
        reps = [_rep("shared", "A_gen_0", "A", 0.0), _rep("only_a", "A_gen_0", "A", 1.0), _rep("shared", "B_gen_0", "B", 0.5)]
        out = aggregate(reps)
        assert out["common_population"]["reference_fidelity"] == ["shared"]
        a = out["summary_by_cell"]["A"]["constructs"]["reference_fidelity"]
        assert a["common_population"]["lower_bound"]["mean"] == pytest.approx(0.0)
        assert a["all_rows_descriptive"]["mean"] == pytest.approx(0.5)
        assert out["pairwise_on_common_population"]["A vs B"]["reference_fidelity"] == {"B": 1}

    def test_calibration_gaps_excluded_before_means_and_pairs(self):
        reps = [_rep("s1", "A_gen_0", "A", 0.9, pass_blocked=True), _rep("s1", "B_gen_0", "B", 0.5),
                _rep("s2", "A_gen_0", "A", 0.9), _rep("s2", "B_gen_0", "B", 0.5, cov=0.3)]
        out = aggregate(reps)
        assert out["common_population"]["reference_fidelity"] == []
        assert out["summary_by_cell"]["A"]["excluded"]["reference_fidelity"] == {"pass_blocked": 1}
        assert out["summary_by_cell"]["B"]["excluded"]["reference_fidelity"] == {"coverage_below_floor": 1}
        assert {g["reason"] for g in out["calibration_gaps"]} == {"pass_blocked", "coverage_below_floor"}
        assert out["pairwise_on_common_population"]["A vs B"] == {}

    def test_cell_includes_generator(self):
        c = CandidateInputs(gen_video_id="g", gen_dir=Path("."), setting="zero_shot", generator="wan22", method="m1")
        assert c.cell == "zero_shot|wan22|m1"


# ---------------------------------------------------------------------------
# 6. Phase A evidence comes from the segment's own videos
# ---------------------------------------------------------------------------


class RecordingFactory:
    def __init__(self, tmp_path: Path):
        self.calls: List[Dict[str, Optional[str]]] = []
        self.tmp = tmp_path

    def __call__(self, orig_video, other_video, out_dir):
        self.calls.append({"orig": str(orig_video) if orig_video else None, "other": str(other_video) if other_video else None,
                           "out": str(out_dir)})
        return TinyFrameSource(Path(out_dir))


class TestPhaseAFrameIdentity:
    def test_two_segments_never_share_a_provider(self, tmp_path):
        factory = RecordingFactory(tmp_path)
        from evaluation.agentic.controller import Controller, RefineConfig
        from evaluation.agentic.parser import Limits
        from evaluation.agentic.planner import Planner
        from evaluation.agentic.storage import Layout
        from evaluation.agentic.verifier import Verifier
        from evaluation.tests.test_agentic_controller import make_executor
        manifests = load_manifests()
        cfg = AgenticConfig(refine=RefineConfig(max_refine_rounds=0), seed=0, gen_fps=30.0)
        layout = Layout(tmp_path / "out", cfg.evaluator_version(manifests))
        model = FakeModel()
        ctrl = Controller(cfg, manifests, layout, Planner(model, manifests, Limits()), Verifier(model, manifests, seed=0),
                          execute=make_executor({"ceiling": 0.95, "floor_frozen": 0.1, "floor_mismatch": 0.3, "good": 0.8}),
                          frame_source_factory=factory)
        for name in ("one", "two"):
            sc = Scene(tmp_path / f"cache_{name}")
            seg = make_segment(tmp_path / name, scene=sc)
            seg.stem = f"seg_{name}"
            seg.video_path = tmp_path / f"{name}_orig.mp4"; seg.video_path.write_bytes(b"x")
            seg.calibration_videos = {r: tmp_path / f"{name}_{r}.mp4" for r in ("ceiling", "floor_frozen", "floor_mismatch")}
            for v in seg.calibration_videos.values():
                v.write_bytes(b"x")
            frozen = ctrl.build_agenda(seg)
            cand = candidate(tmp_path / name, "good", scene=sc)
            cand.video_path = tmp_path / f"{name}_cand.mp4"; cand.video_path.write_bytes(b"x")
            ctrl.evaluate_candidate(frozen, seg, cand)
        a_calls = [c for c in ctrl.provider_log if c["phase"] == "A"]
        assert a_calls
        for c in a_calls:
            stem = c["stem"].split("_")[1]
            assert c["orig_video"].endswith(f"{stem}_orig.mp4")
            assert "cand" not in c["other_video"]                     # Phase A never sees a candidate video
            assert any(c["other_video"].endswith(f"{stem}_{r}.mp4") for r in ("ceiling", "floor_frozen", "floor_mismatch"))
        two_a = [c for c in a_calls if c["stem"] == "seg_two"]
        assert two_a and all("one_" not in (c["other_video"] or "") for c in two_a)
        b_calls = [c for c in ctrl.provider_log if c["phase"] == "B"]
        assert all(c["other_video"].endswith("cand.mp4") for c in b_calls)
        # floor grids are rendered too
        floor_grids = list((layout.segment_dir("seg_two") / "evidence").rglob("floor_frozen/*/*.jpg"))
        assert floor_grids


# ---------------------------------------------------------------------------
# 7. frozen-agenda reuse invalidation
# ---------------------------------------------------------------------------


class TestReuseInvalidation:
    def test_description_metadata_and_video_changes_invalidate(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert ctrl.load_frozen(seg.stem, seg) is not None
        seg.description = "a corrected description"
        assert ctrl.load_frozen(seg.stem, seg) is None
        seg = make_segment(tmp_path); seg.seg_meta = {**seg.seg_meta, "pnr_frame_relative": 31}
        assert ctrl.load_frozen(seg.stem, seg) is None
        seg = make_segment(tmp_path); seg.video_path = tmp_path / "orig.mp4"; seg.video_path.write_bytes(b"x")
        assert ctrl.load_frozen(seg.stem, seg) is None                 # text_only -> video is a capability change

    def test_observation_settings_change_the_version(self, manifests):
        base = AgenticConfig().evaluator_version(manifests)
        assert AgenticConfig(planner_fps=4.0).evaluator_version(manifests) != base
        assert AgenticConfig(verifier_frames=3).evaluator_version(manifests) != base
        assert AgenticConfig(seed=7).evaluator_version(manifests) != base


# ---------------------------------------------------------------------------
# 8. events overlapping the context window
# ---------------------------------------------------------------------------


class TestEventOverlap:
    def test_events_crossing_the_boundary_are_kept_and_clamped(self):
        facts = {"contact_detector": {"contact_events": [
            {"start_frame": 5, "end_frame": 15, "pair": "a__b"},     # crosses the left boundary
            {"start_frame": 0, "end_frame": 40, "pair": "a__b"},     # spans the whole window
            {"start_frame": 22, "end_frame": 25, "pair": "a__b"},    # entirely after
            {"start_frame": 12, "end_frame": 14, "pair": "a__b"},    # inside
        ]}}
        out = filter_facts_window(facts, 10, 20)["contact_detector"]["contact_events"]
        assert [(e["start_frame"], e["end_frame"]) for e in out] == [(0, 5), (0, 9), (2, 4)]
        assert out[0]["truncated_start"] and out[1]["truncated_start"] and out[1]["truncated_end"]
        assert "truncated_start" not in out[2]
