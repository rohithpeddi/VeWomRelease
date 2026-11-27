"""CheckContext: authoritative scored window, evidence context, one-to-one matching, scope filtering."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import evidence as ev
from evaluation.agentic.context import (
    build_check_context, check_instances, filter_facts_instances, filter_facts_window,
    match_instances_one_to_one, sample_count, scope_filter, window_pairs,
)
from evaluation.agentic.schema import (
    MATCH_AMBIGUOUS, MATCH_LABEL_LEVEL, MATCH_MATCHED, MATCH_NOT_PERFORMED, MATCH_UNMATCHED_GEN,
    MATCH_UNMATCHED_ORIG, RF, Check, Window,
)
from evaluation.scoring.alignment import build_alignment
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene

SEG = {"pnr_frame_relative": 30, "fps": 30.0}
ALIGN = {"comparison_mode": "future_only", "gen_start": 10, "gen_fps": 30.0, "exact": True}


@pytest.fixture
def align():
    # original: 120 frames (pnr at 30); generated: 10 context + 90 future frames at 30 fps
    return build_alignment(SEG, 120, 100, 30.0, ALIGN)


class TestWindows:
    def test_scored_window_is_authoritative_for_every_property(self, align):
        spec, context, clipped = window_pairs(align, Window(start_s=0.5, end_s=1.0))
        assert not clipped
        times = [spec.orig_time_s(o) for o, _ in spec.pairs]
        assert min(times) == pytest.approx(0.5) and max(times) == pytest.approx(1.0)
        # frame_bounds / window_start_gen / orig_compare_start describe the SAME window (finding 1)
        g0, g1 = spec.frame_bounds("gen")
        o0, o1 = spec.frame_bounds("orig")
        assert (g0, g1) == (spec.pairs[0][1], spec.pairs[-1][1] + 1)
        assert (o0, o1) == (spec.pairs[0][0], spec.pairs[-1][0] + 1)
        assert spec.window_start_gen == g0 and spec.orig_compare_start == o0
        # the base spec is untouched
        assert align.frame_bounds("gen") == (10, 100)

    def test_context_extends_into_copied_pre_pnr_frames(self, align):
        spec, context, _ = window_pairs(align, Window(start_s=0.0, end_s=0.5), 0.5, 0.2)
        ctimes = [align.orig_time_s(o) for o, _ in context]
        # finding 14: the lookback reaches into the copied context; the fixture carries 10 context
        # frames at 30 fps, so 0.5 s of lookback is capped at -0.333 s (the first generated frame)
        assert min(ctimes) == pytest.approx(-10 / 30)
        spec2, context2, _ = window_pairs(align, Window(start_s=0.0, end_s=0.5), 0.2, 0.0)
        assert min(align.orig_time_s(o) for o, _ in context2) == pytest.approx(-0.2)
        assert max(ctimes) == pytest.approx(0.7)
        stimes = [align.orig_time_s(o) for o, _ in spec.pairs]
        assert min(stimes) == pytest.approx(0.0)            # but nothing before the PNR is scored

    def test_clipping_and_open_end(self, align):
        spec, _, clipped = window_pairs(align, Window(start_s=-1.0, end_s=None))
        assert clipped and spec.pairs == list(align.pairs)
        spec, _, clipped = window_pairs(align, Window(start_s=2.0, end_s=10.0))
        assert clipped and spec.pairs and spec.pairs[-1] == align.pairs[-1]

    def test_full_and_seam(self, align):
        assert window_pairs(align, Window(full=True))[0].pairs == list(align.pairs)
        seam, _, _ = window_pairs(align, Window(seam=True))
        assert seam.pairs and all(abs(g - align.pnr_gen_frame) <= 1 for _, g in seam.pairs)

    def test_sample_count_uses_coarser_sampling(self, align):
        spec, _, _ = window_pairs(align, Window(start_s=0.0, end_s=1.0))
        assert sample_count(spec.pairs, 1, 1) == len(spec.pairs)
        assert sample_count(spec.pairs, 3, 1) == -(-len(spec.pairs) // 3)
        assert sample_count([], 1, 1) == 0


def _tracker(tracks):
    return {"tracks": {k: {"label": lbl, "trajectory": [{"frame": f, "bbox": b, "visible": True} for f, b in traj]}
                       for k, (lbl, traj) in tracks.items()}}


class TestOneToOneMatching:
    def test_matched(self):
        o = _tracker({"cup_1": ("cup", [(30, [0, 0, 10, 10]), (31, [1, 0, 11, 10])])})
        g = _tracker({"cup_7": ("cup", [(10, [0, 0, 10, 10]), (11, [1, 0, 11, 10])]),
                      "cup_8": ("cup", [(10, [50, 50, 60, 60]), (11, [50, 50, 60, 60])])})
        out = match_instances_one_to_one(o, g, ["cup_1"], [(30, 10), (31, 11)])
        assert out["cup_1"][0] == MATCH_MATCHED and out["cup_1"][1] == "cup_7"

    def test_two_originals_never_share_a_candidate(self):
        o = _tracker({"cup_1": ("cup", [(30, [0, 0, 10, 10])]), "cup_2": ("cup", [(30, [50, 50, 60, 60])])})
        g = _tracker({"cup_7": ("cup", [(10, [0, 0, 10, 10])]), "cup_8": ("cup", [(10, [52, 52, 62, 62])])})
        out = match_instances_one_to_one(o, g, ["cup_1", "cup_2"], [(30, 10)])
        assert out["cup_1"][1] == "cup_7" and out["cup_2"][1] == "cup_8"
        # only one candidate track for two originals: one must go unmatched
        g1 = _tracker({"cup_7": ("cup", [(10, [0, 0, 10, 10])])})
        out = match_instances_one_to_one(o, g1, ["cup_1", "cup_2"], [(30, 10)])
        assert sorted(v[0] for v in out.values()) == sorted([MATCH_MATCHED, MATCH_UNMATCHED_GEN])

    def test_unmatched_ambiguous_label_level(self):
        o = _tracker({"cup_1": ("cup", [(30, [0, 0, 10, 10])])})
        g = _tracker({"cup_7": ("cup", [(10, [50, 50, 60, 60])])})
        assert match_instances_one_to_one(o, g, ["cup_1"], [(30, 10)])["cup_1"][0] == MATCH_UNMATCHED_GEN
        assert match_instances_one_to_one(o, g, ["bowl_2"], [(30, 10)])["bowl_2"][0] == MATCH_UNMATCHED_ORIG
        assert match_instances_one_to_one(o, g, ["cup"], [(30, 10)])["cup"][0] == MATCH_LABEL_LEVEL
        g2 = _tracker({"cup_7": ("cup", [(10, [0, 0, 10, 10])]), "cup_8": ("cup", [(10, [0, 0, 10, 10])])})
        assert match_instances_one_to_one(o, g2, ["cup_1"], [(30, 10)])["cup_1"][0] == MATCH_AMBIGUOUS


class TestScopeFilter:
    def test_tracker_exact_ids_and_detector_labels(self):
        tracker = _tracker({"cup_1": ("cup", [(1, [0, 0, 1, 1])]), "cup_2": ("cup", [(1, [5, 5, 6, 6])]),
                            "plate_1": ("plate", [(1, [0, 0, 1, 1])])})
        out, level = scope_filter("object_tracker", tracker, {"cup_2"}, {"cup"})
        assert set(out["tracks"]) == {"cup_2"} and level == "instance"        # finding 2: cup_1 is gone
        det = {"frame_detections": {"1": [{"label": "cup"}, {"label": "plate"}, {"label": "cup"}]}}
        out, level = scope_filter("object_detector", det, {"cup_2"}, {"cup"})
        assert [d["label"] for d in out["frame_detections"]["1"]] == ["cup", "cup"] and level == "label"

    def test_pair_and_object_keyed_caches(self):
        rel = {"frame_relations": {"1": {"cup_0__table_0": "EC", "plate_0__table_0": "DC"}}}
        out, _ = scope_filter("spatial_relation", rel, set(), {"cup", "table"})
        assert set(out["frame_relations"]["1"]) == {"cup_0__table_0"}
        pt = {"object_tracks": {"cup_0": {}, "plate_0": {}}}
        out, _ = scope_filter("point_tracker", pt, set(), {"cup"})
        assert set(out["object_tracks"]) == {"cup_0"}
        depth = {"frame_depths": {"1": {"object_depths": {"cup_0": 1.0, "plate_0": 2.0}}}, "camera_poses": {"1": [0, 0]}}
        out, _ = scope_filter("depth_estimator", depth, set(), {"cup"})
        assert set(out["frame_depths"]["1"]["object_depths"]) == {"cup_0"} and out["camera_poses"]
        graph = {"frame_graphs": {"1": {"objects": ["cup", "plate"], "relations": [
            {"source": "cup", "target": "table"}, {"source": "plate", "target": "table"}]}}}
        out, _ = scope_filter("scene_graph_builder", graph, set(), {"cup", "table"})
        assert out["frame_graphs"]["1"]["relations"] == [{"source": "cup", "target": "table"}]
        assert scope_filter("clip_extractor", {"x": 1}, set(), {"cup"}) == ({"x": 1}, "global")


class TestFactFiltering:
    def test_window_filter_reindexes_frames_tracks_and_events(self):
        facts = {"object_detector": {"frame_detections": {"28": [{"label": "cup"}], "31": [{"label": "cup"}], "40": []}},
                 "object_tracker": _tracker({"cup_1": ("cup", [(28, [0, 0, 1, 1]), (31, [0, 0, 1, 1]), (45, [0, 0, 1, 1])])}),
                 "contact_detector": {"contact_events": [{"start_frame": 29, "end_frame": 32}, {"start_frame": 33, "end_frame": 35}]}}
        out = filter_facts_window(facts, 30, 40)
        assert set(out["object_detector"]["frame_detections"]) == {"1"}
        assert [p["frame"] for p in out["object_tracker"]["tracks"]["cup_1"]["trajectory"]] == [1]
        # events are re-indexed; the one crossing the left boundary is kept and clamped (review-2 finding 8)
        assert out["contact_detector"]["contact_events"] == [
            {"start_frame": 0, "end_frame": 2, "truncated_start": True}, {"start_frame": 3, "end_frame": 5}]
        assert facts["object_tracker"]["tracks"]["cup_1"]["trajectory"][0]["frame"] == 28          # input untouched

    def test_instance_filter_exact_ids(self):
        facts = {"object_tracker": _tracker({"cup_1": ("cup", [(1, [0, 0, 1, 1])]), "cup_2": ("cup", [(1, [0, 0, 1, 1])]),
                                             "bowl_2": ("bowl", [(1, [0, 0, 1, 1])])}),
                 "object_detector": {"frame_detections": {"1": [{"label": "cup"}, {"label": "bowl"}, {"label": "hand"}]}}}
        out = filter_facts_instances(facts, {"cup_1"}, {"cup"})
        assert set(out["object_tracker"]["tracks"]) == {"cup_1"}
        assert [d["label"] for d in out["object_detector"]["frame_detections"]["1"]] == ["cup"]
        assert filter_facts_instances(facts, set(), set()) is facts


class TestBuildCheckContext:
    def _scene(self, tmp_path):
        sc = Scene(tmp_path)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        return sc, orig, gen

    def test_slot_objects_join_scope_and_matching_runs(self, tmp_path):
        sc, orig, gen = self._scene(tmp_path)
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = Check(id="c", phenomenon="p", construct=RF, kind="skill", skill="object_permanence",
                      skill_mode="agreement", scope="instance", params={"object": "skateboard_1", "occluder": "person_3"},
                      window=Window(start_s=0.0, end_s=1.0), context_before_s=0.3, tools=["object_tracker"])
        assert check_instances(check) == ["skateboard_1", "person_3"]
        ctx = build_check_context(base, check)
        assert ctx.instance_allow == {"skateboard_1", "person_3"}
        assert ctx.match_outcome == MATCH_MATCHED and set(ctx.matched_gen) == {"skateboard_1", "person_3"}
        assert set(ctx.orig("object_tracker")["tracks"]) == {"skateboard_1", "person_3"}       # exact ids, orig side
        assert set(ctx.gen("object_tracker")["tracks"]) == {"skateboard_1", "person_3"}        # matched ids, gen side
        assert ctx.scope_level == "instance"
        assert ctx.orig_raw("object_tracker")["tracks"].keys() >= {"railing_0", "ground_0"}    # raw is untouched

    def test_matching_not_performed_without_trackers(self, tmp_path):
        sc, orig, gen = self._scene(tmp_path)
        (gen / "object_tracker.json").unlink()
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = Check(id="c", phenomenon="p", construct=RF, metric="instance_iou", axis="C", scope="instance",
                      objects=[["skateboard_1"]], window=Window(start_s=0.0, end_s=1.0), tools=["object_detector", "object_tracker"])
        ctx = build_check_context(base, check)
        assert ctx.match_outcome == MATCH_NOT_PERFORMED                                        # finding 3


class TestEvidenceRecords:
    def test_eid_format_and_frames(self):
        r = ev.record("orig", "contact_detector", ["person_3", "ground"], 0.634, "onset")
        assert r.eid == "orig:contact_detector:person_3__ground:t=0.63"
        fr = ev.frame_records("gen", [10, 25], 30.0, 10)
        assert fr[0].eid == "gen:frame:global:t=0.00" and fr[1].eid == "gen:frame:global:t=0.50"

    def test_global_cache_records(self):
        recs = ev.global_cache_records("gen", "pixel_metrics", {"lpips_future_mean": 0.2, "num_pairs": 10, "boundary": {"lpips_error": 0.1}})
        assert {r.eid for r in recs} >= {"gen:pixel_metrics:lpips_future_mean:t=all", "gen:pixel_metrics:boundary__lpips_error:t=all"}
        assert ev.global_cache_records("orig", "vbench", {})[0].value == "cache missing"

    def test_sample_pairs_even(self):
        pairs = [(i, i) for i in range(20)]
        picked = ev.sample_pairs(pairs, 4)
        assert picked[0] == (0, 0) and picked[-1] == (19, 19) and len(picked) == 4
