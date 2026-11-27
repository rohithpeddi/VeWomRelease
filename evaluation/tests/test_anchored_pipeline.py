"""Anchoring, compared-window skip, mismatch pairing, and Bradley–Terry —
the 2026-09 scoring redesign."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluation.scoring.alignment import build_alignment, series_start_row
from evaluation.scoring.anchors import (
    apply_anchors,
    anchor_score,
    compile_anchors,
    headline_jnd,
    load_anchors,
)

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

SEG = {"pnr_frame_relative": 30, "fps": 30.0}
ALIGN = {"comparison_mode": "future_only", "gen_start": 10, "gen_fps": 30.0,
         "exact": True}


# ---------------------------------------------------------------------------
# Compared-window skip
# ---------------------------------------------------------------------------


class TestWindowSkip:
    def test_default_window_unchanged(self):
        spec = build_alignment(SEG, 120, 100, 30.0, ALIGN)
        assert spec.window_skip_gen == 0
        assert spec.window_start_gen == 10
        assert spec.orig_compare_start == 30
        assert spec.pairs[0] == (30, 10)

    def test_skip_frames_moves_both_starts(self):
        spec = build_alignment(SEG, 120, 100, 30.0, ALIGN,
                               window_skip_gen_frames=20)
        assert spec.window_skip_gen == 20
        assert spec.window_start_gen == 30          # gen_start + 20
        assert spec.orig_compare_start == 50        # pnr + 20 (same fps)
        assert spec.pairs[0] == (50, 30)
        # PNR time base is unchanged: t=0 is still the PNR position.
        assert spec.gen_time_s(10) == 0.0
        assert spec.gen_time_s(30) == pytest.approx(20 / 30)

    def test_skip_seconds_converted_on_gen_clock(self):
        spec = build_alignment(SEG, 240, 100, 30.0,
                               {**ALIGN, "gen_fps": 15.0},
                               window_skip_s=1.0)
        assert spec.window_skip_gen == 15
        assert spec.window_start_gen == 25
        assert spec.orig_compare_start == 30 + 30   # 1 s at 30 fps

    def test_skip_beyond_clip_gives_no_pairs(self):
        spec = build_alignment(SEG, 120, 100, 30.0, ALIGN,
                               window_skip_gen_frames=500)
        assert spec.pairs == []

    def test_series_start_row_follows_window(self):
        spec = build_alignment(SEG, 120, 100, 30.0, ALIGN,
                               window_skip_gen_frames=20)
        assert series_start_row(spec, "orig", 2) == 25
        assert series_start_row(spec, "gen", 2) == 15

    def test_full_video_skip_starts_after_pnr(self):
        spec = build_alignment(SEG, 120, 120, 30.0,
                               {"comparison_mode": "full_video",
                                "gen_start": 0, "gen_fps": 30.0},
                               window_skip_gen_frames=10)
        assert spec.window_start_gen == 40
        assert spec.orig_compare_start == 40
        assert series_start_row(spec, "orig", 1) == 40


# ---------------------------------------------------------------------------
# Anchoring maths
# ---------------------------------------------------------------------------


def _anchors(stems, ceiling=0.9, floor=0.3, metric="D/ade_2d"):
    return {
        "anchor_schema_version": 1,
        "stems": {s: {"ceiling": {metric: ceiling}, "floor": {metric: floor}}
                  for s in stems},
        "global": {"ceiling": {metric: ceiling}, "floor": {metric: floor}},
    }


class TestAnchorScore:
    def test_affine_map(self):
        assert anchor_score(0.9, 0.3, 0.9, 0.02) == pytest.approx(1.0)
        assert anchor_score(0.3, 0.3, 0.9, 0.02) == pytest.approx(0.0)
        assert anchor_score(0.6, 0.3, 0.9, 0.02) == pytest.approx(0.5)

    def test_clipped(self):
        assert anchor_score(0.95, 0.3, 0.9, 0.02) == 1.0
        assert anchor_score(0.1, 0.3, 0.9, 0.02) == 0.0

    def test_uninformative_span(self):
        assert anchor_score(0.5, 0.49, 0.5, 0.02) is None


class TestApplyAnchors:
    WEIGHTS = {"D": {"ade_2d": 0.7, "fde_2d": 0.3}}

    def test_rewrites_scores_and_keeps_raw(self):
        axes = {"D": {"ade_2d": {"score": 0.6}, "fde_2d": {"score": 0.4}}}
        anch = _anchors(["s1"])
        anch["stems"]["s1"]["ceiling"]["D/fde_2d"] = 0.8
        anch["stems"]["s1"]["floor"]["D/fde_2d"] = 0.4
        info = apply_anchors(axes, "s1", anch, self.WEIGHTS)
        assert axes["D"]["ade_2d"]["score"] == pytest.approx(0.5)
        assert axes["D"]["ade_2d"]["raw_score"] == pytest.approx(0.6)
        assert axes["D"]["ade_2d"]["anchor_source"] == "stem"
        assert axes["D"]["fde_2d"]["score"] == pytest.approx(0.0)
        assert info["applied"] and info["metrics_anchored_from_stem"] == 2
        assert info["anchor_coverage"] == 1.0
        # JND: ceiling shortfall in anchored units, weighted like the axis:
        # ade (1-0.9)/0.6 = 0.1667 @0.7, fde (1-0.8)/0.4 = 0.5 @0.3
        assert info["axis_jnd"]["D"] == pytest.approx(0.7 * 0.1667 + 0.3 * 0.5, abs=1e-3)

    def test_global_fallback_and_missing(self):
        axes = {"D": {"ade_2d": {"score": 0.6}, "fde_2d": {"score": 0.4}}}
        anch = _anchors(["other"])            # s1 has no own anchors
        info = apply_anchors(axes, "s1", anch, self.WEIGHTS)
        assert axes["D"]["ade_2d"]["anchor_source"] == "global"
        assert axes["D"]["ade_2d"]["score"] == pytest.approx(0.5)
        # no anchors for fde_2d: raw retained only as a diagnostic
        assert axes["D"]["fde_2d"]["anchor_source"] == "missing"
        assert axes["D"]["fde_2d"]["score"] is None
        assert axes["D"]["fde_2d"]["raw_score"] == pytest.approx(0.4)
        assert info["metrics_anchored_from_global"] == 1
        assert info["metrics_unanchored"] == 1

    def test_fallback_none_excludes_uncalibrated_score(self):
        axes = {"D": {"ade_2d": {"score": 0.6}}}
        anch = _anchors(["other"])
        apply_anchors(axes, "s1", anch, self.WEIGHTS, {"fallback": "none"})
        assert axes["D"]["ade_2d"]["anchor_source"] == "missing"
        assert axes["D"]["ade_2d"]["score"] is None
        assert axes["D"]["ade_2d"]["raw_score"] == 0.6

    def test_uninformative_metric_dropped(self):
        axes = {"D": {"ade_2d": {"score": 0.6}}}
        anch = _anchors(["s1"], ceiling=0.61, floor=0.60)
        info = apply_anchors(axes, "s1", anch, self.WEIGHTS)
        assert axes["D"]["ade_2d"]["score"] is None
        assert "uninformative" in axes["D"]["ade_2d"]["anchor_reason"]
        assert info["dropped_uninformative"] == ["D/ade_2d"]

    def test_min_jnd_floor(self):
        axes = {"D": {"ade_2d": {"score": 0.6}}}
        anch = _anchors(["s1"], ceiling=1.0, floor=0.0)   # zero noise
        info = apply_anchors(axes, "s1", anch, self.WEIGHTS, {"min_jnd": 0.03})
        assert info["axis_jnd"]["D"] == pytest.approx(0.03)

    def test_headline_jnd_weighted(self):
        hj = headline_jnd({"B": 0.02, "C": 0.04, "A": 0.01},
                          {"fidelity": {"B": 0.5, "C": 0.5},
                           "plausibility": {"A": 1.0, "G": 0.5}},
                          {"fidelity": 0.5, "plausibility": 0.5})
        assert hj["fidelity"] == pytest.approx(0.03)
        assert hj["plausibility"] == pytest.approx(0.01)
        assert hj["composite"] == pytest.approx(0.02)


class TestCompileAnchors:
    @staticmethod
    def _report(setting, stems_scores):
        return {"setting": setting, "videos": [
            {"stem": s, "axes": {"D": {"ade_2d": {"score": v}}}}
            for s, v in stems_scores.items()
        ]}

    def test_floor_is_min_over_roles_and_global_median(self, tmp_path):
        anch = compile_anchors({
            "ceiling": [self._report("c", {"s1": 0.9, "s2": 0.8})],
            "floor_frozen": [self._report("f", {"s1": 0.5, "s2": 0.2})],
            "floor_mismatch": [self._report("m", {"s1": 0.3})],
        }, dataset="oops")
        assert anch["stems"]["s1"]["floor"]["D/ade_2d"] == 0.3
        assert anch["stems"]["s2"]["floor"]["D/ade_2d"] == 0.2
        assert anch["global"]["ceiling"]["D/ade_2d"] == pytest.approx(0.85)
        assert anch["global"]["floor"]["D/ade_2d"] == pytest.approx(0.25)
        p = tmp_path / "a.json"
        p.write_text(json.dumps(anch), encoding="utf-8")
        assert load_anchors(p)["num_stems"] == 2

    def test_requires_ceiling_and_floor(self):
        with pytest.raises(ValueError):
            compile_anchors({"ceiling": [self._report("c", {"s1": 0.9})]})
        with pytest.raises(ValueError):
            compile_anchors({"floor_frozen": [self._report("f", {"s1": 0.1})]})

    def test_anchor_cells_use_raw_scores(self):
        rep = {"setting": "c", "videos": [{"stem": "s1", "axes": {
            "D": {"ade_2d": {"score": 0.5, "raw_score": 0.9}}}}]}
        anch = compile_anchors({"ceiling": [rep],
                                "floor_frozen": [self._report("f", {"s1": 0.1})]})
        assert anch["stems"]["s1"]["ceiling"]["D/ade_2d"] == 0.9


# ---------------------------------------------------------------------------
# score_video_pair with anchors (end to end on synthetic caches)
# ---------------------------------------------------------------------------


def _wrapper(tool, data):
    return json.dumps({"tool_name": tool, "video_id": "t", "data": data,
                       "metadata": {"frame_interval": 1, "width": 64,
                                    "height": 64}})


def _make_ctx(tmp_path, orig_tools, gen_tools, align_meta, seg_meta, **kw):
    from evaluation.scoring.context import build_context

    orig_dir = tmp_path / "orig"
    gen_dir = tmp_path / "gen"
    orig_dir.mkdir()
    gen_dir.mkdir()
    for tool, data in orig_tools.items():
        (orig_dir / f"{tool}.json").write_text(_wrapper(tool, data), encoding="utf-8")
    for tool, data in gen_tools.items():
        (gen_dir / f"{tool}.json").write_text(_wrapper(tool, data), encoding="utf-8")
    (gen_dir / "alignment.json").write_text(json.dumps(align_meta), encoding="utf-8")
    return build_context(stem="s1", orig_dir=orig_dir, gen_dir=gen_dir,
                         seg_meta=seg_meta, gen_fps=30.0, **kw)


def _events(times, fps=30.0, pair=("cup", "table")):
    return [{"pair": list(pair), "start_frame": int(t * fps),
             "end_frame": int(t * fps) + 2} for t in times]


class TestScorePairWithAnchors:
    def test_anchored_report_carries_raw_and_jnd(self, tmp_path):
        from evaluation.scoring.aggregate import load_weights, score_video_pair

        n = {"num_frames": 120}
        ctx = _make_ctx(
            tmp_path,
            {"contact_detector": {"contact_events": _events([1.5, 2.0]), **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"contact_detector": {"contact_events": _events([1.5, 2.4]), **n},
             "object_detector": {"frame_detections": {}, **n}},
            {**ALIGN, "gen_start": 30}, SEG,
        )
        base = load_weights(None)
        raw = score_video_pair(ctx, base)
        raw_ev = raw["axes"]["E"]["contact_event_score"]["score"]
        assert raw_ev is not None
        anch = {"anchor_schema_version": 1,
                "stems": {"s1": {"ceiling": {"E/contact_event_score": 0.95},
                                 "floor": {"E/contact_event_score": 0.05}}},
                "global": {"ceiling": {}, "floor": {}}}
        rep = score_video_pair(ctx, base, anchors=anch)
        entry = rep["axes"]["E"]["contact_event_score"]
        assert entry["raw_score"] == pytest.approx(raw_ev)
        assert entry["score"] == pytest.approx((raw_ev - 0.05) / 0.9)
        assert rep["anchoring"]["applied"]
        assert rep["anchoring"]["axis_jnd"]["E"] is not None
        assert "composite" in rep["anchoring"]["headline_jnd"]
        assert rep["alignment"]["window_skip_gen"] == 0

    def test_window_skip_recorded_and_applied(self, tmp_path):
        from evaluation.scoring.aggregate import load_weights, score_video_pair

        n = {"num_frames": 120}
        ctx = _make_ctx(
            tmp_path,
            {"contact_detector": {"contact_events": _events([1.5, 2.5]), **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"contact_detector": {"contact_events": _events([1.5, 2.5]), **n},
             "object_detector": {"frame_detections": {}, **n}},
            {**ALIGN, "gen_start": 30}, SEG,
            window_skip_gen_frames=45,   # 1.5 s: drops the first event
        )
        rep = score_video_pair(ctx, load_weights(None))
        assert rep["alignment"]["window_skip_gen"] == 45
        assert rep["alignment"]["window_start_gen"] == 75
        assert rep["alignment"]["window_start_orig"] == 75
        ev = rep["axes"]["E"]["contact_event_score"]
        # only the 2.5 s event lies inside the window on both sides
        assert ev["score"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# run_scoring helpers
# ---------------------------------------------------------------------------


class TestMismatchPairs:
    def test_partners_cross_cluster_and_never_self(self):
        from evaluation.run_scoring import mismatch_pairs

        pairs = [
            ("vid_1_seg0_aaaaaaaa_original", "vid_1_seg0_aaaaaaaa_gen_1"),
            ("vid_1_seg1_bbbbbbbb_original", "vid_1_seg1_bbbbbbbb_gen_1"),
            ("vid_2_seg0_cccccccc_original", "vid_2_seg0_cccccccc_gen_1"),
            ("vid_3_seg0_dddddddd_original", "vid_3_seg0_dddddddd_gen_1"),
        ]
        out = mismatch_pairs(pairs, shift=1)
        assert len(out) == 4
        for orig, gen in out:
            assert orig.replace("_original", "") != gen.replace("_gen_1", "")
            assert orig.split("_seg")[0] != gen.split("_seg")[0]

    def test_single_cluster_yields_nothing(self):
        from evaluation.run_scoring import mismatch_pairs

        pairs = [("vid_1_seg0_aaaaaaaa_original", "vid_1_seg0_aaaaaaaa_gen_1"),
                 ("vid_1_seg1_bbbbbbbb_original", "vid_1_seg1_bbbbbbbb_gen_1")]
        assert mismatch_pairs(pairs) == []


class TestCompatKey:
    @staticmethod
    def _rep(**over):
        base = {"scorer_schema_version": "3.0", "comparison_mode": "future_only",
                "generation_protocol": {"samples_per_stem": 1},
                "provenance": {"weights_sha256": "w", "anchors_sha256": None},
                "window": {"skip_gen_frames": 0, "skip_s": 0.0}}
        base.update(over)
        return base

    def test_anchored_vs_unanchored_rejected(self):
        from evaluation.run_setting_comparison import check_report_compat

        anchored = self._rep(provenance={"weights_sha256": "w",
                                         "anchors_sha256": "abc"})
        with pytest.raises(SystemExit, match="anchors"):
            check_report_compat([self._rep(), anchored])

    def test_window_mismatch_rejected(self):
        from evaluation.run_setting_comparison import check_report_compat

        with pytest.raises(SystemExit, match="window_skip"):
            check_report_compat([self._rep(),
                                 self._rep(window={"skip_gen_frames": 81,
                                                   "skip_s": 0.0})])

    def test_legacy_reports_without_window_still_compare(self):
        from evaluation.run_setting_comparison import check_report_compat

        old = {"scorer_schema_version": "3.0", "comparison_mode": "future_only",
               "generation_protocol": {"samples_per_stem": 1},
               "provenance": {"weights_sha256": "w"}}
        check_report_compat([old, dict(old)])


# ---------------------------------------------------------------------------
# Bradley–Terry driver
# ---------------------------------------------------------------------------


class TestBradleyTerry:
    def test_recovers_ordering(self):
        from scripts.run_pairwise_bt import bradley_terry

        rng = np.random.default_rng(0)
        true = np.array([1.0, 0.0, -1.0])
        judg = []
        for _ in range(400):
            i, j = rng.choice(3, 2, replace=False)
            p = 1 / (1 + np.exp(true[j] - true[i]))
            judg.append((int(i), int(j), 1.0 if rng.random() < p else 0.0))
        theta = bradley_terry(3, judg)
        assert theta[0] > theta[1] > theta[2]
        assert abs(np.mean(theta)) < 1e-6

    def test_all_ties_flat(self):
        from scripts.run_pairwise_bt import bradley_terry

        theta = bradley_terry(3, [(0, 1, 0.5), (1, 2, 0.5), (0, 2, 0.5)] * 20)
        assert np.allclose(theta, 0.0, atol=1e-6)

    def test_collect_judgments_uses_jnd(self):
        from scripts.run_pairwise_bt import collect_judgments

        cells = [
            {"s1": {"values": {"axis/D": 0.50}, "jnd": {"axis/D": 0.05}},
             "s2": {"values": {"axis/D": 0.50}, "jnd": {}}},
            {"s1": {"values": {"axis/D": 0.53}, "jnd": {"axis/D": 0.05}},
             "s2": {"values": {"axis/D": 0.70}, "jnd": {}}},
        ]
        judg, clusters, tally = collect_judgments(cells, "axis/D", ["s1", "s2"], 0.0)
        assert (tally["wins"], tally["ties"], tally["segments"]) == (1, 1, 2)
        assert tally["jnd_used_median"] == pytest.approx(0.025)
        assert judg[0][2] == 0.5          # within JND → tie
        assert judg[1][2] == 0.0          # cell 1 beats cell 0
        assert clusters == ["s1", "s2"]

    def test_jnd_cap_limits_the_anchoring_threshold(self):
        """The anchoring JND is an upper bound dominated by each metric's
        systematic offset; uncapped it makes everything a tie."""
        from scripts.run_pairwise_bt import collect_judgments

        cells = [
            {"s1": {"values": {"axis/D": 0.50}, "jnd": {"axis/D": 0.60}}},
            {"s1": {"values": {"axis/D": 0.62}, "jnd": {"axis/D": 0.60}}},
        ]
        _, _, uncapped = collect_judgments(cells, "axis/D", ["s1"], 0.0)
        assert uncapped["ties"] == 1 and uncapped["wins"] == 0
        judg, _, capped = collect_judgments(cells, "axis/D", ["s1"], 0.0,
                                            jnd_cap=0.05)
        assert capped["ties"] == 0 and capped["wins"] == 1
        assert capped["jnd_used_median"] == pytest.approx(0.05)
        assert judg[0][2] == 0.0        # cell 1 wins

    def test_jnd_floor_beats_cap(self):
        from scripts.run_pairwise_bt import collect_judgments

        cells = [
            {"s1": {"values": {"axis/D": 0.50}, "jnd": {}}},
            {"s1": {"values": {"axis/D": 0.53}, "jnd": {}}},
        ]
        _, _, t = collect_judgments(cells, "axis/D", ["s1"], 0.10, jnd_cap=0.02)
        assert t["jnd_used_median"] == pytest.approx(0.10)
        assert t["ties"] == 1

    def test_cli_end_to_end(self, tmp_path):
        from scripts.run_pairwise_bt import main

        def rep(setting, val):
            return {"setting": setting, "scorer_schema_version": "3.0",
                    "comparison_mode": "future_only",
                    "generation_protocol": {"samples_per_stem": 1},
                    "provenance": {"weights_sha256": "w", "anchors_sha256": "a"},
                    "anchors_file": "a.json",
                    "window": {"skip_gen_frames": 0, "skip_s": 0.0},
                    "videos": [
                        {"stem": f"v{k}_seg0", "axis_scores": {"D": val + 0.01 * k},
                         "headlines": {"composite": val},
                         "anchoring": {"axis_jnd": {"D": 0.005},
                                       "headline_jnd": {"composite": 0.005}}}
                        for k in range(6)
                    ]}
        pa, pb = tmp_path / "a.json", tmp_path / "b.json"
        pa.write_text(json.dumps(rep("a", 0.4)), encoding="utf-8")
        pb.write_text(json.dumps(rep("b", 0.6)), encoding="utf-8")
        out = tmp_path / "bt.json"
        assert main(["--scores", str(pa), str(pb), "--output", str(out),
                     "--bootstrap", "20"]) == 0
        res = json.loads(out.read_text(encoding="utf-8"))
        assert res["series"]["axis/D"]["ranking"] == ["b", "a"]
        assert res["series"]["axis/D"]["tie_fraction"] == 0.0
        assert res["series"]["axis/D"]["win_prob"]["b"]["a"] > 0.5
