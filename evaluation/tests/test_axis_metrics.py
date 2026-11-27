"""Tests for the new anticipation metrics (axes C/D/E/J/L, horizons)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.scoring.alignment import build_alignment
from evaluation.scoring.axes_ghi import compute_axis_h
from evaluation.scoring.axis_c_entity import match_instances
from evaluation.scoring.axis_d_dynamics import _trajectory_errors
from evaluation.scoring.axis_e_relational import _lcs_ratio, _rle
from evaluation.scoring import (
    axis_b_semantic,
    axis_e_relational,
    axis_j_pixel,
    axis_l_consistency,
)
from evaluation.scoring.context import build_context
from evaluation.scoring.horizons import horizon_panel
from evaluation.scoring.skill_sweeper import CheckResult


def _wrapper(tool: str, data: dict) -> str:
    return json.dumps({"tool_name": tool, "video_id": "t", "data": data,
                       "metadata": {"frame_interval": 1}})


def _make_pair(tmp_path: Path, orig_tools: dict, gen_tools: dict,
               align_meta: dict, seg_meta: dict):
    orig_dir = tmp_path / "orig"
    gen_dir = tmp_path / "gen"
    orig_dir.mkdir()
    gen_dir.mkdir()
    for tool, data in orig_tools.items():
        (orig_dir / f"{tool}.json").write_text(_wrapper(tool, data),
                                               encoding="utf-8")
    for tool, data in gen_tools.items():
        (gen_dir / f"{tool}.json").write_text(_wrapper(tool, data),
                                              encoding="utf-8")
    (gen_dir / "alignment.json").write_text(json.dumps(align_meta),
                                            encoding="utf-8")
    return build_context(
        stem="t", orig_dir=orig_dir, gen_dir=gen_dir,
        seg_meta=seg_meta, gen_fps=30.0,
    )


SEG = {"pnr_frame_relative": 30, "fps": 30.0}
ALIGN = {"comparison_mode": "future_only", "gen_start": 0, "gen_fps": 30.0,
         "exact": True}


class TestContactMetrics:
    def _ctx(self, tmp_path, orig_events, gen_events):
        n = {"num_frames": 120}
        return _make_pair(
            tmp_path,
            {"contact_detector": {"contact_events": orig_events, **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"contact_detector": {"contact_events": gen_events, **n},
             "object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )

    def test_precision_recall_f1(self, tmp_path):
        # Original: 2 post-PNR events. Generated: 1 matching + 1 hallucinated.
        orig = [
            {"pair": ["cup", "table"], "start_frame": 30, "end_frame": 60},
            {"pair": ["ball", "floor"], "start_frame": 45, "end_frame": 75},
        ]
        gen = [
            {"pair": ["cup", "table"], "start_frame": 0, "end_frame": 30},
            {"pair": ["cup", "hand"], "start_frame": 10, "end_frame": 20},
        ]
        m = axis_e_relational.compute(self._ctx(tmp_path, orig, gen))
        assert m["contact_event_score"]["event_recall"] == 0.5
        assert m["contact_precision"]["score"] == 0.5
        assert m["contact_f1"]["score"] == 0.5
        # Matched interval IoU is 1, but one FP and one FN reduce the score.
        assert m["contact_duration_iou"]["score"] == pytest.approx(0.5)
        assert m["contact_duration_iou"]["matched_mean_iou"] == pytest.approx(1.0)

    def test_hallucinated_only(self, tmp_path):
        gen = [{"pair": ["cup", "hand"], "start_frame": 5, "end_frame": 9}]
        m = axis_e_relational.compute(self._ctx(tmp_path, [], gen))
        assert m["contact_event_score"]["score"] is None
        assert m["contact_precision"]["score"] == 0.0


class TestEventOrder:
    def test_lcs_and_rle(self):
        assert _rle(["a", "a", "b", "b", "a"]) == ["a", "b", "a"]
        assert _lcs_ratio(["a", "b", "c"], ["a", "b", "c"]) == 1.0
        assert _lcs_ratio(["a", "b"], ["b", "a"]) == pytest.approx(0.5)
        assert _lcs_ratio([], []) == 1.0

    def test_swapped_transitions_score_lower(self, tmp_path):
        n = {"num_frames": 120}
        frames_orig = {}
        frames_gen = {}
        # Original: DC → EC → PO after the PNR; generated: PO → EC → DC.
        seq_o = ["DC"] * 10 + ["EC"] * 10 + ["PO"] * 10
        seq_g = ["PO"] * 10 + ["EC"] * 10 + ["DC"] * 10
        for i in range(30):
            frames_orig[str(30 + i)] = {"cup|table": seq_o[i]}
            frames_gen[str(i)] = {"cup|table": seq_g[i]}
        ctx = _make_pair(
            tmp_path,
            {"spatial_relation": {"frame_relations": frames_orig, **n},
             "object_detector": {"frame_detections": {}, **n},
             "clip_extractor": {"num_frames": 120}},
            {"spatial_relation": {"frame_relations": frames_gen, **n},
             "object_detector": {"frame_detections": {}, **n},
             "clip_extractor": {"num_frames": 60}},
            ALIGN, SEG,
        )
        m = axis_e_relational.compute(ctx)
        score = m["event_order_score"]["score"]
        assert score is not None and score < 0.5


class TestInstanceMatching:
    def test_two_instances_matched_correctly(self):
        orig = [
            {"label": "cup", "bbox_2d": [0, 0, 10, 10]},
            {"label": "cup", "bbox_2d": [100, 100, 110, 110]},
        ]
        gen = [
            {"label": "cup", "bbox_2d": [101, 101, 111, 111]},
            {"label": "cup", "bbox_2d": [1, 1, 11, 11]},
        ]
        matches, um_o, um_g = match_instances(orig, gen, min_iou=0.1)
        assert len(matches) == 2
        pairs = {(i, j) for i, j, _ in matches}
        assert pairs == {(0, 1), (1, 0)}
        assert not um_o and not um_g

    def test_unmatched_reported(self):
        orig = [{"label": "cup", "bbox_2d": [0, 0, 10, 10]}]
        gen = [
            {"label": "cup", "bbox_2d": [500, 500, 510, 510]},  # far away
            {"label": "dog", "bbox_2d": [0, 0, 10, 10]},
        ]
        matches, um_o, um_g = match_instances(orig, gen, min_iou=0.1)
        assert not matches
        assert um_o == [0]
        assert set(um_g) == {0, 1}

    def test_center_matching_without_overlap(self):
        orig = [{"label": "cup", "bbox_2d": [0, 0, 10, 10]}]
        gen = [{"label": "cup", "bbox_2d": [50, 50, 60, 60]}]
        matches, _, _ = match_instances(
            orig, gen, min_iou=None, image_diag=1000.0,
        )
        assert len(matches) == 1


class TestTrajectoryErrors:
    def test_known_drift(self, tmp_path):
        # Generated centroid drifts linearly by 1 px/frame vs the original;
        # shape-relative error at step t is t px.
        T = 11
        orig_tracks = np.zeros((T, 1, 2))
        gen_tracks = np.zeros((T, 1, 2))
        for t in range(T):
            orig_tracks[t, 0] = [t * 2.0, 0.0]
            gen_tracks[t, 0] = [t * 3.0, 0.0]  # +1 px/frame drift
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, "num_frames": T}},
            {"object_detector": {"frame_detections": {}, "num_frames": T}},
            {"comparison_mode": "future_only", "gen_start": 0,
             "gen_fps": 30.0, "exact": True},
            {"pnr_frame_relative": 0, "fps": 30.0},
        )
        wrapped_o = {"object_tracks": {
            "cup": {"tracks": orig_tracks.tolist(),
                    "visibility": np.ones((T, 1)).tolist()}}}
        wrapped_g = {"object_tracks": {
            "cup": {"tracks": gen_tracks.tolist(),
                    "visibility": np.ones((T, 1)).tolist()}}}
        o_rows = np.arange(T)
        g_rows = np.arange(T)
        out = _trajectory_errors(ctx, wrapped_o, wrapped_g, o_rows, g_rows,
                                 image_diag=100.0)
        # errors are 0,1,...,10 px over diag 100 → ADE 0.05, FDE 0.10
        assert out["ade_2d"]["ade_frac_of_diag"] == pytest.approx(0.05)
        assert out["fde_2d"]["fde_frac_of_diag"] == pytest.approx(0.10)


class TestHorizonPanel:
    def test_means_and_auc(self):
        times = np.linspace(0.0, 4.0, 41)  # 0..4 s
        series = np.ones_like(times)
        series[times > 1.0] = 0.0  # perfect for 1 s, then diverges
        panel = horizon_panel(series, times)
        assert panel["horizons"]["0.5s"]["mean"] == 1.0
        assert panel["horizons"]["1s"]["mean"] == 1.0
        assert panel["horizons"]["4s"]["mean"] < 0.5
        assert 0.2 < panel["auc"] < 0.35  # ≈ 1/4 of the window

    def test_pre_pnr_excluded(self):
        times = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        series = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
        panel = horizon_panel(series, times)
        assert panel["horizons"]["full"]["mean"] == 1.0


class TestAxisJ:
    def test_scores_from_fixture(self, tmp_path):
        data = {
            "num_pairs": 8,
            "comparison_mode": "future_only",
            "lpips_future_mean": 0.30,
            "ssim_future_mean": 0.70,
            "tlp": {"orig_mean_step_lpips": 0.10,
                    "gen_mean_step_lpips": 0.20, "abs_diff": 0.10,
                    "num_steps": 7},
            "boundary": {"lpips_c_to_gt": 0.15, "lpips_c_to_gen": 0.35,
                         "lpips_error": 0.20, "change_c_to_gt": 0.02,
                         "change_c_to_gen": 0.03, "change_error": 0.01},
        }
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, "num_frames": 10}},
            {"pixel_metrics": data,
             "object_detector": {"frame_detections": {}, "num_frames": 10}},
            ALIGN, SEG,
        )
        m = axis_j_pixel.compute(ctx)
        assert m["lpips_future"]["score"] == pytest.approx(0.70)
        assert m["ssim_future"]["score"] == pytest.approx(0.70)
        assert m["tlp_ratio"]["score"] == pytest.approx(0.5)
        assert m["boundary_lpips"]["score"] == pytest.approx(np.exp(-1.0))

    def test_all_none_without_cache(self, tmp_path):
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, "num_frames": 10}},
            {"object_detector": {"frame_detections": {}, "num_frames": 10}},
            ALIGN, SEG,
        )
        m = axis_j_pixel.compute(ctx)
        assert all(entry["score"] is None for entry in m.values())


class TestActionKeywordOverlap:
    def _ctx(self, tmp_path, orig_kw, gen_kw):
        n = {"num_frames": 60}
        return _make_pair(
            tmp_path,
            {"video_captioner": {"caption": "a", "action_keywords": orig_kw},
             "object_detector": {"frame_detections": {}, **n}},
            {"video_captioner": {"caption": "b", "action_keywords": gen_kw},
             "object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )

    def test_one_sided_keywords_return_none(self, tmp_path):
        # A missing captioner output on one side must drop the metric,
        # not hand every variant a hard 0.
        m = axis_b_semantic.compute(self._ctx(tmp_path, ["pour"], []))
        assert m["action_keyword_overlap"]["score"] is None

    def test_two_sided_keywords_score_jaccard(self, tmp_path):
        m = axis_b_semantic.compute(
            self._ctx(tmp_path, ["pour", "spill"], ["pour", "grab"])
        )
        assert m["action_keyword_overlap"]["score"] is None
        assert m["action_keyword_overlap"]["whole_clip_score"] == pytest.approx(1 / 3)


class TestContactDurationIouWidening:
    def test_single_frame_events_at_same_time_score_one(self, tmp_path):
        # Instantaneous detector events (end == start) used to yield a
        # constant IoU of 0; frame-period widening makes a same-time
        # match score 1.
        n = {"num_frames": 120}
        orig = [{"pair": ["cup", "table"], "start_frame": 45, "end_frame": 45}]
        gen = [{"pair": ["cup", "table"], "start_frame": 15, "end_frame": 15}]
        ctx = _make_pair(
            tmp_path,
            {"contact_detector": {"contact_events": orig, **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"contact_detector": {"contact_events": gen, **n},
             "object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        m = axis_e_relational.compute(ctx)
        assert m["contact_duration_iou"]["score"] == pytest.approx(1.0)


class TestDegeneratePairRejection:
    """cup_0 vs cup_1 collapses to cup|cup — must be skipped, not scored."""

    def test_self_pair_contacts_are_skipped(self, tmp_path):
        n = {"num_frames": 120}
        orig = [
            {"pair": ["cup_0", "cup_1"], "start_frame": 40, "end_frame": 50},
            {"pair": ["cup", "table"], "start_frame": 45, "end_frame": 60},
        ]
        gen = [
            {"pair": ["cup_2", "cup_3"], "start_frame": 10, "end_frame": 20},
            {"pair": ["cup", "table"], "start_frame": 15, "end_frame": 30},
        ]
        ctx = _make_pair(
            tmp_path,
            {"contact_detector": {"contact_events": orig, **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"contact_detector": {"contact_events": gen, **n},
             "object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        m = axis_e_relational.compute(ctx)
        # Only the genuine cup-table pair on each side survives.
        assert m["contact_event_score"]["num_orig_events"] == 1
        assert m["contact_event_score"]["num_gen_events"] == 1
        assert m["contact_event_score"]["event_recall"] == 1.0

    def test_degenerate_relation_keys_dropped(self, tmp_path):
        n = {"num_frames": 120}
        frames_o = {str(30 + i): {"cup_0__cup_1": "DC"} for i in range(30)}
        frames_g = {str(i): {"cup_0__cup_1": "DC"} for i in range(30)}
        ctx = _make_pair(
            tmp_path,
            {"spatial_relation": {"frame_relations": frames_o, **n},
             "object_detector": {"frame_detections": {}, **n}},
            {"spatial_relation": {"frame_relations": frames_g, **n},
             "object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        m = axis_e_relational.compute(ctx)
        # The only pair key is degenerate → no scorable relation pairs.
        assert m["rcc8_frame_agreement"]["score"] is None
        assert m["event_order_score"]["score"] is None


class TestCngStaticEscape:
    def _pass_check(self):
        return CheckResult(
            check_id="rcc8:t", skill="rcc8_consistency", parameters={},
            execution_status="success", physics_verdict="consistent",
            confidence=1.0,
        )

    def test_static_generation_drops_internal_axis(self):
        # No RCC-8 transitions in the generated video → the legality
        # term is None AND the composition-consistency ceiling must not
        # stand in for the internal axis (static-video bonus).
        static_rel = {"spatial_relation": {"frame_relations": {
            str(i): {"cup|table": "EC"} for i in range(30)
        }}}
        m = compute_axis_h(static_rel, static_rel,
                           {"rcc8:t": self._pass_check()})
        assert m["cng_transition_legality"]["score"] is None
        assert m["rcc8_composition_consistency"]["score"] is None

    def test_dynamic_generation_keeps_both_terms(self):
        moving = {"spatial_relation": {"frame_relations": {
            **{str(i): {"cup|table": "DC"} for i in range(10)},
            **{str(10 + i): {"cup|table": "EC"} for i in range(10)},
        }}}
        m = compute_axis_h(moving, moving, {"rcc8:t": self._pass_check()})
        assert m["cng_transition_legality"]["score"] == pytest.approx(1.0)
        assert m["rcc8_composition_consistency"]["score"] == pytest.approx(1.0)


class TestAxisLConsistency:
    """Long-range self-consistency (drift matched against the original)."""

    def _ctx_with_clip(self, tmp_path, orig_feats, gen_feats):
        n_o = {"num_frames": orig_feats.shape[0]}
        n_g = {"num_frames": gen_feats.shape[0]}
        ctx = _make_pair(
            tmp_path,
            {"clip_extractor": {**n_o},
             "object_detector": {"frame_detections": {}, **n_o}},
            {"clip_extractor": {**n_g},
             "object_detector": {"frame_detections": {}, **n_g}},
            ALIGN, SEG,
        )
        for side, feats in (("orig", orig_feats), ("gen", gen_feats)):
            d = tmp_path / side / "clip_features"
            d.mkdir()
            np.save(d / "features.npy", feats.astype(np.float32))
        return ctx

    @staticmethod
    def _rotating(n, deg_per_frame):
        theta = np.deg2rad(deg_per_frame) * np.arange(n)
        f = np.zeros((n, 4))
        f[:, 0] = np.cos(theta)
        f[:, 1] = np.sin(theta)
        return f

    def test_matched_drift_scores_high(self, tmp_path):
        # Both sides evolve at the same rate → drift match ≈ 1.
        ctx = self._ctx_with_clip(
            tmp_path, self._rotating(120, 1.0), self._rotating(60, 1.0),
        )
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] == pytest.approx(
            1.0, abs=1e-4
        )
        assert m["clip_adjacent_jump_match"]["score"] == pytest.approx(
            1.0, abs=1e-3
        )

    def test_frozen_generation_penalised(self, tmp_path):
        # Generated features constant (static video) while the original
        # evolves → drift mismatch → clearly below the matched case.
        frozen = np.tile(self._rotating(1, 0.0), (60, 1))
        ctx = self._ctx_with_clip(tmp_path, self._rotating(120, 1.0), frozen)
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] < 0.5

    def test_excess_drift_penalised(self, tmp_path):
        # Generated features wander much faster than the original
        # (identity drift / chunk snaps) → also penalised.
        ctx = self._ctx_with_clip(
            tmp_path, self._rotating(120, 1.0), self._rotating(60, 4.0),
        )
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] < 0.5

    def test_none_without_caches(self, tmp_path):
        n = {"num_frames": 60}
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, **n}},
            {"object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        m = axis_l_consistency.compute(ctx)
        assert all(entry["score"] is None for entry in m.values())


class TestAxisLTimeNormalization:
    """30 fps original vs 16 fps generation (and unequal frame
    intervals) must be compared over equal wall-clock lags."""

    @staticmethod
    def _rotating(n, deg_per_row):
        theta = np.deg2rad(deg_per_row) * np.arange(n)
        f = np.zeros((n, 4))
        f[:, 0] = np.cos(theta)
        f[:, 1] = np.sin(theta)
        return f

    def _ctx(self, tmp_path, orig_feats, gen_feats, gen_fps,
             orig_interval=1):
        n_o = {"num_frames": orig_feats.shape[0] * orig_interval}
        n_g = {"num_frames": gen_feats.shape[0]}
        align = {"comparison_mode": "future_only", "gen_start": 0,
                 "gen_fps": gen_fps, "exact": True}
        ctx = _make_pair(
            tmp_path,
            {"clip_extractor": {"frame_interval": orig_interval, **n_o},
             "object_detector": {"frame_detections": {}, **n_o}},
            {"clip_extractor": {**n_g},
             "object_detector": {"frame_detections": {}, **n_g}},
            align, SEG,
        )
        for side, feats in (("orig", orig_feats), ("gen", gen_feats)):
            d = tmp_path / side / "clip_features"
            d.mkdir()
            np.save(d / "features.npy", feats.astype(np.float32))
        return ctx

    def test_same_deg_per_second_across_fps_scores_high(self, tmp_path):
        # orig: 30 fps, 1 deg/frame = 30 deg/s. gen: 16 fps,
        # 1.875 deg/frame = 30 deg/s. Same real-world drift rate →
        # drift match must be ~1 despite the fps mismatch.
        ctx = self._ctx(
            tmp_path,
            self._rotating(120, 1.0),          # 30 fps, 4 s
            self._rotating(64, 30.0 / 16.0),   # 16 fps, 4 s
            gen_fps=16.0,
        )
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] > 0.98
        assert m["clip_adjacent_jump_match"]["score"] > 0.9
        # Realised per-side lags must agree in seconds.
        jump = m["clip_adjacent_jump_match"]
        assert jump["lag_s_orig"] == pytest.approx(jump["lag_s_gen"],
                                                   rel=0.25)

    def test_unequal_frame_intervals_score_high(self, tmp_path):
        # orig cache sampled every 3rd frame (3 deg/row at 30 fps =
        # 30 deg/s); gen at native 16 fps and the same real rate.
        ctx = self._ctx(
            tmp_path,
            self._rotating(40, 3.0),           # rows at 10 Hz, 4 s
            self._rotating(64, 30.0 / 16.0),   # 16 fps, 4 s
            gen_fps=16.0, orig_interval=3,
        )
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] > 0.98

    def test_fps_mismatch_with_frozen_gen_still_penalised(self, tmp_path):
        frozen = np.tile(self._rotating(1, 0.0), (64, 1))
        ctx = self._ctx(tmp_path, self._rotating(120, 1.0), frozen,
                        gen_fps=16.0)
        m = axis_l_consistency.compute(ctx)
        assert m["clip_longrange_drift_match"]["score"] < 0.5


class TestGenStartSlicing:
    """G/H/I must not score the generated video's prepended context."""

    def test_context_frames_excluded_from_ghi(self, tmp_path):
        from evaluation.scoring.aggregate import load_weights, score_video_pair

        n_o = {"num_frames": 120}
        n_g = {"num_frames": 90}
        # Generated video: 30 CONTEXT frames whose relations make an
        # ILLEGAL CNG jump (DC -> NTPP), then a legal post-context
        # sequence (EC -> PO). If the context is sliced off, legality is
        # 1.0; if it leaks in, legality is 2/3.
        gen_rel = {}
        for i in range(15):
            gen_rel[str(i)] = {"cup|table": "DC"}
        for i in range(15, 30):
            gen_rel[str(i)] = {"cup|table": "NTPP"}
        for i in range(30, 60):
            gen_rel[str(i)] = {"cup|table": "EC"}
        for i in range(60, 90):
            gen_rel[str(i)] = {"cup|table": "PO"}
        orig_rel = {str(30 + i): {"cup|table": "EC" if i < 30 else "PO"}
                    for i in range(90)}
        ctx = _make_pair(
            tmp_path,
            {"spatial_relation": {"frame_relations": orig_rel, **n_o},
             "object_detector": {"frame_detections": {}, **n_o}},
            {"spatial_relation": {"frame_relations": gen_rel, **n_g},
             "object_detector": {"frame_detections": {}, **n_g}},
            {"comparison_mode": "future_only", "gen_start": 30,
             "gen_fps": 30.0, "exact": True},
            SEG,
        )
        report = score_video_pair(ctx, load_weights(None))
        cng = report["axes"]["H_internal"]["cng_transition_legality"]
        assert cng["score"] == pytest.approx(1.0)
        assert cng["num_transitions"] == 1


class TestCoverageAndGating:
    def test_axis_score_reports_coverage(self):
        from evaluation.scoring.aggregate import _axis_score

        metrics = {"a": {"score": 0.8}, "b": {"score": None}, "c": {}}
        weights = {"a": 0.5, "b": 0.3, "c": 0.2}
        score, cov = _axis_score(metrics, weights)
        assert score is None
        assert cov == pytest.approx(0.5)

    def test_strict_require_fails_closed_on_unknown_geometry(self, tmp_path):
        from evaluation.scoring.aggregate import load_weights, score_video_pair

        n = {"num_frames": 60}
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, **n}},
            {"object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        # Test caches record no geometry → geometry_match is None
        # (unknown). true only gates a CONFIRMED mismatch; "require"
        # fails closed on unknown as well.
        base = load_weights(None)
        rep_bool = score_video_pair(
            ctx, {**base, "strict_pair_checks": {"geometry": True}}
        )
        assert "geometry" not in rep_bool["gated_axes"].get("C", "")
        rep_req = score_video_pair(
            ctx, {**base, "strict_pair_checks": {"geometry": "require"}}
        )
        assert set(rep_req["gated_axes"]) >= {"C", "D", "J"}
        assert "fail closed" in rep_req["gated_axes"]["C"]

    def test_min_axis_coverage_gates(self, tmp_path):
        from evaluation.scoring.aggregate import load_weights, score_video_pair

        n = {"num_frames": 60}
        ctx = _make_pair(
            tmp_path,
            {"object_detector": {"frame_detections": {}, **n}},
            {"object_detector": {"frame_detections": {}, **n}},
            ALIGN, SEG,
        )
        weights = dict(load_weights(None))
        weights = {**weights, "coverage": {"min_axis": 0.99,
                                           "min_headline": 0.99,
                                           "require_both_headlines": True}}
        report = score_video_pair(ctx, weights)
        # Nearly every metric is missing → every axis is below the
        # threshold → no headline survives, and composite must be None
        # rather than silently equalling one headline.
        assert report["headlines"]["composite"] is None
        assert report["axis_coverage"]  # reported per axis
        assert report["gated_axes"] or all(
            v is None for v in report["axis_scores"].values()
        )
