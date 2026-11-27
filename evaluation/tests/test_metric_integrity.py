"""Counterexamples for metric validity, independent of model backends."""
from pathlib import Path

import numpy as np
import pytest

from evaluation.scoring import axis_b_semantic, axis_c_entity, axis_d_dynamics, axis_e_relational
from evaluation.scoring.aggregate import _axis_score, _headline
from evaluation.scoring.alignment import build_alignment, align_flow_pairs, slice_facts_post_pnr
from evaluation.scoring.context import VideoPairContext
from evaluation.run_compare import compute_flow_consistency


def context(orig=None, gen=None, *, orig_n=100, gen_n=100, fps=10, skip=0):
    align = build_alignment(
        {"pnr_frame_relative": 0, "fps": fps}, orig_n, gen_n, fps,
        {"comparison_mode": "future_only", "gen_start": 0, "gen_fps": fps},
        window_skip_gen_frames=skip,
    )
    ctx = VideoPairContext("test", Path("absent-original"), Path("absent-generated"), align)
    ctx._orig_cache = orig or {}
    ctx._gen_cache = gen or {}
    return ctx


def event(start, end=None, pair=("ball", "floor")):
    return {"pair": list(pair), "start_frame": start, "end_frame": start if end is None else end}


def contacts(orig, gen, **kwargs):
    return context({"contact_detector": {"contact_events": orig}},
                   {"contact_detector": {"contact_events": gen}}, **kwargs)


def test_dropping_hard_metric_cannot_improve_axis():
    weights = {"easy": 0.5, "hard": 0.5}
    assert _axis_score({"easy": {"score": 1}, "hard": {"score": 0}}, weights)[0] == 0.5
    missing = {"easy": {"score": 1}, "hard": {"score": None}}
    assert _axis_score(missing, weights) == (None, 0.5)
    assert _axis_score(missing, weights, require_complete=False) == (1.0, 0.5)


def test_not_applicable_is_distinct_from_missing():
    assert _axis_score({"a": {"score": 0.7}, "b": {"score": None, "status": "not_applicable"}},
                       {"a": 1, "b": 1}) == (0.7, 1.0)
    assert _headline({"a": 0.7, "b": None}, {"a": 1, "b": 1}) == (None, 0.5)


@pytest.mark.parametrize("entry", [{"score": float("nan")},
                                    {"score": 1, "evidence_coverage": 0.1}])
def test_invalid_or_sparse_evidence_is_not_full_coverage(entry):
    assert _axis_score({"a": entry}, {"a": 1}) == (None, 0.0)


def test_late_contact_is_false_positive_and_false_negative():
    m = axis_e_relational.compute(contacts([event(0)], [event(50)]))
    assert m["contact_f1"]["score"] == 0
    assert m["contact_event_score"]["event_recall"] == 0


def test_contact_matching_does_not_sacrifice_valid_earlier_event():
    # Nearest-first consumes g=.2 for o=0, leaving o=.6 unmatched.
    ctx = contacts([event(4), event(10)], [event(0), event(6)])
    assert axis_e_relational.compute(ctx)["contact_f1"]["score"] == 1


def test_hallucinated_contacts_are_failures_but_missing_cache_is_unknown():
    assert axis_e_relational.compute(contacts([], [event(1)]))["contact_f1"]["score"] == 0
    ctx = contacts([], [event(1)])
    ctx._orig_cache["contact_detector"] = {}
    m = axis_e_relational.compute(ctx)
    assert m["contact_f1"]["score"] is None
    assert m["contact_f1"]["status"] == "missing"


def test_empty_contact_sets_are_not_applicable():
    m = axis_e_relational.compute(contacts([], []))
    assert m["contact_f1"]["status"] == "not_applicable"


def test_events_outside_common_window_cannot_change_f1():
    ctx = contacts([event(2)], [event(2), event(70)], orig_n=50)
    assert axis_e_relational.compute(ctx)["contact_f1"]["score"] == 1


def test_unmatched_instances_reduce_localization_score():
    a = {"label": "cup", "bbox_2d": [0, 0, 10, 10]}
    b = {"label": "cup", "bbox_2d": [20, 0, 30, 10]}
    ctx = context({"object_detector": {"frame_detections": {"0": [a, b]}}},
                  {"object_detector": {"frame_detections": {"0": [a]}}}, orig_n=1, gen_n=1)
    m = axis_c_entity.compute(ctx)["instance_iou"]
    assert m["score"] == pytest.approx(2 / 3)
    assert m["matched_mean_iou"] == 1
    assert m["evidence_coverage"] == 1


def test_missing_detection_frame_is_not_an_observed_empty_frame():
    a = {"label": "cup", "bbox_2d": [0, 0, 10, 10]}
    ctx = context({"object_detector": {"frame_detections": {"0": [a]}}},
                  {"object_detector": {"frame_detections": {}}}, orig_n=1, gen_n=1)
    m = axis_c_entity.compute(ctx)["instance_iou"]
    assert m["score"] is None
    assert m["evidence_coverage"] == 0
    ctx._gen_cache["object_detector"]["frame_detections"]["0"] = []
    assert axis_c_entity.compute(ctx)["instance_iou"]["score"] == 0


def test_divergence_is_censored_at_reference_end():
    ctx = context(orig_n=20, gen_n=100)
    ctx._clip = {"orig": np.tile([1., 0.], (20, 1)),
                 "gen": np.tile([1., 0.], (100, 1))}
    m = axis_b_semantic.compute(ctx)["divergence_horizon"]
    assert m["horizon_s"] == 2
    assert m["right_censored"] is True


def test_flow_excludes_skipped_prefix_and_unshared_tail():
    ctx = context(orig_n=50, gen_n=100, skip=10)
    matches = align_flow_pairs(ctx.align, list(range(99)), list(range(99)))
    assert matches[0] == (10, 10)
    assert matches[-1] == (48, 48)


def test_equal_speed_at_different_fps_has_equal_flow():
    def payload(m):
        return {"object_flows": {"ball": {"flow_time_series": [
            {"pair_idx": 0, "mean_magnitude": m, "mean_flow": [m, 0]}]}}}
    assert compute_flow_consistency(payload(1), payload(2),
                                    orig_period_s=1/30, comp_period_s=1/15)["ball"] == 1


def test_fact_window_clips_events_without_mutating_cache():
    data = {"contact_detector": {"contact_events": [event(2, 20), event(30)],
                                  "frame_contacts": {"2": [], "30": []}}}
    sliced = slice_facts_post_pnr(data, 5, 10)["contact_detector"]
    assert sliced["contact_events"] == [event(0, 4)]
    assert data["contact_detector"]["contact_events"][0]["end_frame"] == 20


def test_global_flow_requires_time_series_and_uses_common_window():
    def flow(values):
        return {"optical_flow_estimator": {"global_flow_time_series": [
            {"pair_idx": i, "mean_magnitude": v} for i, v in enumerate(values)]}}
    ctx = context(flow([1]*19), flow([1]*19 + [100]*80), orig_n=20)
    assert axis_d_dynamics.compute(ctx)["global_motion_ratio"]["score"] == 1
    ctx._gen_cache["optical_flow_estimator"] = {"global_flow_stats": {"mean_magnitude": 1}}
    assert axis_d_dynamics.compute(ctx)["global_motion_ratio"]["score"] is None


def test_empty_graphs_do_not_supply_perfect_positive_f1():
    data = {"scene_graph_builder": {"frame_graphs": {"0": {"edges": []}}}}
    ctx = context(data, data, orig_n=1, gen_n=1)
    m = axis_e_relational.compute(ctx)["scene_graph_triple_f1"]
    assert m["score"] is None
    assert m["both_empty_fraction"] == 1


def test_video_embedding_windows_must_fit_within_shared_window():
    from evaluation.scoring.axis_k_vjepa import _window_times
    ctx = context(orig_n=20, gen_n=100, skip=5)
    ctx._gen_cache["vjepa2_extractor"] = {
        "window_start_rows": [0, 5, 15, 20], "window_size": 8, "frame_interval": 1,
    }
    ctx._clip["gen_vjepa2"] = np.eye(4)
    feats, times = _window_times(ctx, "gen")
    assert feats.tolist() == [np.eye(4)[1].tolist()]
    assert times == [0.9]
