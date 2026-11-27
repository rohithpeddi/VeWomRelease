"""Proposer 1: the §3.3 rules, their headers, corroboration, and Phase 0 calibration (§3.6)."""

from __future__ import annotations

import pytest

from evaluation.agentic_pro import calibration as cal
from evaluation.agentic_pro.anomaly_rules import (
    CALIBRATED_RULES, INAPPLICABLE, RULES, RULES_BY_NAME, UNOBSERVED, ColourInstability,
    DepthOrderConflict, RuleContext, StationaryGap, TopologyIllegalTransition, UnexplainedEntry,
    VerticalAccelSign, corroborate, run_rules,
)
from evaluation.agentic_pro.records import OBSERVED, STATUS_CONFIRMED
from evaluation.agentic_pro.taxonomy import CATEGORIES, load_config, load_mechanisms, load_taxonomy
from evaluation.scoring.artefact_corroboration import CONFIRMED, EXPLAINED, SUSPECTED
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
TAX = load_taxonomy()
PARAMS = dict(CFG.get("rule_params") or {})


def ctx(thresholds=None, camera=None):
    return RuleContext(thresholds=dict(thresholds or {}), params=dict(PARAMS), camera=camera,
                       taxonomy=TAX)


# ---------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------


def test_every_rule_declares_a_category_a_mechanism_and_its_requires():
    for rule in RULES:
        assert rule.name and rule.category in CATEGORIES
        assert rule.mechanism in TAX.mechanisms_of(rule.category), rule.name
        assert rule.requires, f"{rule.name} declares no `requires`: it could never be unobservable"


def test_no_rule_proposes_c5_or_c8():
    """C5 comes from the L4 pre-checks over L3 links; C8 is MLLM-only (§2.1, Appendix)."""
    assert not [r for r in RULES if r.category in ("C5", "C8")]


def test_every_calibrated_rule_declares_its_statistic_and_unit():
    rules_cfg = (CFG.get("calibration") or {}).get("rules") or {}
    for name in CALIBRATED_RULES:
        assert name in rules_cfg, f"{name} has no calibration entry"
        spec = rules_cfg[name]
        assert spec.get("statistic") and spec.get("unit") and spec.get("percentile") is not None
        assert RULES_BY_NAME[name].unit, f"{name} declares no unit in code"


def test_the_config_names_no_rule_that_does_not_exist():
    rules_cfg = (CFG.get("calibration") or {}).get("rules") or {}
    unknown = [n for n in rules_cfg if n not in RULES_BY_NAME and n != "causal.latency"]
    assert not unknown, unknown


# ---------------------------------------------------------------------------------------------
# Headers
# ---------------------------------------------------------------------------------------------


def test_a_missing_cache_makes_a_rule_unobservable_not_clean():
    view = fx.make_view(caches={})
    out = ColourInstability().run(view, ctx(), 0, 29)
    assert out.status == UNOBSERVED
    assert "instance_appearance" in out.reason


def test_an_unprocessed_span_makes_a_rule_unobservable():
    view = fx.make_view(n_frames=60, processed={"object_tracker": range(0, 5)},
                        caches={"object_tracker": fx.tracker({
                            "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(60)})})})
    out = UnexplainedEntry().run(view, ctx(), 0, 59)
    assert out.status == UNOBSERVED
    assert "not_processed" in out.reason


def test_a_rule_with_no_threshold_is_unobservable_not_a_clean_look():
    """A calibrated rule whose bank statistic was empty has no threshold, so it cannot fire
    whatever the footage holds.

    Returning `observed` with zero candidates said the rule had LOOKED and found nothing — which
    is how a DISABLED rule certified a clean span, and, on the calibration bank, how a category
    with no working rule certified a zero noise floor.
    """
    view = fx.make_view(n_frames=30, caches={"instance_appearance": {
        "tracks": {"cup_1": {"frames": list(range(30)),
                             "lab_mean": [[50 + (f % 10) * 5, 10, 10] for f in range(30)]}},
        "frame_luma": {}}})
    out = ColourInstability().run(view, ctx(thresholds={}), 0, 29)
    assert out.status == UNOBSERVED and not out.candidates
    assert "no threshold" in out.reason

    # with a threshold it is a real look again
    ok = ColourInstability().run(view, ctx(thresholds={"artefact.colour_instability": 1.0}), 0, 29)
    assert ok.status == OBSERVED


def test_only_calibrated_rules_need_a_threshold_to_look():
    """An uncalibrated rule fires on a definition, not on a distribution, so it never needs one."""
    assert ColourInstability().calibrated
    assert not UnexplainedEntry().calibrated
    view = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "bg_1": ("table", {f: [0, 300, 640, 480] for f in range(60)}),
        "cup_1": ("cup", {f: [300, 100, 340, 160] for f in range(20, 60)})})})
    assert UnexplainedEntry().run(view, ctx(thresholds={}), 0, 59).status == OBSERVED


def test_a_coarse_stride_makes_the_topology_rule_not_applicable():
    view = fx.make_view(n_frames=30, caches={"spatial_relation": fx.relations({})})
    view._meta["spatial_relation"] = {"frame_interval": 9}
    out = TopologyIllegalTransition().run(view, ctx(), 0, 29)
    assert out.status == INAPPLICABLE
    assert "stride" in out.reason


# ---------------------------------------------------------------------------------------------
# Individual rules
# ---------------------------------------------------------------------------------------------


def test_unexplained_entry_ignores_a_border_entry():
    """An object entering at the frame edge is not an anomaly, and the exception is what makes
    this rule usable on real footage at all."""
    border = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "bg_1": ("table", {f: [0, 300, 640, 480] for f in range(60)}),
        "cup_1": ("cup", {f: [0, 100, 40, 160] for f in range(20, 60)})})})
    out = UnexplainedEntry().run(border, ctx(), 0, 59)
    assert not out.candidates

    interior = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "bg_1": ("table", {f: [0, 300, 640, 480] for f in range(60)}),
        "cup_1": ("cup", {f: [300, 100, 340, 160] for f in range(20, 60)})})})
    out2 = UnexplainedEntry().run(interior, ctx(), 0, 59)
    assert out2.candidates and out2.candidates[0].category == "C1"


def test_an_interpenetration_needs_both_masks_and_depth():
    view = fx.make_view(n_frames=20, caches={
        "object_tracker": fx.tracker({
            "cup_1": ("cup", {f: [100, 100, 200, 200] for f in range(20)}),
            "box_1": ("box", {f: [120, 120, 220, 220] for f in range(20)})}),
        "object_detector": {"num_frames": 20},
        "depth_estimator": {"frame_depths": {f: {"object_depths": {"cup_1": 0.2, "box_1": 0.9}}
                                             for f in range(20)}}})
    out = DepthOrderConflict().run(view, ctx(thresholds={"depth.overlap_order_conflict": 0.1}), 0, 19)
    assert out.status == OBSERVED
    assert out.candidates and out.candidates[0].mechanism == "interpenetration"


def test_a_transparent_class_is_exempt_from_interpenetration():
    view = fx.make_view(n_frames=20, caches={
        "object_tracker": fx.tracker({
            "glass_1": ("glass", {f: [100, 100, 200, 200] for f in range(20)}),
            "box_1": ("box", {f: [120, 120, 220, 220] for f in range(20)})}),
        "object_detector": {"num_frames": 20},
        "depth_estimator": {"frame_depths": {f: {"object_depths": {"glass_1": 0.2, "box_1": 0.9}}
                                             for f in range(20)}}})
    out = DepthOrderConflict().run(view, ctx(thresholds={"depth.overlap_order_conflict": 0.1}), 0, 19)
    assert not out.candidates


def test_the_hover_statistic_is_the_gap_over_the_box_height():
    view = fx.make_view(n_frames=30, caches={
        "contact_detector": fx.contacts([]),
        "depth_estimator": {"frame_depths": {}},
        "spatial_relation": fx.relations({}),
        "object_tracker": fx.tracker({
            "cup_1": ("cup", {f: [100, 100, 140, 160] for f in range(30)}),
            "table_1": ("table", {f: [0, 220, 640, 400] for f in range(30)})})})
    stats = StationaryGap().statistic(view, ctx(), 0, 29)
    assert stats, "a stationary object over a support must produce a statistic"
    assert stats[0] == pytest.approx((220 - 160) / 60.0)


# ---------------------------------------------------------------------------------------------
# Corroboration (§13.5 benign camera pan)
# ---------------------------------------------------------------------------------------------


def _moving_camera():
    """A real ``CameraTrack`` that panned: shift is image displacement in frame DIAGONALS.

    The stub is a genuine CameraTrack rather than a duck type, because the whole point of the
    compensation is that it reads the producer's units correctly — a mock that answers
    "yes, moving" would test nothing.
    """
    from evaluation.scoring.artefact_corroboration import CameraTrack
    # 0.2 diagonals per step: `shift_between(0, 5)` is 1.0, well past the 0.25 tolerance
    return CameraTrack(shift={f: 0.2 for f in range(60)}, source="test")


def _unknown_camera():
    from evaluation.scoring.artefact_corroboration import CameraTrack
    return CameraTrack()


def test_a_benign_camera_pan_explains_c2_c6_and_c7_candidates():
    """§13.5: zero ``confirmed`` C1 / C6 / C7 annotations on a benign pan — they are ``explained``
    and never reach the model."""
    from evaluation.agentic_pro.anomaly_rules import Candidate
    from evaluation.agentic_pro.records import Span
    view = fx.make_view(n_frames=30)
    c = ctx(camera=_moving_camera())
    for category in ("C2", "C6", "C7"):
        cand = Candidate(category, "colour_shift", Span(0, 5, 0.0, 0.2), [], "x")
        cls, detail = corroborate(cand, view, c)
        assert cls == EXPLAINED
        assert detail["explained_by"] == "camera_motion"


def test_a_c1_candidate_with_no_scene_witness_is_explained_as_a_scene_wide_loss():
    from evaluation.agentic_pro.anomaly_rules import Candidate
    from evaluation.agentic_pro.records import Span
    view = fx.make_view(n_frames=30, caches={"object_tracker": fx.tracker({})})
    cand = Candidate("C1", "vanish", Span(0, 5, 0.0, 0.2), [], "x")
    cls, detail = corroborate(cand, view, ctx())
    assert cls == EXPLAINED and detail["explained_by"] == "scene_wide_loss"


def test_explained_candidates_are_counted_and_never_reach_an_annotation():
    view = fx.make_view(n_frames=60, caches={"object_tracker": fx.tracker({
        "bg_1": ("table", {f: [0, 300, 640, 480] for f in range(60)}),
        "cup_1": ("cup", {f: [300, 100, 340, 160] for f in range(20, 60)})})})
    anns, outcomes = run_rules(view, ctx(camera=_moving_camera()), 0, 59, "future",
                               [UnexplainedEntry()])
    assert not [a for a in anns if a.category in ("C2", "C6", "C7")]


# ---------------------------------------------------------------------------------------------
# Phase 0 (§3.6, §9.1)
# ---------------------------------------------------------------------------------------------


def test_the_bootstrap_derives_thresholds_from_bank_statistics_not_firing_rates():
    """A firing rate is a consequence of a threshold, so it can never set one: the statistics are
    collected with NO thresholds in the context."""
    views = []
    for i in range(4):
        views.append(fx.make_view(f"bank_{i}", n_frames=30, caches={
            "object_tracker": fx.tracker({
                "cup_1": ("cup", {f: [100 + i, 100, 140 + i, 160] for f in range(30)})})}))
    thr = cal.bootstrap("seg", views, ctx(), CFG, load_mechanisms())
    assert thr.n_bank == 4
    assert "artefact.shape_instability" in thr.statistics
    for name, value in thr.values.items():
        assert value is not None


def test_a_rule_with_no_bank_statistic_gets_no_threshold():
    thr = cal.bootstrap("seg", [], ctx(), CFG, load_mechanisms())
    assert thr.values == {}, "no bank, no threshold — every span those rules judge is unknown mass"


def test_the_floor_distribution_is_a_distribution_not_one_original():
    """r0.1 compared a segment against ONE re-encoded original; one sample has no width, and a
    metric compared against a point estimate cannot say whether an excess is real."""
    anns = {f"bank_{i}": [fx.annotation(f"A-{i}", "C4", "hover", 0, 3 * (i + 1))] for i in range(6)}
    exposure = {f"bank_{i}": fx.exposure({"cup_1": 1.0}, n_frames=30) for i in range(6)}
    floors = cal.floor_distribution(anns, exposure)
    assert len(floors["C4"].rates) == 6
    assert floors["C4"].iqr > 0
    assert floors["C1"].median == 0.0
    assert all(f.measured for f in floors.values())


def test_the_floor_uses_the_same_rate_function_as_a_candidate():
    """The floor and the candidate rate are subtracted from one another by `rate_excess`; if they
    were different quantities the difference would mean nothing."""
    from evaluation.agentic_pro.scores import rate as _rate
    exp = fx.exposure({"cup_1": 1.0}, n_frames=30)
    ann = fx.annotation("A-1", "C4", "hover", 0, 9)
    floors = cal.floor_distribution({"b": [ann]}, {"b": exp})
    direct = _rate(exp, [ann], "C4", TAX.w_extent, TAX.w_impact)
    assert floors["C4"].rates == [pytest.approx(direct.point)]


def test_an_unmeasured_floor_is_unknown_not_zero():
    """A bank that was never annotated under the candidates' protocol has measured NOTHING, and
    a confident zero there is the most flattering possible assumption about the annotator."""
    floors = cal.floor_distribution({}, {}, measured=False)
    assert all(not f.measured for f in floors.values())
    reliability = cal.assign_reliability(floors, CFG)
    assert set(reliability.values()) == {cal.UNKNOWN}
    thr = cal.Thresholds(reliability=reliability)
    assert not any(thr.scorable(c) for c in CATEGORIES), "unknown noise means reported, not scored"


def test_a_category_that_fires_on_real_footage_is_unreliable():
    anns = {f"bank_{i}": [fx.annotation(f"A-{i}", "C2", "colour_shift", 0, 29)] for i in range(5)}
    exp = {f"bank_{i}": fx.exposure({"cup_1": 1.0}, n_frames=30) for i in range(5)}
    floors = cal.floor_distribution(anns, exp)
    reliability = cal.assign_reliability(floors, CFG)
    assert reliability["C2"] == cal.UNRELIABLE
    assert reliability["C4"] == cal.RELIABLE, "a category that never fired is reliable, not unknown"


def test_a_rubric_family_that_calls_real_interactions_implausible_is_unreliable():
    rates, rel = cal.plausibility_floor(
        {"transfer/pour": {"implausible": 5, "decided": 10},
         "contact/*": {"implausible": 0, "decided": 10}}, CFG)
    assert rel["transfer/pour"] == cal.UNRELIABLE
    assert rel["contact/*"] == cal.RELIABLE
    assert rates["transfer/pour"] == pytest.approx(0.5)


def test_latency_ceilings_fall_back_to_the_mechanism_default_and_never_to_an_invented_number():
    mech = load_mechanisms()
    out = cal.derive_latency_ceilings({"transfer": [0.2, 0.4, 0.6]}, mech, percentile=95)
    assert out["transfer"] == pytest.approx(0.58, abs=0.05)
    assert out["structural"] == pytest.approx(1.0)
    assert "unknown" not in out, "a family with a null default has NO finite ceiling"


def test_finish_bootstrap_fills_the_floors_and_the_reliability_verdicts():
    thr = cal.Thresholds(segment="seg")
    anns = {"bank_0": [fx.annotation("A-1", "C4", "hover", 0, 3)]}
    thr = cal.finish_bootstrap(thr, anns, {"bank_0": fx.exposure({"cup_1": 1.0}, n_frames=30)}, CFG,
                               bank_verdicts={"transfer/pour": {"implausible": 0, "decided": 5}})
    assert thr.scorable("C4")
    assert thr.reliability["rubric:transfer/pour"] == cal.RELIABLE
    assert "floors" in thr.to_dict()


def test_an_unknown_camera_is_not_a_moving_one():
    """Treating a missing flow cache as camera motion would explain away every artefact; the
    uncertainty belongs in the corroboration CLASS (``suspected``), not in the exception."""
    from evaluation.agentic_pro.anomaly_rules import Candidate, _camera_moving
    from evaluation.agentic_pro.records import Span
    view = fx.make_view(n_frames=30, caches={"object_tracker": fx.tracker({
        "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(30)})})})
    c = ctx(camera=_unknown_camera())
    assert not _camera_moving(c, 0, 10)
    cand = Candidate("C2", "colour_shift", Span(0, 5, 0.0, 0.2), [], "x")
    cls, detail = corroborate(cand, view, c)
    assert cls == SUSPECTED and detail["explained_by"] is None
