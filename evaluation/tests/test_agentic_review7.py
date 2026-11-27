"""Regression tests for the seventh implementation review (2026-09-16, two findings on §5.6).

1. dynamics metrics must use the LOCAL warp slope and compare motion at corresponding times: an exact
   piecewise warp ("2x slower, then normal speed") of identical motion scores 1.0, not 0.72;
2. the Verifier's evidence for a semantic check is built independently for each side: a 1.5 s
   generation is shown against the whole 3 s original, not its first half.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context, independent_side_pairs
from evaluation.agentic.executor import execute_check
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, LEVEL_APPEARANCE, LEVEL_DYNAMICS, LEVEL_SEMANTIC, RF, ST_OBSERVED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.agentic.tempo import estimate_tempo, simplify_warp, warp_knots
from evaluation.scoring.alignment import AlignmentSpec
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, Tracks, static_box
from evaluation.tests.test_agentic_review6 import LATE_EDGE, LATE_EVENT, TestIndependentFutureBounds, _rec, _run, _semantic_check
from evaluation.tests.test_agentic_semantic import ORIG_EVENTS, _clip, _contacts, _map_events


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


# ---------------------------------------------------------------------------
# a piecewise tempo: 2x slower for the first original second, normal afterwards
# ---------------------------------------------------------------------------

KNOTS = [(0.0, 0.0), (1.0, 2.0), (2.0, 3.0)]          # (t_orig_s, t_gen_s)
V_PER_ORIG_FRAME = np.array([2.0, 3.0])               # person_3 displacement per ORIGINAL frame


def _w(t_o: float) -> float:
    return 2.0 * t_o if t_o <= 1.0 else 2.0 + (t_o - 1.0)


def _local_k(t_g: float) -> float:
    return 2.0 if t_g < 2.0 else 1.0                  # generated seconds per original second


def piecewise_tracks(sc: Scene) -> Tracks:
    frames = sc.gen_frames()

    def d(f):  # original-frame displacement of generated frame f
        t_g = max(0.0, (f - sc.gen_start) / sc.fps)
        t_o = t_g / 2.0 if t_g <= 2.0 else 1.0 + (t_g - 2.0)
        return t_o * sc.fps

    return {
        "person_3": ("person", {f: [100 + 2.0 * d(f), 50 + 3.0 * d(f), 160 + 2.0 * d(f), 200 + 3.0 * d(f)] for f in frames}),
        "skateboard_1": ("skateboard", {f: [110 + d(f), 190, 150 + d(f), 230] for f in frames}),
        "railing_0": ("railing", static_box(300, 150, 120, frames)),
        "ground_0": ("ground", static_box(0, 300, 640, frames)),
    }


def _motion_cache(sc: Scene, generated: bool, k_of_t=None) -> Dict:
    """velocities px/s on the native clock; the generated video moves 1/k as far per generated second."""
    n = sc.n_gen if generated else sc.n_orig
    start = sc.gen_start if generated else sc.pnr
    vel = []
    for f in range(n):
        if f < start:
            vel.append([0.0, 0.0]); continue
        k = k_of_t((f - start) / sc.fps) if k_of_t else 1.0
        vel.append(list(V_PER_ORIG_FRAME * sc.fps / k))
    return {"num_frames": n, "object_motion": {"person_3": {"label": "person", "velocities": vel}}}


def _flow_cache(sc: Scene, generated: bool, k_of_t=None) -> Dict:
    n = sc.n_gen if generated else sc.n_orig
    start = sc.gen_start if generated else sc.pnr
    series, glob = [], []
    for f in range(n - 1):
        k = 1.0 if f < start or k_of_t is None else k_of_t((f - start) / sc.fps)
        v = (V_PER_ORIG_FRAME / k) if f >= start else np.zeros(2)
        e = {"pair_idx": f, "mean_flow": list(v), "mean_magnitude": float(np.linalg.norm(v))}
        series.append(e); glob.append(dict(e))
    return {"num_frames": n, "object_flows": {"person_3": {"label": "person", "flow_time_series": series}},
            "global_flow_time_series": glob}


def piecewise_pair(tmp_path):
    sc = Scene(tmp_path / "cache")
    orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                    extra={"motion_estimator": _motion_cache(sc, False), "optical_flow_estimator": _flow_cache(sc, False)})
    gen = sc.video("gen_piecewise", piecewise_tracks(sc),
                   extra={"motion_estimator": _motion_cache(sc, True, _local_k),
                          "optical_flow_estimator": _flow_cache(sc, True, _local_k)})
    return sc, orig, gen


def _dyn_check(metric, tools, scope="instance", window=(0.2, 1.8)):
    return Check(id="c", phenomenon="p", construct=RF, metric=metric, axis="D", scope=scope,
                 objects=[["person_3"]] if scope == "instance" else [], window=Window(start_s=window[0], end_s=window[1]),
                 temporal_support="window_with_context", context_before_s=0.2, context_after_s=0.2, tools=tools,
                 min_samples=6, level=LEVEL_DYNAMICS, alignment_policy="warp")


class TestLocalWarpSlope:
    def test_local_tempo_follows_the_segment(self):
        spec = AlignmentSpec(pnr_frame=30, orig_fps=30.0, gen_fps=30.0, orig_num_frames=120, gen_num_frames=100,
                             gen_start=10).with_warp(KNOTS)
        assert spec.local_tempo(0.5) == pytest.approx(2.0) and spec.local_tempo(1.5) == pytest.approx(1.0)
        assert spec.tempo_ratio == pytest.approx(1.5)                 # the span average the metrics must NOT use

    def test_exact_piecewise_warp_scores_identical_motion_as_identical(self, tmp_path, manifests):
        sc, orig, gen = piecewise_pair(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        warped = copy.copy(base)
        warped.align = base.align.with_warp(KNOTS)
        motion_tools = ["object_tracker", "motion_estimator"]
        flow_tools = ["optical_flow_estimator"]
        results = {}
        for metric, tools, scope in (("speed_mae", motion_tools, "instance"), ("path_length_ratio", motion_tools, "instance"),
                                     ("accel_mae", motion_tools, "instance"), ("flow_magnitude_ratio", flow_tools, "global"),
                                     ("flow_consistency", flow_tools, "global"), ("global_motion_ratio", flow_tools, "global")):
            r = _run(warped, _dyn_check(metric, tools, scope), manifests)
            assert r.status == ST_OBSERVED, (metric, r.reason, r.detail)
            results[metric] = r.value
        for metric, v in results.items():
            assert v == pytest.approx(1.0, abs=0.02), (metric, v, results)    # the reviewer saw 0.719 / 0.724
        # a span-average warp of the same data is NOT accepted as identical: the kink matters
        uniform = copy.copy(base)
        uniform.align = base.align.with_warp([(0.0, 0.0), (2.0, 3.0)])
        assert _run(uniform, _dyn_check("speed_mae", motion_tools), manifests).value < 0.9

    def test_estimated_warp_recovers_the_kink_and_gives_exact_slopes(self, tmp_path, manifests):
        sc = Scene(tmp_path / "cache")
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS), "motion_estimator": _motion_cache(sc, False)})
        _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / sc.fps)
        gen = sc.video("gen_piecewise", piecewise_tracks(sc),
                       extra={"contact_detector": _contacts(sc.n_gen, [(ORIG_EVENTS[0][0], 10 + 36, 10 + 60),
                                                                       (ORIG_EVENTS[1][0], 10 + 60, 10 + 66)]),
                              "motion_estimator": _motion_cache(sc, True, _local_k)})
        _clip(gen, sc.n_gen, lambda f: (lambda tg: tg / 2.0 if tg <= 2.0 else 1.0 + (tg - 2.0))((f - sc.gen_start) / sc.fps))
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        est = estimate_tempo(base, manifests.tempo_cfg())
        assert est.usable, est
        spec = base.align.with_warp(warp_knots(est))
        assert spec.local_tempo(0.5) == pytest.approx(2.0, abs=0.05) and spec.local_tempo(1.5) == pytest.approx(1.0, abs=0.05)
        warped = copy.copy(base); warped.align = spec
        r = _run(warped, _dyn_check("speed_mae", ["object_tracker", "motion_estimator"]), manifests)
        assert r.status == ST_OBSERVED and r.value > 0.95, (r.value, est.knots)

    def test_simplify_fits_straight_runs_and_keeps_anchors(self):
        rng = np.random.default_rng(0)
        pts = [(t, 2.0 * t + rng.uniform(-0.017, 0.017)) for t in np.linspace(0, 1.5, 46)]    # staircase jitter
        knots = simplify_warp(pts, [(0.6, 1.2)], 0.06)
        assert (0.6, pytest.approx(1.2, abs=0.02)) in [(a, b) for a, b in knots]
        for (a0, b0), (a1, b1) in zip(knots[:-1], knots[1:]):
            assert (b1 - b0) / (a1 - a0) == pytest.approx(2.0, abs=0.03)


# ---------------------------------------------------------------------------
# semantic evidence is independent per side
# ---------------------------------------------------------------------------


class TestSemanticEvidenceBounds:
    def test_verifier_evidence_spans_both_complete_futures(self, tmp_path, manifests):
        sc, orig, gen = TestIndependentFutureBounds()._scene(tmp_path)          # 3 s original, 1.5 s generation
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        ctx = build_check_context(base, _semantic_check("scene_graph_set_f1", "E", ["scene_graph_builder"]))
        assert ctx.frame_bounds_context("orig") == (30, 120) and ctx.frame_bounds_context("gen") == (10, 55)
        assert ctx.frame_bounds_scored("orig") == (30, 120)
        assert len(ctx.context_pairs) == 90 and ctx.context_pairs[0] == (30, 10) and ctx.context_pairs[-1] == (119, 54)
        # the frame grid pairs corresponding FRACTIONS of each future: the late relation's frames are shown
        assert any(o >= LATE_EDGE[1] for o, _ in ctx.context_pairs)
        # a dynamics check on the same pair keeps the paired (common) window
        det = Check(id="d", phenomenon="p", construct=RF, metric="instance_iou", axis="C", scope="instance",
                    objects=[["person_3"]], window=Window(start_s=0.0, end_s=1.4), tools=["object_detector", "object_tracker"],
                    level=LEVEL_APPEARANCE, alignment_policy="warp")
        dctx = build_check_context(base, det)
        assert dctx.frame_bounds_context("orig")[1] <= 75

    def test_independent_side_pairs_are_monotone_and_cover_both_sides(self):
        spec = AlignmentSpec(pnr_frame=30, orig_fps=30.0, gen_fps=30.0, orig_num_frames=120, gen_num_frames=55, gen_start=10)
        pairs = independent_side_pairs(spec)
        assert pairs[0] == (30, 10) and pairs[-1] == (119, 54) and len(pairs) == 90
        assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(pairs[:-1], pairs[1:]))
        assert {g for _, g in pairs} == set(range(10, 55))


# ---------------------------------------------------------------------------
# eighth review (2026-09-17): the provider's TEXT evidence spans the whole future too
# ---------------------------------------------------------------------------


class TestEvidenceFramesSpreadOverTheFuture:
    def test_spread_keeps_endpoints_and_caps_the_count(self):
        from evaluation.agentic.controller import EvidenceProvider
        frames = list(range(30, 120))
        picked = EvidenceProvider.spread_frames(frames, 64)
        assert len(picked) == 64 and picked[0] == 30 and picked[-1] == 119
        assert max(b - a for a, b in zip(picked[:-1], picked[1:])) <= 2          # even, no gap at the end
        assert EvidenceProvider.spread_frames(frames[:10], 64) == frames[:10]
        assert EvidenceProvider.spread_frames([], 64) == []

    def test_records_request_frames_across_the_complete_original(self, tmp_path, monkeypatch):
        """The reviewer's probe: the original's future is frames 30-119 but the summariser was asked for 30-93."""
        import anticipation.common.tools_io as tio
        from evaluation.agentic.controller import EvidenceProvider
        sc, orig, gen = TestIndependentFutureBounds()._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        check = _semantic_check("scene_graph_set_f1", "E", ["scene_graph_builder", "contact_detector"])
        ctx = build_check_context(base, check)
        asked = {}
        real = tio.summarize_tools_for_frames

        def spy(tool_dir, tool_names, target_frames):
            asked[Path(tool_dir).name] = list(target_frames)
            return real(tool_dir, tool_names, target_frames)

        monkeypatch.setattr(tio, "summarize_tools_for_frames", spy)
        provider = EvidenceProvider(frame_source=None)
        recs_o = provider.records(ctx, check, "orig")
        recs_g = provider.records(ctx, check, "gen")
        o_frames, g_frames = asked[orig.name], asked[gen.name]
        assert min(o_frames) == 30 and max(o_frames) == 119 and len(o_frames) <= 64     # was 30..93
        assert min(g_frames) == 10 and max(g_frames) == 54
        assert any(f >= LATE_EDGE[1] for f in o_frames)                                  # the late relation's frames
        assert recs_o and recs_g and all(r.side == "orig" for r in recs_o)


# ---------------------------------------------------------------------------
# ninth review (2026-09-17): the TEXT evidence of a semantic check is a relation timeline
# ---------------------------------------------------------------------------


class TestSemanticEvidenceContent:
    def test_relation_timeline_keeps_every_relation_with_its_spans(self):
        from evaluation.agentic import evidence as ev
        graphs = {"frame_graphs": {str(f): {"edges": [{"source_label": "person", "relation": "above" if f < 60 else "on",
                                                         "target_label": "ground"}]
                                             + ([{"source_label": "cup", "relation": "in", "target_label": "hand"}] if f >= 100 else [])}
                                   for f in range(30, 120)}}
        frames = list(range(30, 120, 3))                                   # a sampled timeline
        recs = ev.relation_timeline_records("orig", "scene_graph_builder", graphs, frames, fps=30.0, pnr_frame=30)
        by_rel = {(r.objects[0], r.value["relation"], r.objects[1]): r for r in recs}
        assert ("person", "above", "ground") in by_rel and ("person", "on", "ground") in by_rel and ("cup", "in", "hand") in by_rel
        above, on, cup = by_rel[("person", "above", "ground")], by_rel[("person", "on", "ground")], by_rel[("cup", "in", "hand")]
        assert above.t_s == 0.0 and above.value["holds_s"][0][1] == pytest.approx(0.9, abs=0.1)
        assert on.t_s == pytest.approx(1.0, abs=0.1) and on.value["holds_s"][-1][1] == pytest.approx(2.9, abs=0.1)
        assert cup.t_s == pytest.approx(2.33, abs=0.1)
        assert recs[0] is above and "above" in ev.render_records(recs)      # ordered by onset, readable

    def test_provider_evidence_for_a_semantic_check_contains_the_early_relation(self, tmp_path):
        """The reviewer's probe: `person above ground` (frames 30-59) vanished from the Verifier's evidence."""
        from evaluation.agentic import evidence as ev
        from evaluation.agentic.controller import EvidenceProvider
        sc, orig, gen = TestIndependentFutureBounds()._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        check = _semantic_check("scene_graph_set_f1", "E", ["scene_graph_builder", "contact_detector"])
        ctx = build_check_context(base, check)
        provider = EvidenceProvider(frame_source=None)
        recs = provider.records(ctx, check, "orig")
        text = ev.render_records(recs, max_chars=100000)
        sg = [r for r in recs if r.tool == "scene_graph_builder"]
        rels = {(r.objects[0], r.value["relation"], r.objects[1]) for r in sg}
        assert ("person", "above", "ground") in rels                       # the early relation (frames 30-59)
        assert ("cup", "in", "hand") in rels                                # the late relation (frames 100-119)
        assert "above" in text and "from 0.00s" in text and "2.9" in text  # with timestamps, whole future
        assert not any("No scene-graph" in str(r.value) for r in recs)    # the one-state summariser is not used
        # the generation's evidence covers ITS whole future too
        g_rels = {(r.objects[0], r.value["relation"], r.objects[1]) for r in provider.records(ctx, check, "gen")
                  if r.tool == "scene_graph_builder"}
        assert ("person", "above", "ground") in g_rels and ("cup", "in", "hand") in g_rels

    def test_detail_checks_keep_the_state_summary(self, tmp_path, monkeypatch):
        import anticipation.common.tools_io as tio
        from evaluation.agentic.controller import EvidenceProvider
        sc, orig, gen = TestIndependentFutureBounds()._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        det = Check(id="d", phenomenon="p", construct=RF, metric="scene_graph_triple_f1", axis="E", scope="set",
                    window=Window(start_s=0.0, end_s=1.0), tools=["scene_graph_builder"], level=LEVEL_DYNAMICS,
                    alignment_policy="warp")
        called = {}
        real = tio.summarize_tools_for_frames
        monkeypatch.setattr(tio, "summarize_tools_for_frames",
                            lambda d, t, f: called.setdefault("tools", list(t)) and real(d, t, f))
        EvidenceProvider(frame_source=None).records(build_check_context(base, det), det, "orig")
        assert called["tools"] == ["scene_graph_builder"]
