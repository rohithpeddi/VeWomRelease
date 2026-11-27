"""Regression tests for the sixth implementation review (2026-09-16, three tempo findings on §5.6).

1. semantic metrics must examine EACH side's complete future (a faster, shorter generation must not
   truncate the original's relation / event sets);
2. warped dynamics metrics must express generated motion on the original clock (a 2x slowdown with a
   correct warp is not a speed error);
3. the CLIP path-tempo bound is on elapsed seconds, not feature-row counts (sampling density is not tempo).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import execute_check
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, LEVEL_DYNAMICS, LEVEL_SEMANTIC, RF, ST_OBSERVED, TEMPO_ESTIMATED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.agentic.tempo import estimate_tempo, warp_knots
from evaluation.scoring.alignment import AlignmentSpec
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, write_cache
from evaluation.tests.test_agentic_semantic import (
    ORIG_EDGES, ORIG_EVENTS, _clip, _contacts, _feat, _graphs, _map_edges, _map_events, semantic_scene, tracks_at_tempo,
)


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _rec(check):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES, ceiling=1.0,
                             floor_value=0.0, selected_floor="floor_mismatch", span=1.0)


def _semantic_check(metric, axis, tools):
    return Check(id="c", phenomenon="p", construct=RF, metric=metric, axis=axis, scope="set" if axis == "E" else "global",
                 window=Window(start_s=None, full=True), temporal_support="whole_clip", tools=tools, min_samples=1,
                 level=LEVEL_SEMANTIC, alignment_policy="set")


def _run(base, check, manifests):
    return apply_status(check, execute_check(build_check_context(base, check), check, _rec(check), manifests))


# ---------------------------------------------------------------------------
# 1. independent future bounds
# ---------------------------------------------------------------------------

LATE_EDGE = (("cup", "in", "hand"), 100, 120)                    # 2.33 s after the PNR: only a full future has it
LATE_EVENT = (["cup_0", "hand_0"], 100, 110)


class TestIndependentFutureBounds:
    def _scene(self, tmp_path):
        """Original with a late relation + event; a 2x FASTER generation that is only 1.5 s long (55 frames)."""
        sc = Scene(tmp_path / "cache")
        edges, events = ORIG_EDGES + [LATE_EDGE], ORIG_EVENTS + [LATE_EVENT]
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, events), "scene_graph_builder": _graphs(sc.n_orig, edges)})
        _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / sc.fps)
        short = Scene(tmp_path / "cache", n_gen=55)                  # 10 context + 45 future frames = 1.5 s
        gen = short.video("gen_fast_short", tracks_at_tempo(short, 0.5),
                          extra={"contact_detector": _contacts(short.n_gen, _map_events(short, 0.5, events)),
                                 "scene_graph_builder": _graphs(short.n_gen, _map_edges(short, 0.5, edges))})
        _clip(gen, short.n_gen, lambda f: (f - short.gen_start) / (sc.fps * 0.5))
        return sc, orig, gen

    def test_shared_duration_window_would_truncate_the_original(self, tmp_path):
        sc, orig, gen = self._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        assert base.align.frame_bounds("orig") == (30, 75)            # the reviewer's probe: 1.5 s of a 3 s future
        base.align.independent_bounds = True
        assert base.align.frame_bounds("orig") == (30, 120) and base.align.frame_bounds("gen") == (10, 55)

    def test_semantic_sets_see_the_whole_original_future(self, tmp_path, manifests):
        sc, orig, gen = self._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        g = _run(base, _semantic_check("scene_graph_set_f1", "E", ["scene_graph_builder"]), manifests)
        assert g.status == ST_OBSERVED and g.value == pytest.approx(1.0), (g.reason, g.detail)   # was 0.667
        assert g.detail["num_orig_graphs"] == 90                                              # the full 3 s
        e = _run(base, _semantic_check("event_set_recall", "E", ["contact_detector"]), manifests)
        assert e.status == ST_OBSERVED and e.value == pytest.approx(1.0) and e.detail["num_orig_pairs"] == 3
        assert e.samples == 3                                                                 # all original events counted
        c = _run(base, _semantic_check("clip_trajectory_dtw", "B", ["clip_extractor"]), manifests)
        assert c.status == ST_OBSERVED and c.value > 0.97 and c.detail["num_orig_rows"] == 90
        assert c.detail["path_tempo_ratio"] == pytest.approx(0.5, abs=0.1)

    def test_tempo_estimate_uses_the_full_original(self, tmp_path, manifests):
        sc, orig, gen = self._scene(tmp_path)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        est = estimate_tempo(base, manifests.tempo_cfg())
        assert est.status == TEMPO_ESTIMATED and est.ratio == pytest.approx(0.5, abs=0.1), est
        assert est.knots[-1][0] > 2.5                                 # the warp reaches the end of the original
        assert not base.align.independent_bounds                     # the caller's context is left untouched


# ---------------------------------------------------------------------------
# 2. warped dynamics metrics on the original clock
# ---------------------------------------------------------------------------


def _motion(sc: Scene, ratio: float, generated: bool) -> Dict:
    """motion_estimator cache: per-frame velocities in px/s on the video's NATIVE clock."""
    n = sc.n_gen if generated else sc.n_orig
    start = sc.gen_start if generated else sc.pnr
    per_frame = np.array([2.0, 3.0]) / ratio                         # px per native frame (person_3 in tracks_at_tempo)
    vel = [([0.0, 0.0] if f < start else list(per_frame * sc.fps)) for f in range(n)]
    return {"num_frames": n, "object_motion": {"person_3": {"label": "person", "velocities": vel}}}


class TestWarpedMotionOnTheOriginalClock:
    def _pair(self, tmp_path, ratio):
        sc = Scene(tmp_path / "cache")
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS), "motion_estimator": _motion(sc, 1.0, False)})
        _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / sc.fps)
        gen = sc.video("gen_slow", tracks_at_tempo(sc, ratio),
                       extra={"contact_detector": _contacts(sc.n_gen, _map_events(sc, ratio)), "motion_estimator": _motion(sc, ratio, True)})
        _clip(gen, sc.n_gen, lambda f: (f - sc.gen_start) / (sc.fps * ratio))
        return sc, orig, gen

    def _check(self, metric):
        return Check(id="c", phenomenon="p", construct=RF, metric=metric, axis="D", scope="instance", objects=[["person_3"]],
                     window=Window(start_s=0.3, end_s=1.2), temporal_support="window_with_context", context_before_s=0.5,
                     context_after_s=0.2, tools=["object_tracker", "motion_estimator"], min_samples=6,
                     level=LEVEL_DYNAMICS, alignment_policy="warp")

    def test_two_x_slowdown_with_a_correct_warp_is_not_a_speed_error(self, tmp_path, manifests):
        import copy
        sc, orig, gen = self._pair(tmp_path, 2.0)
        base = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        est = estimate_tempo(base, manifests.tempo_cfg())
        assert est.usable and est.ratio == pytest.approx(2.0, abs=0.2)
        warped = copy.copy(base)
        warped.align = base.align.with_warp(warp_knots(est))
        assert warped.align.tempo_ratio == pytest.approx(2.0, abs=0.2)
        # strict: the reviewer's numbers — exp(-0.5) and a mean-speed ratio of 0.5
        strict_speed = _run(base, self._check("speed_mae"), manifests)
        strict_path = _run(base, self._check("path_length_ratio"), manifests)
        assert strict_speed.value == pytest.approx(0.607, abs=0.02) and strict_path.value == pytest.approx(0.5, abs=0.02)
        # warped: generated px/s rescaled to the original clock
        for metric in ("speed_mae", "path_length_ratio", "accel_mae"):     # (a constant profile has no correlation)
            r = _run(warped, self._check(metric), manifests)
            assert r.status == ST_OBSERVED, (metric, r.reason)
            assert r.value == pytest.approx(1.0, abs=0.02), (metric, r.value, r.detail)
        assert _run(warped, self._check("path_length_ratio"), manifests).detail["tempo_ratio"] == pytest.approx(2.0, abs=0.2)

    def test_tempo_ratio_is_one_without_a_warp(self):
        spec = AlignmentSpec(pnr_frame=30, orig_fps=30.0, gen_fps=30.0, orig_num_frames=120, gen_num_frames=100, gen_start=10)
        assert spec.tempo_ratio == 1.0
        assert spec.with_warp([(0.0, 0.0), (1.0, 0.5)]).tempo_ratio == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. sampling density is not tempo
# ---------------------------------------------------------------------------


class TestPathTempoInSeconds:
    def test_sparser_feature_sampling_on_one_side_is_not_a_tempo(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        # re-extract the original's CLIP features every 3rd frame (10 rows/s against the generation's 30)
        rows = list(range(0, sc.n_orig, 3))
        feats = np.stack([_feat((f - sc.pnr) / sc.fps) for f in rows]).astype(np.float32)
        np.save(seg.orig_dir / "clip_features" / "features.npy", feats)
        write_cache(seg.orig_dir, "clip_extractor", {"num_frames": sc.n_orig, "frame_interval": 3, "embed_dim": 8})
        base = build_context(seg.stem, seg.orig_dir, cands["same"], sc.seg_meta, sc.fps)
        r = _run(base, _semantic_check("clip_trajectory_dtw", "B", ["clip_extractor"]), manifests)
        assert r.status == ST_OBSERVED, r.reason                          # was path_tempo_out_of_range:3.00
        assert r.value > 0.97 and r.detail["path_tempo_ratio"] == pytest.approx(1.0, abs=0.15)
        assert r.detail["num_orig_rows"] == 30 and r.detail["num_gen_rows"] == 90
        est = estimate_tempo(base, manifests.tempo_cfg())
        assert est.status == TEMPO_ESTIMATED and est.ratio == pytest.approx(1.0, abs=0.15)
