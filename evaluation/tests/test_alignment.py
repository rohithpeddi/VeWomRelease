"""Tests for the mode-aware temporal alignment (evaluation.scoring.alignment)."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.scoring.alignment import (
    MODE_FULL_VIDEO,
    MODE_FUTURE_ONLY,
    align_flow_pairs,
    align_timestep_series,
    build_alignment,
    pair_index_arrays,
    series_start_row,
    slice_motion_post_pnr,
)

SEG_META = {"pnr_frame_relative": 30, "fps": 30.0}


def _future_only_meta(gen_start=16, gen_fps=16.0, exact=True):
    return {
        "comparison_mode": MODE_FUTURE_ONLY,
        "gen_start": gen_start,
        "gen_fps": gen_fps,
        "exact": exact,
    }


class TestFutureOnly:
    def test_gen_start_offset(self):
        spec = build_alignment(SEG_META, 120, 48, 16.0,
                               _future_only_meta(gen_start=16))
        # First pair: generated frame 16 (first future frame) ↔ PNR frame.
        assert spec.pairs[0] == (30, 16)
        assert spec.gen_start == 16
        assert spec.exact
        # 30 fps original vs 16 fps generation: k gen steps → ~1.875k orig.
        o, g = spec.pairs[8]
        assert g == 24
        assert o == 30 + round(8 * 30.0 / 16.0)

    def test_context_frames_excluded(self):
        spec = build_alignment(SEG_META, 120, 48, 16.0,
                               _future_only_meta(gen_start=16))
        assert all(g >= 16 for _, g in spec.pairs)
        assert spec.pnr_gen_frame == 16
        assert spec.orig_compare_start == 30

    def test_gen_time_anchored_at_pnr(self):
        spec = build_alignment(SEG_META, 120, 48, 16.0,
                               _future_only_meta(gen_start=16))
        assert spec.gen_time_s(16) == pytest.approx(0.0)
        assert spec.gen_time_s(32) == pytest.approx(1.0)
        assert spec.orig_time_s(30) == pytest.approx(0.0)
        assert spec.orig_time_s(60) == pytest.approx(1.0)

    def test_legacy_no_sidecar_is_inexact(self):
        spec = build_alignment(SEG_META, 120, 48, 16.0, None)
        assert not spec.exact
        assert spec.gen_start == 0
        assert spec.pairs[0] == (30, 0)  # legacy mapping preserved

    def test_missing_everything_identity_fallback(self):
        spec = build_alignment({}, 100, 50, 16.0, None)
        assert not spec.exact
        assert spec.pnr_frame == 0
        assert spec.orig_fps == 16.0


class TestFullVideo:
    def _spec(self, **kw):
        meta = {"comparison_mode": MODE_FULL_VIDEO, "gen_start": 0,
                "gen_fps": 15.0, "exact": True}
        meta.update(kw)
        return build_alignment(SEG_META, 120, 60, 16.0, meta)

    def test_whole_video_mapping(self):
        spec = self._spec()
        assert spec.pairs[0] == (0, 0)
        # 30 fps orig / 15 fps gen → orig frame = 2 × gen frame.
        assert spec.gen_to_orig(10) == 20
        assert spec.orig_compare_start == 0

    def test_pnr_gen_frame_mapped(self):
        spec = self._spec()
        # PNR at orig frame 30 → gen frame 15 at half the fps.
        assert spec.pnr_gen_frame == 15
        assert spec.gen_time_s(15) == pytest.approx(0.0)
        assert spec.gen_time_s(0) == pytest.approx(-1.0)

    def test_exact_without_pnr(self):
        # full_video pairing does not require the PNR to be known.
        spec = build_alignment(
            {"fps": 30.0},
            120, 60, 16.0,
            {"comparison_mode": MODE_FULL_VIDEO, "gen_start": 0,
             "gen_fps": 15.0, "exact": True},
        )
        assert spec.exact
        assert not spec.pnr_known


class TestSequenceHelpers:
    def _spec(self):
        return build_alignment(SEG_META, 120, 48, 16.0,
                               _future_only_meta(gen_start=16, gen_fps=15.0))

    def test_pair_index_arrays_dedup(self):
        spec = self._spec()
        o_rows, g_rows = pair_index_arrays(spec, orig_interval=2)
        assert o_rows.size == g_rows.size
        # De-dup keeps rows unique as (orig, gen) combos
        combos = list(zip(o_rows.tolist(), g_rows.tolist()))
        assert len(combos) == len(set(combos))

    def test_align_timestep_series_shapes(self):
        spec = self._spec()
        orig_arr = np.arange(120 * 2).reshape(120, 2)
        gen_arr = np.arange(48 * 2).reshape(48, 2)
        o_sel, g_sel = align_timestep_series(orig_arr, gen_arr, spec)
        assert o_sel.shape == g_sel.shape
        assert o_sel.shape[0] == len(spec.pairs)
        # First selected original row is the PNR frame.
        assert o_sel[0][0] == 30 * 2

    def test_align_flow_pairs_offsets(self):
        # Original flow entries cover the whole segment; generated entries
        # cover context+future. Matching must pair post-PNR times only.
        spec = build_alignment(
            SEG_META, 120, 48, 30.0,
            _future_only_meta(gen_start=30, gen_fps=30.0),
        )
        orig_idx = list(range(0, 119))
        gen_idx = list(range(0, 47))
        matches = align_flow_pairs(spec, orig_idx, gen_idx)
        assert matches, "expected non-empty matches"
        for i, j in matches:
            # Same fps both sides: orig entry = pnr + (gen entry - gen_start)
            assert orig_idx[i] == 30 + (gen_idx[j] - 30)

    def test_align_flow_pairs_full_video(self):
        spec = build_alignment(
            SEG_META, 120, 120, 30.0,
            {"comparison_mode": MODE_FULL_VIDEO, "gen_start": 0,
             "gen_fps": 30.0, "exact": True},
        )
        matches = align_flow_pairs(spec, list(range(100)), list(range(100)))
        assert (0, 0) in matches  # pre-PNR entries retained in full mode

    def test_series_start_row(self):
        spec = self._spec()
        assert series_start_row(spec, "orig") == 30
        assert series_start_row(spec, "gen") == 16
        assert series_start_row(spec, "orig", interval=4) == 8  # ceil(30/4)

    def test_slice_motion_post_pnr(self):
        spec = self._spec()
        motion = {
            "object_motion": {
                "cup": {"velocities": [[1, 0]] * 100, "label": "cup"},
            }
        }
        sliced = slice_motion_post_pnr(motion, spec, "orig")
        assert len(sliced["object_motion"]["cup"]["velocities"]) == 64
        # Generated side clips the prepended context.
        sliced_g = slice_motion_post_pnr(motion, spec, "gen")
        assert len(sliced_g["object_motion"]["cup"]["velocities"]) == 32

    def test_full_video_slice_is_noop(self):
        spec = build_alignment(
            SEG_META, 120, 120, 30.0,
            {"comparison_mode": MODE_FULL_VIDEO, "gen_start": 0,
             "gen_fps": 30.0, "exact": True},
        )
        motion = {"object_motion": {"cup": {"velocities": [[1, 0]] * 100}}}
        assert slice_motion_post_pnr(motion, spec, "orig") == motion
