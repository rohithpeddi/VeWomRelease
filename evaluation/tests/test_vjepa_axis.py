"""Tests for axis K (V-JEPA 2 embedding distance) — numpy-only, no torch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.scoring import axis_k_vjepa
from evaluation.scoring.context import build_context

SEG = {"pnr_frame_relative": 30, "fps": 30.0}
ALIGN_FUTURE = {"comparison_mode": "future_only", "gen_start": 0,
                "gen_fps": 30.0, "exact": True}


def _unit(d: int, hot: int) -> np.ndarray:
    v = np.zeros(d, dtype=np.float32)
    v[hot] = 1.0
    return v


def _write_vjepa_cache(video_dir: Path, feats: np.ndarray, starts,
                       window_size=8, window_stride=4, frame_interval=1):
    feat_dir = video_dir / "vjepa2_features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(feat_dir / "features.npy"), feats.astype(np.float32))
    data = {
        "num_windows": int(feats.shape[0]),
        "embed_dim": int(feats.shape[1]),
        "frame_interval": frame_interval,
        "window_size": window_size,
        "window_stride": window_stride,
        "window_start_rows": list(starts),
        "features_path": str(feat_dir / "features.npy"),
    }
    (video_dir / "vjepa2_extractor.json").write_text(
        json.dumps({"tool_name": "vjepa2_extractor", "video_id": "t",
                    "data": data, "metadata": {"frame_interval": frame_interval}}),
        encoding="utf-8",
    )


def _make_ctx(tmp_path: Path, orig_feats=None, gen_feats=None,
              orig_starts=None, gen_starts=None, align=None, seg=None,
              orig_offset_rows=0):
    orig_dir = tmp_path / "orig"
    gen_dir = tmp_path / "gen"
    orig_dir.mkdir()
    gen_dir.mkdir()
    for d in (orig_dir, gen_dir):
        (d / "object_detector.json").write_text(
            json.dumps({"tool_name": "object_detector", "video_id": "t",
                        "data": {"frame_detections": {}, "num_frames": 120},
                        "metadata": {"frame_interval": 1}}),
            encoding="utf-8",
        )
    if orig_feats is not None:
        _write_vjepa_cache(orig_dir, orig_feats, orig_starts)
    if gen_feats is not None:
        _write_vjepa_cache(gen_dir, gen_feats, gen_starts)
    (gen_dir / "alignment.json").write_text(
        json.dumps(align or ALIGN_FUTURE), encoding="utf-8",
    )
    return build_context("t", orig_dir, gen_dir, seg or SEG, 30.0)


class TestAxisK:
    def test_identical_future_windows_score_one(self, tmp_path):
        # Original windows start at rows 30, 34, ... (post-PNR);
        # generated windows at rows 0, 4, ... — same times after PNR
        # (gen_start=0 means gen frame 0 == PNR frame).
        d = 16
        n = 5
        feats = np.stack([_unit(d, i) for i in range(n)])
        o_starts = [30 + 4 * w for w in range(n)]
        g_starts = [4 * w for w in range(n)]
        ctx = _make_ctx(tmp_path, feats, feats.copy(), o_starts, g_starts)
        m = axis_k_vjepa.compute(ctx)
        assert m["vjepa2_similarity"]["score"] == pytest.approx(1.0)
        assert m["vjepa2_similarity"]["num_matched_windows"] == n
        assert m["vjepa2_global_distance"]["score"] == pytest.approx(1.0)
        assert m["vjepa2_horizon_auc"]["score"] == pytest.approx(1.0)

    def test_orthogonal_tail_decays_horizon(self, tmp_path):
        d = 16
        n = 6
        orig = np.stack([_unit(d, 0)] * n)
        gen = np.stack(
            [_unit(d, 0)] * 3 + [_unit(d, 1)] * 3  # diverges halfway
        )
        o_starts = [30 + 4 * w for w in range(n)]
        g_starts = [4 * w for w in range(n)]
        ctx = _make_ctx(tmp_path, orig, gen, o_starts, g_starts)
        m = axis_k_vjepa.compute(ctx)
        assert m["vjepa2_similarity"]["score"] == pytest.approx(0.5)
        # Early horizons stay perfect, the full window reflects the drop.
        per_h = m["vjepa2_horizon_auc"]["per_horizon"]
        assert per_h["full"]["mean"] == pytest.approx(0.5)
        assert m["vjepa2_horizon_auc"]["score"] < 1.0

    def test_all_none_without_cache(self, tmp_path):
        ctx = _make_ctx(tmp_path)  # neither side has a vjepa2 cache
        m = axis_k_vjepa.compute(ctx)
        assert all(entry["score"] is None for entry in m.values())

    def test_one_side_missing_is_none(self, tmp_path):
        d = 8
        feats = np.stack([_unit(d, 0)] * 3)
        ctx = _make_ctx(tmp_path, orig_feats=feats, orig_starts=[30, 34, 38])
        m = axis_k_vjepa.compute(ctx)
        assert m["vjepa2_similarity"]["score"] is None

    def test_future_only_excludes_context_windows(self, tmp_path):
        # gen_start=30: generated rows 0..29 are copied context. Windows
        # centered in the context must not match; only future windows do.
        d = 8
        orig = np.stack([_unit(d, 0)] * 4)
        o_starts = [30 + 4 * w for w in range(4)]
        # Generated: 4 context windows (orthogonal — copies would match
        # pre-PNR originals, which are excluded anyway) + 4 future ones.
        gen = np.stack([_unit(d, 1)] * 4 + [_unit(d, 0)] * 4)
        g_starts = [4 * w for w in range(4)] + [30 + 4 * w for w in range(4)]
        align = {"comparison_mode": "future_only", "gen_start": 30,
                 "gen_fps": 30.0, "exact": True}
        ctx = _make_ctx(tmp_path, orig, gen, o_starts, g_starts, align=align)
        m = axis_k_vjepa.compute(ctx)
        assert m["vjepa2_similarity"]["num_matched_windows"] == 4
        assert m["vjepa2_similarity"]["score"] == pytest.approx(1.0)
        assert m["vjepa2_global_distance"]["score"] == pytest.approx(1.0)

    def test_full_video_matches_everything(self, tmp_path):
        d = 8
        n = 6
        feats = np.stack([_unit(d, w % d) for w in range(n)])
        starts = [4 * w for w in range(n)]
        align = {"comparison_mode": "full_video", "gen_start": 0,
                 "gen_fps": 30.0, "exact": True}
        ctx = _make_ctx(tmp_path, feats, feats.copy(), starts, starts,
                        align=align)
        m = axis_k_vjepa.compute(ctx)
        # All windows (pre- and post-PNR) match in full_video mode.
        assert m["vjepa2_similarity"]["num_matched_windows"] == n
        assert m["vjepa2_similarity"]["score"] == pytest.approx(1.0)

    def test_embed_dim_mismatch_is_none(self, tmp_path):
        orig = np.stack([_unit(8, 0)] * 3)
        gen = np.stack([_unit(16, 0)] * 3)
        ctx = _make_ctx(tmp_path, orig, gen, [30, 34, 38], [0, 4, 8])
        m = axis_k_vjepa.compute(ctx)
        assert all(entry["score"] is None for entry in m.values())


class TestWindowTimes:
    def test_window_center_time_mapping(self, tmp_path):
        # window_size=8, interval=1, orig fps 30: a window starting at
        # row 30 is centered at native frame 34 → (34-30)/30 s after PNR.
        d = 4
        feats = np.stack([_unit(d, 0)])
        ctx = _make_ctx(tmp_path, feats, feats.copy(), [30], [0])
        o_feats, o_times = axis_k_vjepa._window_times(ctx, "orig")
        g_feats, g_times = axis_k_vjepa._window_times(ctx, "gen")
        assert o_times[0] == pytest.approx((30 + 4 - 30) / 30.0)
        assert g_times[0] == pytest.approx(4 / 30.0)
