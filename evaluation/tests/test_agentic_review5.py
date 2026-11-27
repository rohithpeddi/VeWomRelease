"""Regression tests for the fifth implementation review (2026-09-16, two sample-eligibility findings)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import count_evidence, execute_check, usable_samples
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import CAL_DISCRIMINATES, RF, ST_OBSERVED, ST_UNRESOLVED, CalibrationRecord, Check, Window
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, write_cache


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _record(check, floor=0.0, ceiling=1.0):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _vjepa(video_dir: Path, n_frames: int, window_size: int = 16, stride: int = 8, dim: int = 8, seed: int = 0) -> None:
    """A V-JEPA cache: one embedding per window, windows every ``stride`` frames."""
    starts = list(range(0, max(1, n_frames - window_size + 1), stride))
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(len(starts), dim)).astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    sub = video_dir / "vjepa2_features"                     # cache_io.load_vjepa2_features layout
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "features.npy", feats)
    write_cache(video_dir, "vjepa2_extractor", {"num_frames": n_frames, "frame_interval": 1, "window_size": window_size,
                                                "window_stride": stride, "window_start_rows": starts,
                                                "num_windows": len(starts)})


class TestVJEPAWindows:
    """Finding 1: only windows inside the selected interval are samples; matched windows drive similarity."""

    def test_matched_windows_are_the_sample_count(self):
        assert usable_samples({"num_matched_windows": 1, "num_windows": 10}, 10, "windows") == (1, "num_matched_windows")
        assert usable_samples({}, 3, "windows") == (3, "counted")

    def test_counted_windows_respect_the_interval(self, tmp_path, manifests):
        sc = Scene(tmp_path)                                    # orig 120 frames, pnr 30; gen 10 + 90, 30 fps
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        _vjepa(orig, sc.n_orig, seed=1); _vjepa(gen, sc.n_gen, seed=2)
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        # a 0.6 s interval holds at most one 16-frame window (stride 8) per side
        narrow = Check(id="c", phenomenon="p", construct=RF, metric="vjepa2_similarity", axis="K", scope="global",
                       window=Window(start_s=1.0, end_s=1.6), tools=["vjepa2_extractor"], min_samples=2)
        ctx = build_check_context(base, narrow)
        n, src = count_evidence(ctx, narrow, "windows", manifests)
        assert src == "counted_windows" and n <= 2
        res = apply_status(narrow, execute_check(ctx, narrow, _record(narrow), manifests))
        assert res.samples < 10                                 # never "every embedding in the video"
        assert res.status == ST_UNRESOLVED                      # starved, never observed and never "unavailable"
        assert res.reason.startswith(("insufficient_samples", "no_usable_evidence_in_window"))
        wide = Check(id="w", phenomenon="p", construct=RF, metric="vjepa2_similarity", axis="K", scope="global",
                     window=Window(start_s=0.0, end_s=2.5), tools=["vjepa2_extractor"], min_samples=2)
        res_w = apply_status(wide, execute_check(build_check_context(base, wide), wide, _record(wide), manifests))
        assert res_w.samples >= 2 and res_w.samples_source in ("num_matched_windows", "counted_windows")


class TestCountAgreementUnit:
    """Finding 2: count agreement compares per frame and must be eligible on frames, not objects."""

    def test_single_label_count_mae_is_frame_eligible(self, tmp_path, manifests):
        assert manifests.metric("count_mae").sample_unit == "frames"
        sc = Scene(tmp_path, n_orig=40, fps=10.0, pnr=20, gen_start=10, n_gen=30)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True))
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = Check(id="c", phenomenon="p", construct=RF, metric="count_mae", axis="C", scope="label",
                      objects=[["skateboard"]], window=Window(start_s=0.0, end_s=1.9), tools=["object_detector"], min_samples=4)
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_OBSERVED and res.value == pytest.approx(1.0)
        assert res.samples >= 4 and res.samples_source == "num_samples"
