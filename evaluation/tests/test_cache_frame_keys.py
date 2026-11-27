"""Frame-key normalisation (setup/AGENTIC_EVALUATION.md, tenth review).

Caches in this project use three key conventions; the evaluator windows in native frames, so two of
them address the wrong frames. `scoring.cache_keys` detects and repairs them, and refuses to guess.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.scoring import cache_keys as CK


def _scaled(n=122, k=4):
    """The legacy seek-based writer: entry i*k holds native frame i."""
    return {"num_frames": n,
            "frame_contacts": {str(i * k): {"pair": f"f{i}"} for i in range(n)},
            "contact_events": [{"pair": ["a_0", "b_1"], "start_frame": 80, "end_frame": 120,
                                "duration_frames": 41}]}


def _positional(n=31, k=4):
    """The current writer: entry i holds native frame i*k."""
    return {"num_frames": n,
            "frame_graphs": {str(i): {"edges": []} for i in range(n)}}


def _native(n=122):
    return {"num_frames": n, "frame_contacts": {str(i): {} for i in range(n)}}


class TestDetection:
    def test_scaled_keys_are_detected_and_divided(self):
        data = _scaled(122, 4)
        conv, scale = CK.detect_convention(data, interval=4, native_frames=122)
        assert (conv, scale) == (CK.CONVENTION_SCALED, 4)
        out = CK.remap(data, conv, scale)
        keys = sorted(int(x) for x in out["frame_contacts"])
        assert keys == list(range(122))                      # native indices, densely covered
        ev = out["contact_events"][0]
        assert (ev["start_frame"], ev["end_frame"]) == (20, 30)
        assert ev["duration_frames"] == 10
        assert out["_frame_keys"]["convention"] == CK.CONVENTION_SCALED

    def test_positional_keys_are_detected_and_multiplied(self):
        data = _positional(31, 4)
        conv, scale = CK.detect_convention(data, interval=4, native_frames=122)
        assert (conv, scale) == (CK.CONVENTION_POSITIONAL, 4)
        out = CK.remap(data, conv, scale)
        assert sorted(int(x) for x in out["frame_graphs"]) == [4 * i for i in range(31)]

    def test_native_keys_are_left_alone(self):
        data = _native(122)
        conv, scale = CK.detect_convention(data, interval=1, native_frames=122)
        assert conv == CK.CONVENTION_NATIVE
        assert CK.remap(data, conv, scale) is data

    def test_an_unrecognised_layout_is_not_guessed(self):
        data = {"num_frames": 50, "frame_contacts": {str(i): {} for i in (0, 7, 13, 400, 999)}}
        conv, _ = CK.detect_convention(data, interval=4, native_frames=50)
        assert conv == CK.CONVENTION_UNKNOWN

    def test_empty_and_tiny_caches_are_safe(self):
        for data in ({}, {"num_frames": 0}, {"frame_contacts": {}}, {"frame_contacts": {"0": {}}}):
            conv, scale = CK.detect_convention(data, interval=4, native_frames=10)
            assert conv in (CK.CONVENTION_NATIVE, CK.CONVENTION_UNKNOWN)
            CK.remap(data, conv, scale)


class TestContextIntegration:
    """The 8714 shape: a post-PNR window must read post-PNR frames once normalisation is on."""

    def _ctx(self, tmp_path, normalise):
        from evaluation.scoring.context import build_context
        from evaluation.tests.agentic_fixtures import Scene, write_cache
        sc = Scene(tmp_path / "cache", n_orig=122, pnr=79, n_gen=120, gen_start=0)
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("gen_a", sc.default_tracks(generated=True))
        # the legacy layout carries `frame_interval: 4` in its metadata while holding one entry per frame
        write_cache(orig, "contact_detector", _scaled(122, 4), meta={"frame_interval": 4})
        write_cache(gen, "contact_detector", _scaled(120, 4), meta={"frame_interval": 4})
        ctx = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        ctx.normalise_frame_keys = normalise
        return ctx

    def test_window_addresses_the_future_only_after_normalisation(self, tmp_path):
        raw = self._ctx(tmp_path, False)
        lo, hi = raw.align.frame_bounds("orig")
        keys_raw = [int(k) for k in raw.orig("contact_detector")["frame_contacts"] if lo <= int(k) < hi]
        assert keys_raw and max(keys_raw) <= 121                    # keys 80..120 = pre-PNR frames 20..30
        assert len(keys_raw) < (hi - lo)                            # and only a quarter of them exist

        fixed = self._ctx(tmp_path, True)
        keys_fixed = [int(k) for k in fixed.orig("contact_detector")["frame_contacts"] if lo <= int(k) < hi]
        assert keys_fixed == list(range(lo, hi))                    # every post-PNR frame is present
        assert fixed.frame_keys_report["orig:contact_detector"]["convention"] == CK.CONVENTION_SCALED

    def test_unrecognised_layout_becomes_missing_evidence(self, tmp_path):
        ctx = self._ctx(tmp_path, True)
        from evaluation.tests.agentic_fixtures import write_cache
        write_cache(ctx.orig_dir, "contact_detector",
                    {"num_frames": 122, "frame_contacts": {str(i): {} for i in (0, 3, 9, 900)}},
                    meta={"frame_interval": 4})
        ctx._orig_cache.pop("contact_detector", None)
        assert "frame_keys_unrecognised" in (ctx.orig("contact_detector").get("error") or "")


class TestRealCacheShapes:
    """The five layouts actually found on disk (OOPS 8714 / 2447 and the well-formed fixtures)."""

    @pytest.mark.parametrize("label,data,interval,native,want", [
        # the legacy seek-based writer: one entry per frame under 4x keys, no declared interval
        ("legacy_full", {"frame_contacts": {str(4 * i): {} for i in range(122)}}, 1, 122, (CK.CONVENTION_SCALED, 4)),
        # same writer, VFR decode truncated at 88 of 152 frames — still repairable, partial coverage
        ("legacy_truncated", {"frame_contacts": {str(4 * i): {} for i in range(88)}}, 1, 152, (CK.CONVENTION_SCALED, 4)),
        # a well-formed cache sampled every 4th frame: about native/4 entries, keys inside the clip
        ("sparse_native", {"frame_contacts": {str(4 * i): {} for i in range(31)}}, 4, 122, (CK.CONVENTION_NATIVE, 1)),
        ("dense_native", {"frame_contacts": {str(i): {} for i in range(122)}}, 1, 122, (CK.CONVENTION_NATIVE, 1)),
        ("positional", {"frame_graphs": {str(i): {} for i in range(31)}}, 4, 122, (CK.CONVENTION_POSITIONAL, 4)),
    ])
    def test_detection(self, label, data, interval, native, want):
        assert CK.detect_convention(data, interval, native) == want, label

    def test_stride_is_inferred_when_metadata_declares_none(self):
        """The contact and scene-graph caches carry no `frame_interval`, so the keys must speak."""
        data = {"frame_contacts": {str(4 * i): {} for i in range(122)}}
        conv, scale = CK.detect_convention(data, interval=1, native_frames=122)
        assert (conv, scale) == (CK.CONVENTION_SCALED, 4)
        out = CK.remap(data, conv, scale)
        assert sorted(int(k) for k in out["frame_contacts"]) == list(range(122))
