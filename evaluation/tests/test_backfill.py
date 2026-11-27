"""Tests for scripts/backfill_alignment_metadata.py and the sidecar contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.backfill_alignment_metadata import (
    backfill_guided,
    backfill_i2v,
    backfill_runninghub,
    backfill_v2v,
    inject_into_caches,
)
from scripts.generation_alignment import (
    MODE_FULL_VIDEO,
    MODE_FUTURE_ONLY,
    build_align_meta,
    expected_context_frames,
    read_align_sidecar,
    sidecar_path,
    write_align_sidecar,
)


def _write_segment_meta(root: Path, stem: str, pnr: int = 30, fps: float = 30.0):
    seg = root / stem
    seg.mkdir(parents=True, exist_ok=True)
    (seg / "metadata.json").write_text(
        json.dumps({"pnr_frame_relative": pnr, "fps": fps}), encoding="utf-8"
    )


class TestSidecar:
    def test_roundtrip(self, tmp_path):
        video = tmp_path / "seg0.mp4"
        video.write_bytes(b"x")
        meta = build_align_meta(
            stem="seg0", comparison_mode=MODE_FUTURE_ONLY, gen_start=17,
            gen_fps=16.0, orig_fps=30.0, pnr_frame_relative=42, source="v2v",
        )
        path = write_align_sidecar(video, meta)
        assert path == sidecar_path(video)
        loaded = read_align_sidecar(video)
        assert loaded["gen_start"] == 17
        assert loaded["comparison_mode"] == MODE_FUTURE_ONLY
        assert loaded["exact"] is True

    def test_full_video_requires_zero_gen_start(self):
        with pytest.raises(ValueError):
            build_align_meta(
                stem="s", comparison_mode=MODE_FULL_VIDEO, gen_start=5,
                gen_fps=None, orig_fps=None, pnr_frame_relative=None,
                source="runninghub:wan2.7",
            )

    def test_expected_context_frames_matches_resample(self):
        # Mirrors _resample_frames_to_fps: 61 frames @30fps → 16fps ≈ 33.
        assert expected_context_frames(61, 30.0, 16.0) == round(61 / 30 * 16)
        # No resample when gen fps >= orig fps.
        assert expected_context_frames(61, 30.0, 30.0) == 61
        assert expected_context_frames(0, 30.0, 16.0) == 0
        assert expected_context_frames(3, 30.0, 1.0) == 2  # floor of 2 kept


class TestBackfillV2V:
    def test_uses_manifest_context_frames(self, tmp_path):
        segments = tmp_path / "segments"
        _write_segment_meta(segments, "vid_seg0", pnr=42, fps=29.97)
        out = tmp_path / "out" / "vid_seg0.mp4"
        out.parent.mkdir(parents=True)
        out.write_bytes(b"x")
        manifest = tmp_path / "v2v_generation_manifest.json"
        manifest.write_text(json.dumps([{
            "dataset": "oops", "output_path": str(out),
            "context_frames": 23, "gen_frames": 40,
            "fps": 29.97, "generation_fps": 16.0,
        }]), encoding="utf-8")
        records = backfill_v2v(manifest, segments, geometry=False)
        assert len(records) == 1
        meta = records[0]["meta"]
        assert meta["comparison_mode"] == MODE_FUTURE_ONLY
        assert meta["gen_start"] == 23
        assert meta["gen_fps"] == 16.0
        assert meta["pnr_frame_relative"] == 42
        assert meta["exact"] is True

    def test_missing_context_is_inexact(self, tmp_path):
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps([{
            "dataset": "oops", "output_path": str(tmp_path / "v.mp4"),
            "fps": 30.0, "generation_fps": 16.0,
        }]), encoding="utf-8")
        records = backfill_v2v(manifest, None, geometry=False)
        assert records[0]["meta"]["exact"] is False


class TestBackfillI2V:
    def test_recomputes_from_pnr(self, tmp_path):
        segments = tmp_path / "segments"
        _write_segment_meta(segments, "vid_seg1", pnr=25, fps=30.0)
        manifest = tmp_path / "generation_manifest.json"
        manifest.write_text(json.dumps([{
            "dataset": "oops",
            "output_path": str(tmp_path / "vid_seg1.mp4"),  # doesn't exist
            "total_num_frames": 60, "fps": 30.0,
        }]), encoding="utf-8")
        records = backfill_i2v(manifest, segments, geometry=False)
        meta = records[0]["meta"]
        # I2V prepends frames 0..pnr inclusive at segment fps.
        assert meta["gen_start"] == 26
        assert meta["gen_fps"] == 30.0
        assert meta["exact"] is True


class TestBackfillGuided:
    def test_recomputes_resampled_gen_start(self, tmp_path):
        # Guided outputs prepend the pre-PNR context resampled to 16 fps:
        # pnr=42 @30fps → 43 context frames → round(43/30*16) = 23.
        segments = tmp_path / "frames"
        _write_segment_meta(segments / "oops", "vid_seg0", pnr=42, fps=30.0)
        outputs = tmp_path / "paper_ablation" / "cond" / "var" / "1" / "oops"
        outputs.mkdir(parents=True)
        (outputs / "vid_seg0.mp4").write_bytes(b"x")
        records = backfill_guided(
            tmp_path / "paper_ablation", segments, geometry=False,
            gen_fps=16.0,
        )
        assert len(records) == 1
        meta = records[0]["meta"]
        assert meta["comparison_mode"] == MODE_FUTURE_ONLY
        assert meta["gen_start"] == round(43 / 30 * 16)
        assert meta["gen_fps"] == 16.0
        assert meta["orig_fps"] == 30.0
        assert meta["pnr_frame_relative"] == 42
        assert meta["exact"] is True

    def test_missing_metadata_is_inexact(self, tmp_path):
        outputs = tmp_path / "out" / "oops"
        outputs.mkdir(parents=True)
        (outputs / "chunk_000.mp4").write_bytes(b"x")
        records = backfill_guided(tmp_path / "out", None, geometry=False)
        assert records[0]["meta"]["exact"] is False
        assert records[0]["meta"]["gen_start"] == 0


class TestBackfillRunningHub:
    def test_full_video_mode(self, tmp_path):
        segments = tmp_path / "segments"
        _write_segment_meta(
            segments / "oops", "vid_seg0_1p000_3p000", pnr=30, fps=30.0
        )
        outputs = tmp_path / "outputs" / "oops"
        outputs.mkdir(parents=True)
        (outputs / "vid_seg0_1p000_3p000__ext5s.mp4").write_bytes(b"x")
        records = backfill_runninghub(
            tmp_path / "outputs", segments, geometry=False,
        )
        assert len(records) == 1
        meta = records[0]["meta"]
        assert meta["comparison_mode"] == MODE_FULL_VIDEO
        assert meta["gen_start"] == 0
        assert meta["stem"] == "vid_seg0_1p000_3p000"
        assert meta["pnr_frame_relative"] == 30


class TestClosedPairMatching:
    def test_seg_base_fallback_pairs_closed_stems(self):
        from evaluation.scoring.cache_io import match_pairs, seg_base_of

        # Closed clip: context-window suffix + __ext marker + hash.
        gen = "ood_oops_2494_seg0_0p040_2p433__ext7s_8942a68a"
        # Original cache: full-segment window + hash + _original suffix.
        orig = "ood_oops_2494_seg0_0p040_3p445_1b2c3d4e_original"
        assert seg_base_of(gen) == "ood_oops_2494_seg0"
        assert seg_base_of(orig) == "ood_oops_2494_seg0"
        pairs = match_pairs([orig], [gen])
        assert pairs == [(orig, gen)]

    def test_exact_match_still_preferred(self):
        from evaluation.scoring.cache_io import match_pairs

        orig = ["vid_seg0_1p0_2p0_aaaaaaaa_original",
                "vid_seg1_3p0_4p0_aaaaaaaa_original"]
        gen = ["vid_seg0_1p0_2p0_bbbbbbbb_gen_1",
               "vid_seg1_9p9_9p9__ext5s_cccccccc"]
        pairs = match_pairs(orig, gen)
        # seg0 pairs exactly; seg1 pairs via the seg-base fallback.
        assert ("vid_seg0_1p0_2p0_aaaaaaaa_original",
                "vid_seg0_1p0_2p0_bbbbbbbb_gen_1") in pairs
        assert ("vid_seg1_3p0_4p0_aaaaaaaa_original",
                "vid_seg1_9p9_9p9__ext5s_cccccccc") in pairs
        assert len(pairs) == 2


class TestInjectIntoCaches:
    def test_matches_by_stem(self, tmp_path):
        cache = tmp_path / "cache"
        vid_dir = cache / "vid_seg0_a1b2c3d4_gen_1"
        vid_dir.mkdir(parents=True)
        (vid_dir / "object_detector.json").write_text("{}", encoding="utf-8")
        other = cache / "vid_seg0_a1b2c3d4_original"
        other.mkdir()
        (other / "object_detector.json").write_text("{}", encoding="utf-8")

        meta = build_align_meta(
            stem="vid_seg0", comparison_mode=MODE_FUTURE_ONLY, gen_start=10,
            gen_fps=16.0, orig_fps=30.0, pnr_frame_relative=20, source="v2v",
        )
        records = [{"meta": meta, "output_path": tmp_path / "missing.mp4"}]
        n = inject_into_caches(records, cache, dry_run=False)
        assert n == 1  # only the generated dir, never *_original
        written = json.loads(
            (vid_dir / "alignment.json").read_text(encoding="utf-8")
        )
        assert written["gen_start"] == 10
        assert not (other / "alignment.json").exists()

    def test_dry_run_writes_nothing(self, tmp_path):
        cache = tmp_path / "cache"
        vid_dir = cache / "vid_seg0_a1b2c3d4_gen_1"
        vid_dir.mkdir(parents=True)
        (vid_dir / "object_detector.json").write_text("{}", encoding="utf-8")
        meta = build_align_meta(
            stem="vid_seg0", comparison_mode=MODE_FUTURE_ONLY, gen_start=1,
            gen_fps=16.0, orig_fps=30.0, pnr_frame_relative=2, source="v2v",
        )
        n = inject_into_caches(
            [{"meta": meta, "output_path": tmp_path / "x.mp4"}],
            cache, dry_run=True,
        )
        assert n == 1
        assert not (vid_dir / "alignment.json").exists()
