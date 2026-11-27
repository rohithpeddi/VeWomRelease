"""Single-generation pair-discovery tests for run_scoring."""

from pathlib import Path

import pytest

from evaluation.run_scoring import discover_pairs


def _cache_dir(root: Path, video_id: str) -> None:
    d = root / video_id
    d.mkdir()
    (d / "object_detector.json").write_text("{}", encoding="utf-8")


def test_duplicate_generations_require_iteration(tmp_path):
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_original")
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_gen_1")
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_gen_2")

    with pytest.raises(ValueError, match="exactly one generated cache"):
        discover_pairs(tmp_path, tmp_path, iteration=None)


def test_iteration_selects_one_generation(tmp_path):
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_original")
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_gen_1")
    _cache_dir(tmp_path, "vid_seg0_a1b2c3d4_gen_2")

    pairs = discover_pairs(tmp_path, tmp_path, iteration=2)

    assert pairs == [
        ("vid_seg0_a1b2c3d4_original", "vid_seg0_a1b2c3d4_gen_2")
    ]


class TestReportCompat:
    """Comparison tools must refuse incompatible score reports."""

    @staticmethod
    def _report(**over):
        base = {
            "scorer_schema_version": "3.0",
            "weights_file": "configs/evaluation/w.yaml",
            "comparison_mode": "future_only",
            "generation_protocol": {"samples_per_stem": 1},
            "provenance": {"weights_sha256": "abc", "git_sha": "s1"},
        }
        base.update(over)
        return base

    def test_matching_reports_pass(self):
        from evaluation.run_setting_comparison import check_report_compat

        check_report_compat([self._report(), self._report()])

    def test_weights_hash_mismatch_rejected(self):
        from evaluation.run_setting_comparison import check_report_compat

        other = self._report(
            provenance={"weights_sha256": "DIFFERENT", "git_sha": "s1"}
        )
        with pytest.raises(SystemExit, match="weights"):
            check_report_compat([self._report(), other])

    def test_schema_version_mismatch_rejected(self):
        from evaluation.run_setting_comparison import check_report_compat

        with pytest.raises(SystemExit, match="scorer_schema_version"):
            check_report_compat(
                [self._report(), self._report(scorer_schema_version="2.0")]
            )

    def test_comparison_mode_mismatch_rejected(self):
        from evaluation.run_setting_comparison import check_report_compat

        with pytest.raises(SystemExit, match="comparison_mode"):
            check_report_compat(
                [self._report(), self._report(comparison_mode="full_video")]
            )

    def test_git_sha_mismatch_warns_unless_strict(self):
        from evaluation.run_setting_comparison import check_report_compat

        other = self._report(
            provenance={"weights_sha256": "abc", "git_sha": "s2"}
        )
        check_report_compat([self._report(), other])  # warn only
        with pytest.raises(SystemExit, match="git revisions"):
            check_report_compat([self._report(), other], strict_git=True)
