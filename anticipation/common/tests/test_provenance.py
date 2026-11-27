"""Tests for the provenance fingerprint and fingerprint-aware skipping."""

import dataclasses
import json
from types import SimpleNamespace

from anticipation.common.provenance import (
    build_provenance,
    file_sha1,
    fingerprint_hash,
    model_artifact_sha1,
    read_fingerprint,
)
from anticipation.config import (
    ConfidenceConfig,
    DetectionConfig,
    ForecastConfig,
    FrameConfig,
    RefineConfig,
    SinglePassConfig,
    TimestampsConfig,
)


def _cfg(**refine_overrides):
    refine = RefineConfig(**refine_overrides) if refine_overrides else RefineConfig()
    return SimpleNamespace(
        refine=refine, confidence=ConfidenceConfig(), forecast=ForecastConfig(),
        frames=FrameConfig(), detection=DetectionConfig(),
        timestamps=TimestampsConfig(), single_pass=SinglePassConfig(),
        tasks=["event", "interaction", "scene_graph"], horizons=["early"],
        max_new_tokens=2048,
    )


class TestFingerprint:
    def test_stable_across_calls(self):
        assert (build_provenance(_cfg())["fingerprint"]
                == build_provenance(_cfg())["fingerprint"])

    def test_config_change_changes_fingerprint(self):
        # The exact re_agent failure mode: refine.enabled must be part of the
        # fingerprint, and the driver must fingerprint the SAME effective cfg
        # the pipeline stamps (mode_cfg_transforms).
        assert (build_provenance(_cfg())["fingerprint"]
                != build_provenance(_cfg(enabled=True))["fingerprint"])

    def test_frame_sampling_change_changes_fingerprint(self):
        cfg = _cfg()
        changed = _cfg()
        changed.frames = FrameConfig(pre_pnr_fps=5.0)
        assert (build_provenance(cfg)["fingerprint"]
                != build_provenance(changed)["fingerprint"])

    def test_generation_budget_changes_fingerprint(self):
        cfg = _cfg()
        changed = _cfg()
        changed.max_new_tokens = 4096
        assert (build_provenance(cfg)["fingerprint"]
                != build_provenance(changed)["fingerprint"])

    def test_horizon_config_changes_fingerprint(self):
        cfg = _cfg()
        changed = _cfg()
        changed.horizons = ["full"]
        assert (build_provenance(cfg)["fingerprint"]
                != build_provenance(changed)["fingerprint"])

    def test_extra_entries_change_fingerprint(self):
        base = build_provenance(_cfg())["fingerprint"]
        with_spec = build_provenance(
            _cfg(), extra={"timestamp_spec_sha1": "abc123"})["fingerprint"]
        without_spec = build_provenance(
            _cfg(), extra={"timestamp_spec_sha1": None})["fingerprint"]
        assert base != with_spec and with_spec != without_spec

    def test_hash_excludes_fingerprint_field(self):
        prov = build_provenance(_cfg())
        assert fingerprint_hash(prov) == prov["fingerprint"]

    def test_prompt_and_code_shas_present(self):
        prov = build_provenance(_cfg())
        assert "level3_scenegraph" in prov["prompt_sha1"]
        assert all(v and v != "unreadable"
                   for v in prov["prompt_sha1"].values())
        assert "loop" in prov["code_sha1"]
        assert "validation" in prov["code_sha1"]
        assert all(v and v != "unreadable"
                   for v in prov["code_sha1"].values())

    def test_file_sha1(self, tmp_path):
        f = tmp_path / "spec.json"
        f.write_text("{}", encoding="utf-8")
        assert file_sha1(f)
        assert file_sha1(tmp_path / "missing.json") is None

    def test_model_artifact_signature_changes_with_weights(self, tmp_path):
        model = tmp_path / "model"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "x"}', encoding="utf-8")
        weights = model / "model.safetensors"
        weights.write_bytes(b"weights-v1")
        first = model_artifact_sha1(model)
        weights.write_bytes(b"weights-v2")
        second = model_artifact_sha1(model)
        assert first and second and first != second

    def test_missing_model_artifact_has_no_signature(self, tmp_path):
        assert model_artifact_sha1(tmp_path / "missing") is None


class TestReadFingerprint:
    def test_roundtrip(self, tmp_path):
        prov = build_provenance(_cfg())
        f = tmp_path / "pred.json"
        f.write_text(json.dumps({"stage_context": {"provenance": prov}}),
                     encoding="utf-8")
        assert read_fingerprint(f) == prov["fingerprint"]

    def test_unstamped_file_is_stale(self, tmp_path):
        f = tmp_path / "old.json"
        f.write_text(json.dumps({"stage_context": {}}), encoding="utf-8")
        assert read_fingerprint(f) is None

    def test_missing_or_broken_file_is_stale(self, tmp_path):
        assert read_fingerprint(tmp_path / "nope.json") is None
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        assert read_fingerprint(bad) is None
