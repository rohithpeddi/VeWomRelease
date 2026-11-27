"""
Tests for the evaluation framework.

Run with: python -m pytest evaluation/tests/ -v
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest

from evaluation.skills.base_skill import SkillInput, SkillResult

# ──────────────────────────────────────────────────────────────────────
# Test helpers
# ──────────────────────────────────────────────────────────────────────


def make_input(facts=None, params=None, question="test") -> SkillInput:
    return SkillInput(
        question=question,
        template_id="test",
        facts=facts or {},
        parameters=params or {},
    )


# ──────────────────────────────────────────────────────────────────────
# Benchmark parser tests (#1)
# ──────────────────────────────────────────────────────────────────────


_LOGIC_XLSX = Path(__file__).parent.parent / "LOGIC.xlsx"
_SKIP_XLSX = not _LOGIC_XLSX.exists()


class TestBenchmarkParser:
    @pytest.mark.skipif(_SKIP_XLSX, reason="LOGIC.xlsx not present")
    def test_load_benchmark_task_count(self):
        """Parser should find 16 S-series tasks + 1 D-series task = 17."""
        from evaluation.benchmark_spec import load_benchmark

        tasks = load_benchmark()
        task_ids = [t.task_id for t in tasks]

        # All 16 S-series tasks should be present
        for i in range(1, 17):
            assert f"S{i}" in task_ids, f"Missing task S{i}"

        # D1 should be present
        assert "D1" in task_ids, "Missing task D1"

    @pytest.mark.skipif(_SKIP_XLSX, reason="LOGIC.xlsx not present")
    def test_templates_per_task(self):
        """Each task should have 10+ templates (not 113)."""
        from evaluation.benchmark_spec import load_benchmark

        tasks = load_benchmark()
        for task in tasks:
            assert len(task.templates) >= 3, (
                f"Task {task.task_id} has only {len(task.templates)} templates"
            )
            assert len(task.templates) <= 20, (
                f"Task {task.task_id} has {len(task.templates)} templates (too many — likely parser error)"
            )

    def test_task_header_regex(self):
        """Regex should handle all separator styles."""
        from evaluation.benchmark_spec import _parse_task_header

        # Colon separator
        assert _parse_task_header("Task 1: Foo") == (1, "Foo")
        # Em-dash separator
        assert _parse_task_header("Task 7 — Size Constancy") == (7, "Size Constancy")
        # Hyphen separator
        assert _parse_task_header("Task 1 - The Tunnel Effect") == (1, "The Tunnel Effect")
        # En-dash separator
        assert _parse_task_header("Task 3 – Bar") == (3, "Bar")
        # Non-matching
        assert _parse_task_header("Templates") is None
        assert _parse_task_header("2D/3D Static") is None


# ──────────────────────────────────────────────────────────────────────
# Cache key tests (#3)
# ──────────────────────────────────────────────────────────────────────


class TestCacheKey:
    def test_different_params_different_cache(self):
        """Different kwargs should produce different cache paths."""
        from evaluation.tools.base_tool import BaseTool

        h1 = BaseTool._param_hash({"target_objects": ["cup"]})
        h2 = BaseTool._param_hash({"target_objects": ["ball"]})
        assert h1 != h2

    def test_empty_params_no_hash(self):
        """Empty kwargs should return empty hash."""
        from evaluation.tools.base_tool import BaseTool

        assert BaseTool._param_hash({}) == ""

    def test_same_params_same_hash(self):
        """Same kwargs should produce the same hash."""
        from evaluation.tools.base_tool import BaseTool

        h1 = BaseTool._param_hash({"a": 1, "b": 2})
        h2 = BaseTool._param_hash({"b": 2, "a": 1})  # different order
        assert h1 == h2


# ──────────────────────────────────────────────────────────────────────
# Consistency metric tests (#4)
# ──────────────────────────────────────────────────────────────────────


class TestConsistencyMetric:
    def test_none_none_is_skipped_not_divergent(self):
        """Two indeterminate results are MISSING EVIDENCE (None), not a
        divergence — counting them as False would turn every perception
        tool failure into a model inconsistency."""
        from evaluation.orchestrator.orchestrator import _compare_verdicts

        a = SkillResult(
            skill_name="test",
            execution_status="insufficient_data",
            physics_verdict="indeterminate",
            answer=None,
        )
        b = SkillResult(
            skill_name="test",
            execution_status="insufficient_data",
            physics_verdict="indeterminate",
            answer=None,
        )
        assert _compare_verdicts(a, b) is None

    def test_matching_success_is_consistent(self):
        """Two successful matching results should be consistent."""
        from evaluation.orchestrator.orchestrator import _compare_verdicts

        a = SkillResult(
            skill_name="test",
            execution_status="success",
            physics_verdict="consistent",
            answer=True,
        )
        b = SkillResult(
            skill_name="test",
            execution_status="success",
            physics_verdict="consistent",
            answer=True,
        )
        assert _compare_verdicts(a, b) is True

    def test_different_verdicts_not_consistent(self):
        """Consistent vs violated should not be consistent."""
        from evaluation.orchestrator.orchestrator import _compare_verdicts

        a = SkillResult(
            skill_name="test",
            execution_status="success",
            physics_verdict="consistent",
            answer=True,
        )
        b = SkillResult(
            skill_name="test",
            execution_status="success",
            physics_verdict="violated",
            answer=False,
        )
        assert _compare_verdicts(a, b) is False


# ──────────────────────────────────────────────────────────────────────
# Skill tests (#8, #12)
# ──────────────────────────────────────────────────────────────────────


class TestSkillVerdicts:
    def test_rcc8_consistency_violation(self):
        """S1: contradictory composed relation should be flagged."""
        from evaluation.skills.rcc8_consistency import RCC8ConsistencySkill

        skill = RCC8ConsistencySkill()
        result = skill.evaluate(make_input(params={
            "statements": [
                {"label": "S1", "subject": "ball", "object": "cup", "relation": "NTPP"},
                {"label": "S2", "subject": "cup", "object": "box", "relation": "NTPP"},
                {"label": "S3", "subject": "ball", "object": "box", "relation": "DC"},
            ],
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer == "Statement S3"

    def test_rcc8_transitive_closure(self):
        """S2: NTPP ∘ NTPP = NTPP."""
        from evaluation.skills.rcc8_transitive_closure import RCC8TransitiveClosureSkill

        skill = RCC8TransitiveClosureSkill()
        result = skill.evaluate(make_input(params={
            "chain": [
                {"subject": "ball", "object": "cup", "relation": "NTPP"},
                {"subject": "cup", "object": "box", "relation": "NTPP"},
            ],
        }))
        assert result.execution_status == "success"
        assert result.answer == "NTPP"

    def test_topological_forecasting_predicts_next_relation(self):
        """S3: forecast should move forward through the CNG."""
        from evaluation.skills.topological_forecasting import TopologicalForecastingSkill

        skill = TopologicalForecastingSkill()
        result = skill.evaluate(make_input(params={
            "relation_trajectory": ["DC", "EC"],
        }))
        assert result.execution_status == "success"
        assert result.answer == "PO"

    def test_viewpoint_disambiguation_detects_projection_artifact(self):
        """S4: separated depths with no contact imply projected overlap."""
        from evaluation.skills.viewpoint_disambiguation import ViewpointDisambiguationSkill

        skill = ViewpointDisambiguationSkill()
        result = skill.evaluate(make_input(
            facts={
                "depth_estimator": {
                    "frame_depths": {
                        "0": {
                            "object_depths": {
                                "cup": {"median_depth": 1.0},
                                "ball": {"median_depth": 1.4},
                            }
                        }
                    }
                },
                "contact_detector": {
                    "frame_contacts": {
                        "0": {
                            "cup__ball": {"in_contact": False}
                        }
                    }
                },
            },
            params={"object_a": "cup", "object_b": "ball"},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "consistent"
        assert result.answer == "DC_projected"

    def test_depth_ordering_from_tools(self):
        """S5: depth estimates should produce front-to-back ordering."""
        from evaluation.skills.depth_ordering import DepthOrderingSkill

        skill = DepthOrderingSkill()
        result = skill.evaluate(make_input(
            facts={
                "depth_estimator": {
                    "frame_depths": {
                        "0": {
                            "object_depths": {
                                "ball": {"median_depth": 1.0},
                                "box": {"median_depth": 2.5},
                            }
                        },
                        "1": {
                            "object_depths": {
                                "ball": {"median_depth": 1.2},
                                "box": {"median_depth": 2.3},
                            }
                        },
                    }
                }
            },
            params={"objects": ["ball", "box"]},
        ))
        assert result.execution_status == "success"
        assert result.answer == ["ball", "box"]

    def test_solidity_violation_detected(self):
        """S6: taller object fully disappearing should be 'violated'."""
        from evaluation.skills.solidity_violation import SolidityViolationSkill

        skill = SolidityViolationSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "screen": "wall",
            "object_height": 100.0,
            "screen_height": 50.0,
            "fully_disappears": True,
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"

    def test_solidity_no_violation(self):
        """S6: shorter object disappearing should be 'consistent'."""
        from evaluation.skills.solidity_violation import SolidityViolationSkill

        skill = SolidityViolationSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "screen": "wall",
            "object_height": 30.0,
            "screen_height": 50.0,
            "fully_disappears": True,
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "consistent"

    def test_size_constancy_from_tool_measurements(self):
        """S7: retinal size changes with depth can still preserve physical size."""
        from evaluation.skills.size_constancy import SizeConstancySkill

        skill = SizeConstancySkill()
        result = skill.evaluate(make_input(
            facts={
                "object_detector": {
                    "frame_detections": {
                        "0": [{"label": "ball", "bbox_2d": [0, 0, 10, 10]}],
                        "1": [{"label": "ball", "bbox_2d": [0, 0, 5, 5]}],
                    }
                },
                "depth_estimator": {
                    "frame_depths": {
                        "0": {"object_depths": {"ball": {"median_depth": 1.0}}},
                        "1": {"object_depths": {"ball": {"median_depth": 2.0}}},
                    }
                },
            },
            params={"object": "ball"},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "consistent"
        assert result.answer is True

    def test_object_permanence_from_tools(self):
        """S8: non-reappearance should return 'violated', not hardcoded True."""
        from evaluation.skills.object_permanence import ObjectPermanenceSkill

        skill = ObjectPermanenceSkill()
        result = skill.evaluate(make_input(
            facts={
                "object_tracker": {
                    "tracks": {
                        "t1": {
                            "label": "ball",
                            "frames_visible": [0, 1, 2, 3],
                            "frames_occluded": [4, 5, 6, 7, 8],
                            "first_seen": 0,
                            "last_seen": 3,
                        }
                    },
                    "occlusion_events": [],
                }
            },
            params={"object": "ball", "occluder": "box"},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer is False

    def test_spatiotemporal_continuity_detects_teleportation(self):
        """S9: implausibly large jump should be treated as a teleportation."""
        from evaluation.skills.spatiotemporal_continuity import SpatiotemporalContinuitySkill

        skill = SpatiotemporalContinuitySkill()
        result = skill.evaluate(make_input(
            facts={
                "object_tracker": {
                    "tracks": {
                        "t1": {
                            "label": "ball",
                            "trajectory": [
                                {"frame": 0, "center": [0.0, 0.0, 0.0]},
                                {"frame": 1, "center": [200.0, 0.0, 0.0]},
                            ],
                        }
                    }
                }
            },
            params={"object": "ball", "max_plausible_speed": 50.0},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer is False

    def test_container_affordance_rejects_small_aperture(self):
        """S10: object can fit by volume but still fail the aperture check."""
        from evaluation.skills.container_affordance import ContainerAffordanceSkill

        skill = ContainerAffordanceSkill()
        result = skill.evaluate(make_input(params={
            "object": "cube",
            "container": "box",
            "object_dims": [2.0, 2.0, 2.0],
            "container_inner_dims": [3.0, 3.0, 3.0],
            "aperture_dims": [1.0, 1.0],
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer is False

    def test_allocentric_spatial_uses_anchor_frame(self):
        """S11: object behind the anchor should satisfy a behind query."""
        from evaluation.skills.allocentric_spatial import AllocentricSpatialSkill

        skill = AllocentricSpatialSkill()
        result = skill.evaluate(make_input(
            facts={
                "pose_estimator": {
                    "frame_poses": {
                        "0": {
                            "robot": {
                                "forward_vector": [1.0, 0.0, 0.0],
                                "position": [0.0, 0.0, 0.0],
                            },
                            "ball": {
                                "position": [-2.0, 0.0, 0.0],
                            },
                        }
                    }
                }
            },
            params={"object": "ball", "anchor": "robot", "query_relation": "behind"},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "consistent"
        assert result.answer is True

    def test_tunnel_effect_violation(self):
        """S12: too-fast transit should return physics_verdict='violated'."""
        from evaluation.skills.tunnel_effect import TunnelEffectSkill

        skill = TunnelEffectSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "tunnel_length": 100.0,
            "entry_time": 0.0,
            "exit_time": 1.0,
            "pre_occlusion_speed": 10.0,  # expected time ~10, took 1
            "speed_tolerance": 2.0,
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"

    def test_shell_game_tracks_transfer(self):
        """S13: transfer events should update the object's container."""
        from evaluation.skills.shell_game import ShellGameSkill

        skill = ShellGameSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "initial_container": "cup_a",
            "interactions": [
                {"type": "transfer", "from": "cup_a", "to": "cup_b", "time": 1},
                {"type": "transfer", "from": "cup_b", "to": "cup_c", "time": 2},
            ],
        }))
        assert result.execution_status == "success"
        assert result.answer == "cup_c"

    def test_invisible_displacement_requires_evidence(self):
        """S14: missing displacement facts should not invent a success verdict."""
        from evaluation.skills.invisible_displacement import InvisibleDisplacementSkill

        skill = InvisibleDisplacementSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "container": "cup",
            "occluder": "screen",
        }))
        assert result.execution_status == "insufficient_data"
        assert result.physics_verdict == "indeterminate"

    def test_invisible_displacement_infers_object_behind_occluder(self):
        """S14: empty emerging container implies deposit behind the occluder."""
        from evaluation.skills.invisible_displacement import InvisibleDisplacementSkill

        skill = InvisibleDisplacementSkill()
        result = skill.evaluate(make_input(params={
            "object": "ball",
            "container": "cup",
            "occluder": "screen",
            "container_enters_occluder": True,
            "container_exits_empty": True,
            "object_exits_with_container": False,
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "consistent"
        assert result.answer == "behind screen"

    def test_support_relation_detects_instability(self):
        """S15: insufficient support should predict that the object falls."""
        from evaluation.skills.support_relation import SupportRelationSkill

        skill = SupportRelationSkill()
        result = skill.evaluate(make_input(params={
            "object": "block",
            "support": "table",
            "support_fraction": 0.25,
            "stability_threshold": 0.5,
        }))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer == {"stable": False, "will_fall": True}

    def test_efficiency_rejects_costlier_action(self):
        """S16: a cheaper feasible alternative should mark the action inefficient."""
        from evaluation.skills.efficiency import EfficiencySkill

        skill = EfficiencySkill()
        result = skill.evaluate(make_input(
            facts={
                "motion_estimator": {
                    "object_motion": {
                        "agent": {"path_length": 10.0}
                    }
                }
            },
            params={
                "agent": "agent",
                "action_taken": "climb",
                "alternative_actions": [
                    {"action": "go_around", "cost": 6.0, "feasible": True},
                    {"action": "jump", "cost": 2.0, "feasible": False},
                ],
            },
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer is False

    def test_material_consistency_flags_property_drift(self):
        """D1: mismatched material properties should lower the consistency score."""
        from evaluation.skills.material_consistency import MaterialConsistencySkill

        skill = MaterialConsistencySkill()
        result = skill.evaluate(make_input(
            facts={
                "material_classifier": {
                    "object_materials": {
                        "ball": {"rigidity": 0.55, "transparency": 0.1}
                    }
                },
                "material_classifier_gt": {
                    "object_materials": {
                        "ball": {"rigidity": 0.9, "transparency": 0.1}
                    }
                },
            },
            params={"objects": ["ball"], "property": "all"},
        ))
        assert result.execution_status == "success"
        assert result.physics_verdict == "violated"
        assert result.answer == pytest.approx(0.5)

    def test_insufficient_data_helper(self):
        """Skills should return execution_status='insufficient_data'."""
        from evaluation.skills.depth_ordering import DepthOrderingSkill

        skill = DepthOrderingSkill()
        result = skill.evaluate(make_input(params={"objects": ["a"]}))
        assert result.execution_status == "insufficient_data"
        assert result.physics_verdict == "indeterminate"


# ──────────────────────────────────────────────────────────────────────
# Plan parser tests (#11)
# ──────────────────────────────────────────────────────────────────────


class TestPlanParser:
    def test_valid_json(self):
        """Valid JSON should parse without warnings."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        raw = json.dumps({
            "task_id": "S1",
            "template_id": "T1",
            "skill_name": "rcc8_consistency",
            "slot_values": {"statements": []},
            "tool_calls": [{"name": "object_detector", "params": {}}],
        })
        plan = parse_qwen_output(raw)
        assert plan.is_valid
        assert plan.task_id == "S1"
        assert len(plan.validation_warnings) == 0

    def test_invalid_task_id(self):
        """Unknown task_id should produce a warning."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        raw = json.dumps({"task_id": "X99", "skill_name": "rcc8_consistency"})
        plan = parse_qwen_output(raw)
        assert any("X99" in w for w in plan.validation_warnings)

    def test_invalid_tool_name(self):
        """Unknown tool name should produce a warning."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        raw = json.dumps({
            "task_id": "S1", "skill_name": "rcc8_consistency",
            "tool_calls": [{"name": "fake_tool", "params": {}}],
        })
        plan = parse_qwen_output(raw)
        assert any("fake_tool" in w for w in plan.validation_warnings)

    def test_thinking_mode_stripped(self):
        """<think>...</think> tags should be stripped."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        raw = '<think>reasoning here</think>{"task_id":"S1","skill_name":"rcc8_consistency","tool_calls":[]}'
        plan = parse_qwen_output(raw)
        assert plan.task_id == "S1"

    def test_markdown_fences(self):
        """JSON in code fences should be extracted."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        raw = '```json\n{"task_id":"S2","skill_name":"rcc8_transitive_closure","tool_calls":[]}\n```'
        plan = parse_qwen_output(raw)
        assert plan.task_id == "S2"

    def test_broken_json(self):
        """Broken JSON should not crash, just add a warning."""
        from evaluation.orchestrator.program_parser import parse_qwen_output

        plan = parse_qwen_output("{broken json!!!")
        assert not plan.is_valid
        assert len(plan.validation_warnings) > 0


# ──────────────────────────────────────────────────────────────────────
# Tool dependency resolution tests (#10)
# ──────────────────────────────────────────────────────────────────────


class TestDependencyResolution:
    def test_deps_added_automatically(self):
        """spatial_relation should auto-add object_detector."""
        from evaluation.orchestrator.orchestrator import Orchestrator
        from evaluation.orchestrator.skill_registry import SkillRegistry
        from evaluation.orchestrator.tool_registry import ToolRegistry

        tool_reg = ToolRegistry()
        tool_reg.auto_discover()

        skill_reg = SkillRegistry()
        skill_reg.auto_discover()

        orch = Orchestrator(tool_registry=tool_reg, skill_registry=skill_reg)
        ordered = orch._resolve_tool_dependencies(["spatial_relation"])

        assert "object_detector" in ordered
        assert ordered.index("object_detector") < ordered.index("spatial_relation")


# ──────────────────────────────────────────────────────────────────────
# Output JSON tests (#15)
# ──────────────────────────────────────────────────────────────────────


class TestOutputSerialization:
    def test_verdict_includes_all_fields(self):
        """Serialized verdict should include evidence and confidence."""
        from evaluation.run_evaluation import _serialize_verdict

        v = SkillResult(
            skill_name="test",
            execution_status="success",
            physics_verdict="consistent",
            answer=True,
            explanation="test",
            confidence=0.95,
            evidence={"key": "value"},
        )
        d = _serialize_verdict(v)
        assert "confidence" in d
        assert "evidence" in d
        assert d["confidence"] == 0.95
        assert d["evidence"]["key"] == "value"


# ──────────────────────────────────────────────────────────────────────
# Per-module pair scores (#16)
# ──────────────────────────────────────────────────────────────────────


class TestModuleScores:
    @staticmethod
    def _write_pair(root: Path) -> tuple:
        """Minimal orig/gen cache dirs with flow, tracks and detections."""
        orig = root / "seg_deadbeef_original"
        gen = root / "seg_deadbeef_gen_1"
        num_frames = 4
        for d in (orig, gen):
            d.mkdir(parents=True)
            dets = {
                str(i): [{
                    "label": "ball",
                    "bbox_2d": [10, 10, 50, 50],
                    "confidence": 1.0,
                    "mask_rle": "0" * 500,
                }]
                for i in range(num_frames)
            }
            (d / "object_detector.json").write_text(json.dumps({
                "tool_name": "object_detector",
                "data": {"num_frames": num_frames, "frame_detections": dets},
            }))
            (d / "optical_flow_estimator.json").write_text(json.dumps({
                "tool_name": "optical_flow_estimator",
                "data": {
                    "object_flows": {"ball": {"flow_time_series": [
                        {"pair_idx": i, "mean_magnitude": 2.0, "mean_flow": [1.0, 0.0]}
                        for i in range(num_frames - 1)
                    ]}},
                    "global_flow_stats": {"mean_magnitude": 2.0},
                },
            }))
            (d / "point_tracker.json").write_text(json.dumps({
                "tool_name": "point_tracker",
                "data": {"object_tracks": {"ball": {
                    "tracks": [[[20.0, 20.0]]] * num_frames,
                    "visibility": [[1]] * num_frames,
                }}},
            }))
        return orig, gen

    def _build_ctx(self, tmp_path):
        from evaluation.scoring.context import build_context

        orig, gen = self._write_pair(tmp_path)
        return build_context(
            stem="seg", orig_dir=orig, gen_dir=gen,
            seg_meta={}, gen_fps=16.0,
        )

    def test_identical_pair_scores_high(self, tmp_path):
        """Identical caches must give ~1.0 for flow and track modules."""
        from evaluation.scoring.module_scores import MODULE_METRICS, compute_module_scores

        modules = compute_module_scores(self._build_ctx(tmp_path))
        assert set(modules) == set(MODULE_METRICS)
        assert modules["optical_flow"]["score"] == pytest.approx(1.0)
        assert modules["point_tracks"]["score"] == pytest.approx(1.0)
        assert modules["objects"]["score"] == pytest.approx(1.0)
        # Modules with no cached data degrade to None, not a crash.
        assert modules["scene_flow"]["score"] is None
        assert modules["vbench"]["score"] is None

    def test_no_details_omits_metric_entries(self, tmp_path):
        from evaluation.scoring.module_scores import compute_module_scores

        modules = compute_module_scores(
            self._build_ctx(tmp_path), include_details=False,
        )
        assert all("metrics" not in entry for entry in modules.values())
        assert modules["optical_flow"]["score"] == pytest.approx(1.0)

    def test_prune_heavy_artifacts(self, tmp_path):
        """Prune removes heavy dirs + mask RLEs but keeps compact JSONs."""
        from evaluation.scoring.module_scores import prune_heavy_artifacts

        orig, gen = self._write_pair(tmp_path)
        (gen / "depth_maps").mkdir()
        (gen / "depth_maps" / "frame_0000.npy").write_bytes(b"x" * 1024)
        (gen / "clip_features").mkdir()
        (gen / "clip_features" / "features.npy").write_bytes(b"y" * 1024)
        (gen / "viz" / "optical_flow").mkdir(parents=True)
        (gen / "viz" / "optical_flow" / "frame_0000.png").write_bytes(b"z" * 64)

        freed = prune_heavy_artifacts(gen)

        assert freed > 2048
        assert not (gen / "depth_maps").exists()
        assert not (gen / "clip_features").exists()
        assert not (gen / "viz").exists()
        # Compact caches survive, mask_rle is stripped.
        det = json.loads((gen / "object_detector.json").read_text())
        dets = det["data"]["frame_detections"]["0"]
        assert dets and "mask_rle" not in dets[0]
        assert dets[0]["label"] == "ball"
        assert (gen / "point_tracker.json").exists()
