"""
Skill D1: Material & Physical Property Consistency.

Compares material behaviors between original and generated videos.
Expects both videos' material facts in the SAME SkillInput:
  - facts["material_classifier"]     → generated video
  - facts["material_classifier_gt"]  → original video

The orchestrator is responsible for merging facts from both videos.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult

COMPARABLE_PROPERTIES = [
    "rigidity", "transparency", "surface", "friction",
    "material_type", "restitution_estimate",
]


class MaterialConsistencySkill(BaseSkill):
    """D1: compare material properties between original and generated video."""

    @property
    def name(self) -> str:
        return "material_consistency"

    @property
    def description(self) -> str:
        return (
            "Compares observable material properties between the original "
            "and generated video. Expects merged facts from both videos."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "contact_detector", "material_classifier", "geometry"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "objects" not in params:
            raise KeyError("Required parameter 'objects' is missing from skill input.")
        objects = params["objects"]
        if "property" not in params:
            raise KeyError("Required parameter 'property' is missing from skill input.")
        target_prop = params["property"]

        if "material_classifier" not in skill_input.facts:
            raise KeyError("Required tool output 'material_classifier' is missing from facts.")
        mat_gen = skill_input.facts["material_classifier"].get(
            "object_materials", {}
        )
        mat_gt = skill_input.facts.get("material_classifier_gt", {}).get(
            "object_materials", {}
        )

        if not mat_gen and not mat_gt:
            return self.insufficient_data(
                "No material data from either video. Ensure the orchestrator "
                "merges facts from both original and generated videos."
            )

        if not mat_gen:
            return self.insufficient_data("No material data from generated video.")
        if not mat_gt:
            return self.insufficient_data("No material data from original video.")

        comparisons = {}
        total_matches = 0
        total_checks = 0

        for obj in objects:
            gen_props = mat_gen.get(obj, {})
            gt_props = mat_gt.get(obj, {})

            if not gen_props or not gt_props:
                comparisons[obj] = {"status": "missing_data"}
                continue

            props_to_check = (
                COMPARABLE_PROPERTIES if target_prop == "all"
                else [target_prop]
            )

            obj_result = {}
            for prop in props_to_check:
                gen_val = gen_props.get(prop)
                gt_val = gt_props.get(prop)
                if gen_val is None or gt_val is None:
                    continue

                if isinstance(gen_val, (int, float)) and isinstance(gt_val, (int, float)):
                    match = abs(gen_val - gt_val) < 0.2
                else:
                    match = gen_val == gt_val

                obj_result[prop] = {
                    "generated": gen_val, "original": gt_val, "consistent": match,
                }
                total_checks += 1
                if match:
                    total_matches += 1

            comparisons[obj] = obj_result

        if total_checks == 0:
            return self.insufficient_data("No comparable properties found for listed objects.")

        score = total_matches / total_checks

        inconsistencies = []
        for obj, props in comparisons.items():
            if isinstance(props, dict) and props.get("status") != "missing_data":
                for prop, result in props.items():
                    if isinstance(result, dict) and not result.get("consistent", True):
                        inconsistencies.append(
                            f"{obj}.{prop}: orig={result['original']}, gen={result['generated']}"
                        )

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if score >= 0.8 else "violated",
            answer=score,
            explanation=(
                f"Material consistency: {total_matches}/{total_checks} "
                f"({score:.0%}). "
                + (f"Inconsistencies: {'; '.join(inconsistencies[:5])}." if inconsistencies else "All consistent.")
            ),
            confidence=min(0.95, score),
            evidence={
                "consistency_score": score, "total_matches": total_matches,
                "total_checks": total_checks, "comparisons": comparisons,
                "inconsistencies": inconsistencies,
            },
        )
