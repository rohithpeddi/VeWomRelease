"""
Skill S15: Support Relation (Gravity).

Checks whether an object has sufficient support to remain stable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class SupportRelationSkill(BaseSkill):
    """S15: gravity + support fraction stability check."""

    @property
    def name(self) -> str:
        return "support_relation"

    @property
    def description(self) -> str:
        return (
            "Checks whether an object has sufficient support via "
            "support fraction and COM projection."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation", "contact_detector", "geometry"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "support" not in params:
            raise KeyError("Required parameter 'support' is missing from skill input.")
        obj = params["object"]
        support = params["support"]
        threshold = params.get("stability_threshold", 0.5)

        # GeometryTool is a stateless calculator — it does not produce a
        # pre-computed "support_fractions" dict.  Use parameters.
        frac = params.get("support_fraction")

        if frac is None:
            raise ValueError(
                "Cannot determine support fraction: 'support_fraction' parameter is missing."
            )

        stable = frac >= threshold

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if stable else "violated",
            answer={"stable": stable, "will_fall": not stable},
            explanation=(
                f"{obj}: {frac*100:.0f}% support on {support} "
                f"(threshold={threshold*100:.0f}%). "
                f"{'Stable.' if stable else 'Unstable — will fall.'}"
            ),
            confidence=0.9,
            evidence={"support_fraction": frac, "threshold": threshold, "stable": stable},
        )
