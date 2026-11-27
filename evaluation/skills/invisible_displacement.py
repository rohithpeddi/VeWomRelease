"""
Skill S14: Invisible Displacement.

When a container holding an object passes behind an occluder and
emerges empty, the object must be behind the occluder.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class InvisibleDisplacementSkill(BaseSkill):
    """S14: deduce object location after invisible displacement."""

    @property
    def name(self) -> str:
        return "invisible_displacement"

    @property
    def description(self) -> str:
        return (
            "When a container emerges empty from an occluder, the object "
            "must have been deposited behind the occluder."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "object_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "container" not in params:
            raise KeyError("Required parameter 'container' is missing from skill input.")
        if "occluder" not in params:
            raise KeyError("Required parameter 'occluder' is missing from skill input.")
        obj = params["object"]
        container = params["container"]
        occluder = params["occluder"]
        enters = params.get("container_enters_occluder")
        exits_empty = params.get("container_exits_empty")
        obj_exits = params.get("object_exits_with_container")

        if enters is None:
            return self.insufficient_data(
                "Need to know whether the container enters the occluder."
            )

        if not enters:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=f"inside {container}",
                explanation=f"{container} does not enter occluder. {obj} stays inside.",
                confidence=0.9,
            )

        if exits_empty is None and obj_exits is None:
            return self.insufficient_data(
                "Need evidence about whether the container exits empty or the object exits with it."
            )

        if exits_empty is True and obj_exits is not True:
            location = f"behind {occluder}"
            verdict = "consistent"
            explanation = (
                f"{container} entered {occluder}'s region and exited empty. "
                f"{obj} must be behind {occluder}."
            )
        elif obj_exits is True and exits_empty is not True:
            location = f"inside {container}"
            verdict = "consistent"
            explanation = f"{container} exited with {obj} still inside."
        else:
            location = "unknown"
            verdict = "indeterminate"
            explanation = "Ambiguous displacement scenario."

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict=verdict,
            answer=location,
            explanation=explanation,
            confidence=0.95 if location != "unknown" else 0.4,
            evidence={"inferred_location": location},
        )
