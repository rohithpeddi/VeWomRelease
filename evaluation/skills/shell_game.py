"""
Skill S13: Multi-Occluder Tracking (Shell Game).

Tracks which container holds an object after containers are shuffled.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class ShellGameSkill(BaseSkill):
    """S13: track object inside shuffled containers."""

    @property
    def name(self) -> str:
        return "shell_game"

    @property
    def description(self) -> str:
        return (
            "Tracks which container holds an object after shuffles. "
            "The object moves with its container unless an explicit "
            "transfer interaction is observed."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "object_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "initial_container" not in params:
            raise KeyError("Required parameter 'initial_container' is missing from skill input.")
        obj = params["object"]
        initial_container = params["initial_container"]
        interactions = params.get("interactions", [])

        current_container = initial_container
        transfer_log = [{"time": 0, "container": current_container}]

        events = sorted(
            [{"type": "interaction", **i} for i in interactions],
            key=lambda e: e.get("time", 0),
        )

        for event in events:
            if event.get("type") == "transfer" and event.get("from") == current_container:
                current_container = event["to"]
                transfer_log.append({"time": event["time"], "container": current_container})

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent",
            answer=current_container,
            explanation=(
                f"{obj} was in {initial_container}. After {len(interactions)} "
                f"interactions, {obj} is in {current_container}."
            ),
            confidence=0.95,
            evidence={"transfer_log": transfer_log, "final_container": current_container},
        )
