"""
Skill S3: Dynamic Topological Forecasting (DTF).

Given how spatial relations between objects have changed across frames,
predicts the most likely next relation by traversing the Conceptual
Neighbourhood Graph (CNG) of RCC-8.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult

CNG_ADJACENCY: Dict[str, List[str]] = {
    "DC":    ["EC"],
    "EC":    ["DC", "PO", "TPP", "TPPi"],
    "PO":    ["EC", "TPP", "TPPi", "EQ"],
    "TPP":   ["EC", "PO", "NTPP", "EQ"],
    "NTPP":  ["TPP"],
    "TPPi":  ["EC", "PO", "NTPPi", "EQ"],
    "NTPPi": ["TPPi"],
    "EQ":    ["PO", "TPP", "TPPi"],
}


class TopologicalForecastingSkill(BaseSkill):
    """S3: predict next RCC-8 relation via CNG traversal."""

    @property
    def name(self) -> str:
        return "topological_forecasting"

    @property
    def description(self) -> str:
        return (
            "Predicts the next spatial relation between two objects "
            "by traversing the RCC-8 Conceptual Neighbourhood Graph. "
            "Uses the trajectory of observed relations to extrapolate."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation", "object_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "relation_trajectory" not in params:
            raise KeyError("Required parameter 'relation_trajectory' is missing from skill input.")
        trajectory = params["relation_trajectory"]

        # If trajectory is insufficient, try to derive from tool facts
        if len(trajectory) < 2:
            if "spatial_relation" not in skill_input.facts:
                raise KeyError(
                    "'relation_trajectory' has < 2 entries and "
                    "required tool output 'spatial_relation' is missing from facts."
                )
            spatial = skill_input.facts["spatial_relation"]
            frame_relations = spatial.get("frame_relations", {})
            if "object_a" not in params or "object_b" not in params:
                raise KeyError(
                    "'relation_trajectory' has < 2 entries and "
                    "'object_a'/'object_b' params needed to derive from tools are missing."
                )
            obj_a = params["object_a"]
            obj_b = params["object_b"]
            key = f"{obj_a}__{obj_b}"
            for frame_id in sorted(frame_relations.keys(), key=int):
                rel = frame_relations[frame_id].get(key)
                if rel:
                    trajectory.append(rel)

        if len(trajectory) < 2:
            raise ValueError(
                "Need at least 2 observed relations in the trajectory, got %d." % len(trajectory)
            )

        last = trajectory[-1]
        prev = trajectory[-2]
        neighbors = CNG_ADJACENCY.get(last, [])

        if not neighbors:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=last,
                explanation=f"'{last}' has no CNG neighbors — relation is stable.",
                confidence=0.95,
            )

        # Momentum heuristic: direction of travel
        if prev in CNG_ADJACENCY.get(last, []):
            # continue moving away from prev
            candidates = [n for n in neighbors if n != prev]
        else:
            candidates = neighbors

        prediction = candidates[0] if candidates else neighbors[0]

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent",
            answer=prediction,
            explanation=(
                f"Trajectory: {' → '.join(trajectory)}. "
                f"CNG neighbors of '{last}': {neighbors}. "
                f"Predicted next: '{prediction}'."
            ),
            confidence=0.75,
            evidence={
                "trajectory": trajectory,
                "cng_neighbors": neighbors,
                "prediction": prediction,
            },
        )
