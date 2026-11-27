"""
Skill S16: Efficiency.

Judges whether an agent's action to reach a goal is the most efficient
available path. Uses point_tracker for more accurate path cost when
available.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class EfficiencySkill(BaseSkill):
    """S16: path optimality judgment."""

    @property
    def name(self) -> str:
        return "efficiency"

    @property
    def description(self) -> str:
        return (
            "Judges whether an agent's chosen action is the most "
            "efficient by comparing path costs."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "object_tracker", "pose_estimator", "motion_estimator", "point_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "agent" not in params:
            raise KeyError("Required parameter 'agent' is missing from skill input.")
        if "action_taken" not in params:
            raise KeyError("Required parameter 'action_taken' is missing from skill input.")
        if "cost_metric" not in params:
            raise KeyError("Required parameter 'cost_metric' is missing from skill input.")
        agent = params["agent"]
        action_taken = params["action_taken"]
        barrier = params.get("barrier_present", False)
        alternatives = params.get("alternative_actions", [])
        metric = params["cost_metric"]

        # Derive path cost from motion_estimator
        if "motion_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'motion_estimator' is missing from facts.")
        motion = skill_input.facts["motion_estimator"]
        if "object_motion" not in motion:
            raise KeyError("'object_motion' is missing from motion_estimator output.")
        obj_motion = motion["object_motion"].get(agent, {})
        path_cost = obj_motion.get("path_length")

        # Prefer point_tracker path length if available (sub-pixel accuracy)
        pt_path_cost = self._get_point_tracker_path_length(agent, skill_input.facts)
        if pt_path_cost is not None:
            path_cost = pt_path_cost

        if path_cost is None:
            raise ValueError(
                "Cannot determine path cost: agent '%s' not found in motion_estimator or point_tracker output." % agent
            )

        feasible_alts = [a for a in alternatives if a.get("feasible", True)]
        best_alt = min(feasible_alts, key=lambda a: a.get("cost", float("inf"))) if feasible_alts else None

        if best_alt and best_alt["cost"] < path_cost:
            is_efficient = False
            explanation = (
                f"{agent}'s {action_taken} costs {path_cost:.2f} ({metric}), "
                f"but {best_alt['action']} costs {best_alt['cost']:.2f}. Not efficient."
            )
        else:
            is_efficient = True
            explanation = (
                f"{agent}'s {action_taken} costs {path_cost:.2f} ({metric}). "
                f"No cheaper feasible alternative — efficient."
            )

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if is_efficient else "violated",
            answer=is_efficient,
            explanation=explanation,
            confidence=0.85,
            evidence={
                "path_cost": path_cost, "best_alternative": best_alt,
                "is_efficient": is_efficient, "barrier_present": barrier,
            },
        )

    @staticmethod
    def _get_point_tracker_path_length(
        agent: str, facts: Dict[str, Any],
    ) -> float | None:
        """Compute path length from point_tracker mean displacements.

        Sums per-frame mean displacements for the agent's tracked points
        to get a sub-pixel-accurate total path cost.
        """
        pt_data = facts.get("point_tracker", {})
        obj_tracks = pt_data.get("object_tracks", {}).get(agent)
        if not obj_tracks:
            return None

        mean_disps = obj_tracks.get("mean_displacement_per_frame", [])
        if not mean_disps:
            return None

        return float(sum(mean_disps))

