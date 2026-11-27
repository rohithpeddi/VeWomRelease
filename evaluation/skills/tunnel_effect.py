"""
Skill S12: Tunnel Effect.

Checks speed consistency through occluded regions. Derives
pre-occlusion speed from motion_estimator tool when available,
corroborated by optical_flow_estimator per-object flow magnitudes.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class TunnelEffectSkill(BaseSkill):
    """S12: speed consistency through occluded regions."""

    @property
    def name(self) -> str:
        return "tunnel_effect"

    @property
    def description(self) -> str:
        return (
            "Checks whether an object's transit time through an occluded "
            "region is consistent with its observed pre-occlusion speed."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "object_tracker", "motion_estimator", "optical_flow_estimator"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        obj = params["object"]
        tolerance = params.get("speed_tolerance", 2.0)

        # Derive from tools
        if "motion_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'motion_estimator' is missing from facts.")
        motion = skill_input.facts["motion_estimator"]
        obj_motion = motion.get("object_motion", {}).get(obj, {})

        tunnel_length = params.get("tunnel_length")
        entry_time = params.get("entry_time")
        exit_time = params.get("exit_time")
        pre_speed = obj_motion.get("mean_speed") if obj_motion.get("mean_speed") is not None else params.get("pre_occlusion_speed")

        # Corroborate with optical flow if available
        flow_pre_speed = self._get_flow_speed(obj, skill_input.facts, entry_time)
        if pre_speed is None and flow_pre_speed is not None:
            pre_speed = flow_pre_speed

        if tunnel_length is None:
            raise KeyError("Required parameter 'tunnel_length' is missing from skill input.")
        if entry_time is None:
            raise KeyError("Required parameter 'entry_time' is missing from skill input.")
        if exit_time is None:
            raise KeyError("Required parameter 'exit_time' is missing from skill input.")
        if pre_speed is None:
            raise ValueError(
                "Cannot determine pre-occlusion speed for '%s' from tools or parameters." % obj
            )

        transit_time = exit_time - entry_time
        if transit_time <= 0:
            return SkillResult(
                skill_name=self.name,
                execution_status="error",
                physics_verdict="indeterminate",
                answer=None,
                explanation=f"Invalid transit time ({transit_time}).",
                confidence=0.0,
            )

        expected_time = tunnel_length / pre_speed if pre_speed > 0 else float("inf")
        observed_speed = tunnel_length / transit_time
        speed_ratio = observed_speed / pre_speed if pre_speed > 0 else float("inf")

        if speed_ratio > tolerance:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="violated",
                answer=False,
                explanation=(
                    f"{obj}: speed ratio={speed_ratio:.2f}x (>{tolerance}x) — "
                    f"possible teleportation."
                ),
                confidence=0.9,
                evidence={"violation": "too_fast", "speed_ratio": speed_ratio},
            )
        elif speed_ratio < 1.0 / tolerance:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="violated",
                answer=False,
                explanation=(
                    f"{obj}: speed ratio={speed_ratio:.2f}x (<{1/tolerance:.2f}x) — "
                    f"implausibly slow or frozen."
                ),
                confidence=0.9,
                evidence={"violation": "too_slow", "speed_ratio": speed_ratio},
            )
        else:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=True,
                explanation=(
                    f"{obj}: speed ratio={speed_ratio:.2f}x — "
                    f"consistent with continuous motion."
                ),
                confidence=0.9,
                evidence={"violation": "none", "speed_ratio": speed_ratio},
            )

    @staticmethod
    def _get_flow_speed(
        obj: str, facts: Dict[str, Any], entry_time: int | None,
    ) -> float | None:
        """Derive pre-occlusion speed from optical flow magnitudes.

        Averages per-object flow magnitudes in the frames just before
        the occlusion entry point.
        """
        flow_data = facts.get("optical_flow_estimator", {})
        obj_flows = flow_data.get("object_flows", {}).get(obj)
        if not obj_flows or entry_time is None:
            return None

        series = obj_flows.get("flow_time_series", [])
        if not series:
            return None

        # Use flow magnitudes from the 5 frames before entry
        pre_entries = [
            e["mean_magnitude"] for e in series
            if e["pair_idx"] < entry_time and e["pair_idx"] >= entry_time - 5
        ]
        if pre_entries:
            return sum(pre_entries) / len(pre_entries)
        return None

