"""
Skill S11: Allocentric Spatial Querying.

Reasons about spatial relations in an anchor object's intrinsic frame.
Derives pose data from the pose_estimator tool.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


def _dot(a, b): return sum(ai * bi for ai, bi in zip(a, b))
def _sub(a, b): return [ai - bi for ai, bi in zip(a, b)]
def _norm(v):
    m = math.sqrt(sum(x**2 for x in v))
    return [x / m for x in v] if m > 0 else v


class AllocentricSpatialSkill(BaseSkill):
    """S11: anchor-frame spatial reasoning."""

    @property
    def name(self) -> str:
        return "allocentric_spatial"

    @property
    def description(self) -> str:
        return (
            "Reasons about spatial relations in an anchor object's "
            "intrinsic reference frame (front/back/left/right)."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator", "pose_estimator", "segmentation"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "anchor" not in params:
            raise KeyError("Required parameter 'anchor' is missing from skill input.")
        if "query_relation" not in params:
            raise KeyError("Required parameter 'query_relation' is missing from skill input.")
        obj = params["object"]
        anchor = params["anchor"]
        query = params["query_relation"]

        # Derive from pose_estimator tool
        if "pose_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'pose_estimator' is missing from facts.")
        pose_data = skill_input.facts["pose_estimator"]
        if "frame_poses" not in pose_data:
            raise KeyError("'frame_poses' is missing from pose_estimator output.")
        poses = pose_data["frame_poses"]
        anchor_fwd = None
        anchor_pos = None
        obj_pos = None

        for frame_data in poses.values():
            if isinstance(frame_data, dict):
                if anchor in frame_data and anchor_fwd is None:
                    anchor_fwd = frame_data[anchor].get("forward_vector")
                    anchor_pos = frame_data[anchor].get("position")
                if obj in frame_data and obj_pos is None:
                    obj_pos = frame_data[obj].get("position")
            if anchor_fwd and anchor_pos and obj_pos:
                break

        if not anchor_fwd or not anchor_pos or not obj_pos:
            return self.insufficient_data(
                "Missing pose data for allocentric reasoning from tools and parameters."
            )

        relative = _sub(obj_pos, anchor_pos)
        fwd = _norm(anchor_fwd)
        forward_component = _dot(relative, fwd)
        actual = "behind" if forward_component < 0 else "in_front"
        matches = actual == query

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if matches else "violated",
            answer=matches,
            explanation=(
                f"{obj} is {actual} {anchor} (forward component={forward_component:.2f}). "
                f"Query: '{query}' → {'matches' if matches else 'does NOT match'}."
            ),
            confidence=0.85,
            evidence={
                "actual_relation": actual, "query_relation": query,
                "forward_component": forward_component,
            },
        )
