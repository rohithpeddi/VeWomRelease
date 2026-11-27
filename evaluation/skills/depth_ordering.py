"""
Skill S5: Depth Ordering Query (Z-Ordering).

Determines the front-to-back ordering of objects using median depth
from the depth estimator tool, with voting across frames.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class DepthOrderingSkill(BaseSkill):
    """S5: determine front-to-back ordering from depth estimates."""

    @property
    def name(self) -> str:
        return "depth_ordering"

    @property
    def description(self) -> str:
        return (
            "Determines the front-to-back ordering of objects using "
            "median depth values from the depth estimator. Supports "
            "multi-frame voting for robust ordering."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "objects" not in params:
            raise KeyError("Required parameter 'objects' is missing from skill input.")
        objects = params["objects"]

        if len(objects) < 2:
            return self.insufficient_data("Need at least 2 objects to order, got %d." % len(objects))

        # Derive from tool facts
        if "depth_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'depth_estimator' is missing from facts.")
        depth_data = skill_input.facts["depth_estimator"]
        if "frame_depths" not in depth_data:
            raise KeyError("'frame_depths' is missing from depth_estimator output.")
        frame_depths = depth_data["frame_depths"]

        # Aggregate per-object median depths across all frames
        obj_depth_samples: Dict[str, list] = {o: [] for o in objects}
        for frame_info in frame_depths.values():
            obj_depths_frame = frame_info.get("object_depths", {})
            for obj in objects:
                if obj in obj_depths_frame:
                    d = obj_depths_frame[obj]
                    if isinstance(d, dict):
                        val = d.get("median_depth", d.get("mean_depth"))
                    elif isinstance(d, (int, float)):
                        val = d
                    else:
                        val = None
                    if val is not None:
                        obj_depth_samples[obj].append(val)

        # Build aggregated depth pairs
        depth_pairs = []
        for obj in objects:
            samples = obj_depth_samples[obj]
            if samples:
                depth_pairs.append((obj, sum(samples) / len(samples)))

        if len(depth_pairs) >= 2:
            sorted_objs = sorted(depth_pairs, key=lambda x: x[1])
            ordering = [o[0] for o in sorted_objs]

            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=ordering,
                explanation=(
                    "Depth ordering (front→back): "
                    + " < ".join(f"{o}({d:.2f})" for o, d in sorted_objs)
                    + ". Derived from depth_estimator tool."
                ),
                confidence=0.9,
                evidence={"source": "tool", "depths": dict(depth_pairs)},
            )

        return self.insufficient_data(
            "Insufficient depth data from tools: need at least 2 objects "
            "with depth samples, but got %d." % len(depth_pairs)
        )
