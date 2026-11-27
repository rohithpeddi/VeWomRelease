"""
Skill S7: Size Constancy.

Checks whether an object's real-world (physical) size remains constant
even as its retinal/pixel size changes due to distance from camera.
Derives bbox areas from object_detector across frames.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class SizeConstancySkill(BaseSkill):
    """S7: verify that physical size stays constant across frames."""

    @property
    def name(self) -> str:
        return "size_constancy"

    @property
    def description(self) -> str:
        return (
            "Checks whether an object's physical size remains constant "
            "despite changes in retinal/pixel size due to varying "
            "distance from the camera."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        obj = params["object"]
        tolerance = params.get("tolerance", 0.15)

        # Derive retinal sizes and depths from tools
        if "object_detector" not in skill_input.facts:
            raise KeyError("Required tool output 'object_detector' is missing from facts.")
        if "depth_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'depth_estimator' is missing from facts.")
        det = skill_input.facts["object_detector"]
        depth_data = skill_input.facts["depth_estimator"]
        frame_dets = det.get("frame_detections", {})
        frame_depths = depth_data.get("frame_depths", {})

        measurements = []
        for frame_id, dets in frame_dets.items():
            if isinstance(dets, list):
                for d in dets:
                    if d.get("label") == obj:
                        bbox = d.get("bbox_2d", [0, 0, 0, 0])
                        w = abs(bbox[2] - bbox[0])
                        h = abs(bbox[3] - bbox[1])
                        retinal_area = w * h
                        depth = None
                        # Navigate nested schema:
                        # frame_depths[frame]["object_depths"][label] = {median_depth, ...}
                        if frame_id in frame_depths:
                            obj_depths = frame_depths[frame_id].get("object_depths", {})
                            depth_info = obj_depths.get(obj)
                            if isinstance(depth_info, dict):
                                depth = depth_info.get("median_depth", depth_info.get("mean_depth"))
                            elif isinstance(depth_info, (int, float)):
                                depth = depth_info
                        if retinal_area > 0:
                            measurements.append({
                                "frame": frame_id,
                                "retinal_area": retinal_area,
                                "depth": depth,
                            })

        if len(measurements) >= 2:
            # Compute physical size at each frame: retinal × depth²
            physical_sizes = []
            for m in measurements:
                if m["depth"] is not None and m["depth"] > 0:
                    physical_sizes.append(m["retinal_area"] * m["depth"] ** 2)

            if len(physical_sizes) >= 2:
                mean_ps = sum(physical_sizes) / len(physical_sizes)
                max_dev = max(abs(ps - mean_ps) / mean_ps for ps in physical_sizes)
                is_constant = max_dev <= tolerance

                return SkillResult(
                    skill_name=self.name,
                    execution_status="success",
                    physics_verdict="consistent" if is_constant else "violated",
                    answer=is_constant,
                    explanation=(
                        f"{obj}: max physical-size deviation is {max_dev:.1%} "
                        f"(threshold {tolerance:.0%}). "
                        f"{'Constant.' if is_constant else 'NOT constant — violated.'}"
                    ),
                    confidence=0.9,
                    evidence={
                        "source": "tool",
                        "max_deviation": max_dev,
                        "num_measurements": len(physical_sizes),
                    },
                )

        raise ValueError(
            "Insufficient multi-frame size/depth data from tools for '%s'. "
            "Need at least 2 measurements." % obj
        )
