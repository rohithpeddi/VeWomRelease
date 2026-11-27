"""
Skill S6: Solidity Violation (Drawbridge).

Checks whether an object's disappearance behind a screen violates
the solidity constraint — a taller object cannot fully vanish behind
a shorter solid screen.

Derives heights from object_detector bounding boxes before falling
back to parameters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class SolidityViolationSkill(BaseSkill):
    """S6: detect solidity violations (drawbridge problem)."""

    @property
    def name(self) -> str:
        return "solidity_violation"

    @property
    def description(self) -> str:
        return (
            "Checks whether an object's disappearance behind a screen "
            "violates solidity. If the object is taller than the screen, "
            "part of it must remain visible — full disappearance is a "
            "physics violation."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator", "segmentation", "geometry", "object_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "screen" not in params:
            raise KeyError("Required parameter 'screen' is missing from skill input.")
        obj = params["object"]
        screen = params["screen"]

        # --- Derive heights from tool evidence first ---
        obj_height = self._get_height_from_tools(obj, skill_input.facts)
        screen_height = self._get_height_from_tools(screen, skill_input.facts)

        # --- Derive fully_disappears from tracker evidence ---
        fully_disappears = self._get_disappearance_from_tools(obj, skill_input.facts)

        if obj_height is None:
            raise ValueError(
                "Cannot determine object height for '%s' from tool evidence." % obj
            )
        if screen_height is None:
            raise ValueError(
                "Cannot determine screen height for '%s' from tool evidence." % screen
            )

        if fully_disappears is None:
            raise ValueError(
                "Cannot determine if '%s' fully disappears from tool evidence." % obj
            )


        taller_than_screen = obj_height > screen_height

        if taller_than_screen and fully_disappears:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="violated",
                answer=True,
                explanation=(
                    f"{obj} (height={obj_height:.1f}) is taller than "
                    f"{screen} (height={screen_height:.1f}), yet fully "
                    f"disappears — this violates solidity."
                ),
                confidence=0.95,
                evidence={
                    "object_height": obj_height, "screen_height": screen_height,
                    "taller_than_screen": True, "fully_disappears": True,
                    "solidity_violated": True,
                },
            )
        elif taller_than_screen and not fully_disappears:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=False,
                explanation=(
                    f"{obj} is taller than {screen} and remains partially "
                    f"visible — consistent with solidity."
                ),
                confidence=0.95,
                evidence={
                    "object_height": obj_height, "screen_height": screen_height,
                    "taller_than_screen": True, "fully_disappears": False,
                    "solidity_violated": False,
                },
            )
        else:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=False,
                explanation=(
                    f"{obj} (height={obj_height:.1f}) is shorter than or equal to "
                    f"{screen} (height={screen_height:.1f}), so disappearance "
                    f"is physically valid."
                ),
                confidence=0.95,
                evidence={
                    "object_height": obj_height, "screen_height": screen_height,
                    "taller_than_screen": False, "fully_disappears": fully_disappears,
                    "solidity_violated": False,
                },
            )

    @staticmethod
    def _get_height_from_tools(label: str, facts: Dict[str, Any]) -> Optional[float]:
        """Try to extract height from object_detector bounding boxes."""
        det = facts.get("object_detector", {})
        frame_dets = det.get("frame_detections", {})
        heights = []
        for frame_data in frame_dets.values():
            if isinstance(frame_data, list):
                for d in frame_data:
                    if d.get("label") == label:
                        bbox = d.get("bbox_2d", [0, 0, 0, 0])
                        h = abs(bbox[3] - bbox[1])
                        if h > 0:
                            heights.append(h)
        return max(heights) if heights else None

    @staticmethod
    def _get_disappearance_from_tools(label: str, facts: Dict[str, Any]) -> Optional[bool]:
        """Check if the object fully disappears by looking at tracker data."""
        tracker = facts.get("object_tracker", {})
        tracks = tracker.get("tracks", {})
        for tid, track in tracks.items():
            if track.get("label") == label:
                occluded = track.get("frames_occluded", [])
                visible = track.get("frames_visible", [])
                if occluded and visible:
                    last_visible = max(visible)
                    last_occluded = max(occluded)
                    return last_occluded > last_visible
        return None
