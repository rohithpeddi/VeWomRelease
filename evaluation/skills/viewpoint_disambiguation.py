"""
Skill S4: Viewpoint Invariance & Disambiguation (VID).

Determines whether two objects truly touch (EC) in 3D or merely
appear to overlap (PO/TPP) due to a 2D viewpoint projection.
Uses depth, contact, and pose evidence to disambiguate.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class ViewpointDisambiguationSkill(BaseSkill):
    """S4: disambiguate 2D projection artefacts from real 3D contact."""

    @property
    def name(self) -> str:
        return "viewpoint_disambiguation"

    @property
    def description(self) -> str:
        return (
            "Determines whether two objects truly touch (EC) in 3D or "
            "merely appear to overlap due to 2D projection. Uses depth "
            "and contact evidence to disambiguate."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator", "contact_detector"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object_a" not in params:
            raise KeyError("Required parameter 'object_a' is missing from skill input.")
        if "object_b" not in params:
            raise KeyError("Required parameter 'object_b' is missing from skill input.")
        obj_a = params["object_a"]
        obj_b = params["object_b"]

        # Derive from tool facts
        if "depth_estimator" not in skill_input.facts:
            raise KeyError("Required tool output 'depth_estimator' is missing from facts.")
        if "contact_detector" not in skill_input.facts:
            raise KeyError("Required tool output 'contact_detector' is missing from facts.")
        depth_data = skill_input.facts["depth_estimator"]
        contact_data = skill_input.facts["contact_detector"]

        # --- Aggregate per-object depths across frames ---
        # Tool schema: frame_depths[frame]["object_depths"][label] = {mean_depth, median_depth, ...}
        frame_depths = depth_data.get("frame_depths", {})
        depths_a, depths_b = [], []
        for frame_info in frame_depths.values():
            obj_depths = frame_info.get("object_depths", {})
            if obj_a in obj_depths:
                d = obj_depths[obj_a]
                if isinstance(d, dict):
                    depths_a.append(d.get("median_depth", d.get("mean_depth")))
                elif isinstance(d, (int, float)):
                    depths_a.append(d)
            if obj_b in obj_depths:
                d = obj_depths[obj_b]
                if isinstance(d, dict):
                    depths_b.append(d.get("median_depth", d.get("mean_depth")))
                elif isinstance(d, (int, float)):
                    depths_b.append(d)

        depths_a = [d for d in depths_a if d is not None]
        depths_b = [d for d in depths_b if d is not None]
        depth_a = sum(depths_a) / len(depths_a) if depths_a else None
        depth_b = sum(depths_b) / len(depths_b) if depths_b else None

        # --- Find contact between the pair across frames ---
        # Tool schema: frame_contacts[frame]["objA__objB"] = {in_contact, ...}
        frame_contacts = contact_data.get("frame_contacts", {})
        pair_keys = [f"{obj_a}__{obj_b}", f"{obj_b}__{obj_a}"]
        contact_pair = None
        for fc in frame_contacts.values():
            for pk in pair_keys:
                if pk in fc:
                    contact_pair = fc[pk]
                    break
            if contact_pair is not None:
                break

        has_depth = depth_a is not None and depth_b is not None
        has_contact = contact_pair is not None

        if not has_depth or not has_contact:
            raise ValueError(
                "Insufficient tool evidence for viewpoint disambiguation of "
                "'%s' vs '%s': has_depth=%s, has_contact=%s." % (obj_a, obj_b, has_depth, has_contact)
            )

        depth_diff = abs(depth_a - depth_b)
        in_contact = contact_pair.get("in_contact", False)

        if in_contact and depth_diff < 0.1:
            actual = "EC"
            explanation = (
                f"Contact detected AND depth difference is small "
                f"({depth_diff:.3f}): {obj_a} and {obj_b} truly touch in 3D."
            )
        elif not in_contact and depth_diff > 0.1:
            actual = "DC_projected"
            explanation = (
                f"No contact AND depth separation ({depth_diff:.3f}): "
                f"apparent overlap is a 2D projection artefact."
            )
        else:
            actual = "ambiguous"
            explanation = "Mixed evidence — cannot disambiguate definitively."

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if actual != "ambiguous" else "indeterminate",
            answer=actual,
            explanation=explanation,
            confidence=0.9 if actual != "ambiguous" else 0.5,
            evidence={
                "depth_a": depth_a, "depth_b": depth_b,
                "depth_diff": depth_diff, "contact": contact_pair,
            },
        )
