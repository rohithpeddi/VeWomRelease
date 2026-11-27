"""
Skill S10: Container Affordance Query.

Checks whether an object can physically fit inside a container given
their 3D dimensions and the container's aperture.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class ContainerAffordanceSkill(BaseSkill):
    """S10: check if an object fits inside a container."""

    @property
    def name(self) -> str:
        return "container_affordance"

    @property
    def description(self) -> str:
        return (
            "Checks whether an object can physically fit completely "
            "inside a container, considering 3D dimensions, aperture "
            "size, and possible orientations."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "segmentation", "geometry"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        if "container" not in params:
            raise KeyError("Required parameter 'container' is missing from skill input.")
        obj = params["object"]
        container = params["container"]

        # GeometryTool is a stateless calculator — it does not produce a
        # pre-computed "dimensions" dict.  Use parameters for dimensions.
        obj_dims = params.get("object_dims")
        cont_dims = params.get("container_inner_dims")
        aperture = params.get("aperture_dims")
        check_all = params.get("check_all_orientations", True)

        if not obj_dims or not cont_dims:
            return self.insufficient_data(
                "Missing object or container dimensions from tools and parameters."
            )

        # Check volume containment
        fits_volume = False
        if check_all:
            for perm in itertools.permutations(obj_dims):
                if all(o <= c for o, c in zip(perm, sorted(cont_dims, reverse=True))):
                    fits_volume = True
                    break
        else:
            fits_volume = all(o <= c for o, c in zip(sorted(obj_dims), sorted(cont_dims)))

        # Check aperture constraint
        fits_aperture = True
        if aperture:
            obj_2d = sorted(obj_dims)[:2]
            aperture_sorted = sorted(aperture)
            fits_aperture = all(o <= a for o, a in zip(obj_2d, aperture_sorted))

        fits = fits_volume and fits_aperture

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if fits else "violated",
            answer=fits,
            explanation=(
                f"{obj} {'fits' if fits else 'does NOT fit'} inside {container}. "
                f"Volume: {'OK' if fits_volume else 'FAIL'}. "
                f"Aperture: {'OK' if fits_aperture else 'FAIL'}."
            ),
            confidence=0.95,
            evidence={
                "object_dims": obj_dims, "container_inner_dims": cont_dims,
                "fits_volume": fits_volume, "fits_aperture": fits_aperture,
            },
        )
