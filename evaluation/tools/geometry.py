"""
GeometryTool — 3D geometry utilities.

Pure-geometry computations: volume, centre of mass, polygon
intersection, 3D IoU, support fraction, and fit checks.
No model inference — computes from structured inputs.

Backing: Shapely (2D), trimesh (3D), NumPy.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from evaluation.tools.base_tool import BaseTool, ToolResult
import itertools
from shapely.geometry import Polygon as ShapelyPolygon

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Standalone geometry helpers (usable outside the tool framework)
# ──────────────────────────────────────────────────────────────────────

def box_volume(extents: List[float]) -> float:
    """Volume of an axis-aligned box with *extents* = [w, h, d]."""
    w, h, d = extents
    return abs(w * h * d)


def box_iou_3d(
    center_a: List[float], extents_a: List[float],
    center_b: List[float], extents_b: List[float],
) -> float:
    """Axis-aligned 3D IoU between two boxes."""
    overlap = 1.0
    union_terms = []
    for i in range(3):
        a_min = center_a[i] - extents_a[i] / 2
        a_max = center_a[i] + extents_a[i] / 2
        b_min = center_b[i] - extents_b[i] / 2
        b_max = center_b[i] + extents_b[i] / 2
        inter = max(0.0, min(a_max, b_max) - max(a_min, b_min))
        overlap *= inter
    vol_a = box_volume(extents_a)
    vol_b = box_volume(extents_b)
    union = vol_a + vol_b - overlap
    return overlap / union if union > 0 else 0.0


def can_fit_inside(
    obj_dims: List[float], container_inner_dims: List[float],
    check_all_orientations: bool = True,
) -> bool:
    """Check if object can fit inside container (axis-aligned or any rotation).

    Parameters
    ----------
    obj_dims : [w, h, d]
    container_inner_dims : [W, H, D]
    check_all_orientations : if True, try all 6 axis-aligned orientations.
    """

    if check_all_orientations:
        for perm in itertools.permutations(obj_dims):
            if all(o <= c for o, c in zip(perm, sorted(container_inner_dims, reverse=True))):
                return True
        return False
    else:
        return all(
            o <= c
            for o, c in zip(
                sorted(obj_dims), sorted(container_inner_dims),
            )
        )


def support_fraction(
    base_polygon: List[List[float]],
    support_polygon: List[List[float]],
) -> float:
    """Fraction of *base_polygon* area overlapping *support_polygon*.

    Both polygons are 2D (projected onto the support plane).
    Returns a value in [0, 1].
    """
    try:

        base = ShapelyPolygon(base_polygon)
        support = ShapelyPolygon(support_polygon)
        if base.area == 0:
            return 0.0
        intersection = base.intersection(support)
        return intersection.area / base.area
    except ImportError:
        logger.warning("shapely not installed; returning 0.0 for support_fraction")
        return 0.0


def point_in_polygon(point: List[float], polygon: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon test (2D)."""
    x, y = point[0], point[1]
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def euclidean_distance(a: List[float], b: List[float]) -> float:
    """Euclidean distance between two points of any dimensionality."""
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


class GeometryTool(BaseTool):
    """3D geometry computations on structured inputs."""

    @property
    def name(self) -> str:
        return "geometry"

    @property
    def description(self) -> str:
        return (
            "Pure geometry computations: volume, centre of mass, "
            "polygon intersection area, 3D IoU, support fraction, "
            "and containment fit checks. Operates on structured "
            "inputs from other tools — no model inference."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": [
                        "volume", "iou_3d", "fit_check",
                        "support_fraction", "com_projection",
                        "distance",
                    ],
                    "description": "Which geometry operation to run.",
                },
                "inputs": {
                    "type": "object",
                    "description": "Operation-specific inputs.",
                },
            },
            "required": ["operation", "inputs"],
        }

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run a geometry operation.

        This tool typically operates on pre-extracted structured data
        rather than raw video, but follows the same caching interface.

        Returns
        -------
        ToolResult
            ``data`` format depends on the *operation*:

            - ``"volume"``: ``{"volume": float}``
            - ``"iou_3d"``: ``{"iou": float}``
            - ``"fit_check"``: ``{"fits": bool}``
            - ``"support_fraction"``: ``{"fraction": float, "stable": bool}``
            - ``"com_projection"``: ``{"inside_support": bool}``
            - ``"distance"``: ``{"distance": float}``
        """
        video_id = self._video_id(video_path)
        operation = kwargs.get("operation", "")
        inputs = kwargs.get("inputs", {})

        logger.info("Geometry: op=%s video=%s", operation, video_path)

        result_data: Dict[str, Any] = {}

        if operation == "volume":
            if "extents" not in inputs:
                raise KeyError("Required input 'extents' is missing for 'volume' operation.")
            extents = inputs["extents"]
            result_data = {"volume": box_volume(extents)}

        elif operation == "iou_3d":
            result_data = {
                "iou": box_iou_3d(
                    inputs["center_a"], inputs["extents_a"],
                    inputs["center_b"], inputs["extents_b"],
                )
            }

        elif operation == "fit_check":
            result_data = {
                "fits": can_fit_inside(
                    inputs["object_dims"],
                    inputs["container_inner_dims"],
                    inputs.get("check_all_orientations", True),
                )
            }

        elif operation == "support_fraction":
            frac = support_fraction(
                inputs["base_polygon"],
                inputs["support_polygon"],
            )
            threshold = inputs.get("stability_threshold", 0.5)
            result_data = {"fraction": frac, "stable": frac >= threshold}

        elif operation == "com_projection":
            result_data = {
                "inside_support": point_in_polygon(
                    inputs["com_2d"], inputs["support_polygon"],
                )
            }

        elif operation == "distance":
            result_data = {
                "distance": euclidean_distance(inputs["point_a"], inputs["point_b"])
            }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=result_data,
            metadata={"operation": operation},
        )
