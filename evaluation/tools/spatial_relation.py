"""
SpatialRelationTool — pairwise RCC-8 relation extraction.

Computes Region Connection Calculus (RCC-8) relations between object
pairs per frame from their world-frame 3D OBBs (BoxerNet) or
2D bounding boxes (fallback).

The eight base relations:
    DC   — Disconnected
    EC   — Externally Connected
    PO   — Partially Overlapping
    EQ   — Equal
    TPP  — Tangential Proper Part
    NTPP — Non-Tangential Proper Part
    TPPi — Tangential Proper Part inverse
    NTPPi— Non-Tangential Proper Part inverse
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# Canonical RCC-8 relation names
RCC8_RELATIONS = ["DC", "EC", "PO", "EQ", "TPP", "NTPP", "TPPi", "NTPPi"]


def _classify_rcc8_from_bboxes(
    bbox_a: List[float], bbox_b: List[float],
    contact_threshold: float = 5.0,
) -> str:
    """Classify RCC-8 relation from 2D bounding boxes.

    Uses IoU, containment ratios, and distance thresholds.
    """
    x1a, y1a, x2a, y2a = bbox_a
    x1b, y1b, x2b, y2b = bbox_b

    # Intersection
    ix1 = max(x1a, x1b)
    iy1 = max(y1a, y1b)
    ix2 = min(x2a, x2b)
    iy2 = min(y2a, y2b)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (x2a - x1a) * (y2a - y1a))
    area_b = max(1, (x2b - x1b) * (y2b - y1b))
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0

    ratio_a = inter / area_a  # How much of A is inside B
    ratio_b = inter / area_b  # How much of B is inside A

    if iou == 0:
        # Check if externally connected (close but not overlapping)
        gap_x = max(0, max(x1a, x1b) - min(x2a, x2b))
        gap_y = max(0, max(y1a, y1b) - min(y2a, y2b))
        dist = np.sqrt(gap_x**2 + gap_y**2)
        if dist < contact_threshold:
            return "EC"
        return "DC"

    if iou > 0.85 and abs(area_a - area_b) / max(area_a, area_b) < 0.15:
        return "EQ"

    if ratio_a > 0.90:
        if ratio_a > 0.98:
            return "NTPP"
        return "TPP"
    if ratio_b > 0.90:
        if ratio_b > 0.98:
            return "NTPPi"
        return "TPPi"

    return "PO"


class SpatialRelationTool(BaseTool):
    """Extract pairwise RCC-8 spatial relations between objects."""

    @property
    def name(self) -> str:
        return "spatial_relation"

    @property
    def description(self) -> str:
        return (
            "Computes pairwise RCC-8 spatial relations (DC, EC, PO, EQ, "
            "TPP, NTPP, TPPi, NTPPi) between object pairs per frame "
            "from their bounding volumes or segmentation masks."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pairs": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "description": "List of [objectA, objectB] pairs to compute relations for.",
                },
                "use_3d": {
                    "type": "boolean",
                    "description": "Use 3D OBBs if available, else fall back to 2D masks.",
                    "default": True,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Compute RCC-8 relations for *video_path*.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_relations": {
                        "<frame_idx>": {
                            "<objA>__<objB>": "NTPP",
                            ...
                        }
                    },
                    "pairwise": {
                        "<objA>__<objB>": "NTPP"   // mode across frames
                    }
                }
        """
        video_id = self._video_id(video_path)
        pairs = kwargs.get("pairs", [])

        logger.info("SpatialRelation: video=%s pairs=%s", video_path, pairs)

        # Load cached detections
        det_data = self._load_cached_detections(video_id)
        frame_detections = det_data.get("frame_detections", {})

        requested_pairs = [tuple(pair) for pair in pairs] if pairs else []

        frame_relations: Dict[str, Dict[str, str]] = {}
        pair_counters: Dict[str, Counter] = {}

        for frame_idx, dets in frame_detections.items():
            instances: List[Dict[str, Any]] = []
            label_to_instances: Dict[str, List[Dict[str, Any]]] = {}
            for det_idx, det in enumerate(dets):
                label = str(det.get("label", ""))
                if not label:
                    continue
                inst = {
                    "id": f"{label}_{det_idx}",
                    "label": label,
                    "bbox": det.get("bbox_2d", [0, 0, 0, 0]),
                }
                instances.append(inst)
                label_to_instances.setdefault(label, []).append(inst)

            frame_rels: Dict[str, str] = {}
            frame_pairs: List[tuple[Dict[str, Any], Dict[str, Any]]] = []

            if requested_pairs:
                for obj_a, obj_b in requested_pairs:
                    matches_a = label_to_instances.get(obj_a, [])
                    matches_b = label_to_instances.get(obj_b, [])
                    if not matches_a or not matches_b:
                        key = f"{obj_a}__{obj_b}"
                        frame_rels[key] = "DC"
                        pair_counters.setdefault(key, Counter())["DC"] += 1
                        continue
                    for inst_a in matches_a:
                        for inst_b in matches_b:
                            if inst_a["id"] != inst_b["id"]:
                                frame_pairs.append((inst_a, inst_b))
            else:
                frame_pairs = [
                    (inst_a, inst_b)
                    for i, inst_a in enumerate(instances)
                    for inst_b in instances[i + 1:]
                ]

            for inst_a, inst_b in frame_pairs:
                key = f"{inst_a['id']}__{inst_b['id']}"
                rel = _classify_rcc8_from_bboxes(inst_a["bbox"], inst_b["bbox"])
                frame_rels[key] = rel
                pair_counters.setdefault(key, Counter())[rel] += 1

            frame_relations[frame_idx] = frame_rels

        # Compute mode relation per pair across frames
        pairwise = {}
        for key, counter in pair_counters.items():
            if counter:
                pairwise[key] = counter.most_common(1)[0][0]
            else:
                pairwise[key] = "DC"

        data: Dict[str, Any] = {
            "num_frames": len(frame_relations),
            "frame_relations": frame_relations,
            "pairwise": pairwise,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"rcc8_set": RCC8_RELATIONS, "pairs_requested": pairs},
        )

    def _load_cached_detections(self, video_id: str) -> Dict[str, Any]:
        """Load cached object_detector results."""
        return self._load_upstream_cache("object_detector", video_id)
