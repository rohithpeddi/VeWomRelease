"""
ContactDetectorTool — surface contact and collision detection.

Determines whether objects are in physical contact per frame using
bounding box overlap and depth proximity analysis from cached SAM3
masks and DA3 depth maps.

Pure computation — no model needed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


def _detect_contact_bbox(
    bbox_a: List[float],
    bbox_b: List[float],
    depth_a: float,
    depth_b: float,
    contact_threshold_px: float = 5.0,
    depth_threshold_m: float = 0.3,
) -> Tuple[bool, float, str]:
    """Determine contact between two objects from bbox + depth.

    Returns (in_contact, contact_area_px, contact_type).
    Contact types use ActionGenome-style predicates:
    ``"touching"``, ``"leaning_on"``, ``"not_contacting"``.
    """
    x1a, y1a, x2a, y2a = bbox_a
    x1b, y1b, x2b, y2b = bbox_b

    # Intersection
    ix1 = max(x1a, x1b)
    iy1 = max(y1a, y1b)
    ix2 = min(x2a, x2b)
    iy2 = min(y2a, y2b)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h

    depth_delta = abs(depth_a - depth_b)

    if inter_area == 0:
        # Check proximity (externally connected)
        gap_x = max(0, max(x1a, x1b) - min(x2a, x2b))
        gap_y = max(0, max(y1a, y1b) - min(y2a, y2b))
        dist = np.sqrt(gap_x**2 + gap_y**2)

        if dist < contact_threshold_px and depth_delta < depth_threshold_m:
            return True, 0.0, "leaning_on"
        return False, 0.0, "not_contacting"

    # Have overlap — check if depth is similar enough for real contact
    if depth_delta > depth_threshold_m:
        return False, float(inter_area), "not_contacting"

    # Classify contact type by area
    min_area = min(
        (x2a - x1a) * (y2a - y1a),
        (x2b - x1b) * (y2b - y1b),
    )
    overlap_ratio = inter_area / max(1, min_area)

    if overlap_ratio > 0.3:
        return True, float(inter_area), "touching"
    else:
        return True, float(inter_area), "leaning_on"


class ContactDetectorTool(BaseTool):
    """Detect physical contact events between objects."""

    @property
    def name(self) -> str:
        return "contact_detector"

    @property
    def description(self) -> str:
        return (
            "Detects physical contact and collision events between "
            "object pairs per frame using bounding volume overlap, "
            "mask intersection, and depth proximity analysis."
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
                    "description": "Object pairs to check for contact.",
                },
                "contact_threshold_px": {
                    "type": "number",
                    "description": "Pixel distance threshold for contact.",
                    "default": 5.0,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Detect contacts in *video_path*.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_contacts": {
                        "<frame_idx>": {
                            "<objA>__<objB>": {
                                "in_contact": bool,
                                "contact_area_px": float,
                                "contact_type": "surface" | "edge" | "none"
                            }
                        }
                    },
                    "contact_events": [
                        {"pair": [str, str], "start_frame": int,
                         "end_frame": int, "duration_frames": int}
                    ]
                }
        """
        video_id = self._video_id(video_path)
        pairs = kwargs.get("pairs", [])
        contact_threshold = kwargs.get("contact_threshold_px", 5.0)

        logger.info("ContactDetector: video=%s pairs=%s", video_path, pairs)

        # Load cached detections and depth
        det_data = self._load_cached("object_detector", video_id)
        depth_data = self._load_cached("depth_estimator", video_id)

        frame_detections = det_data.get("frame_detections", {})
        frame_depths = depth_data.get("frame_depths", {})

        requested_pairs = [tuple(pair) for pair in pairs] if pairs else []

        frame_contacts: Dict[str, Dict[str, Any]] = {}
        contact_state: Dict[str, List[int]] = {}

        for frame_idx, dets in frame_detections.items():
            obj_depths = frame_depths.get(frame_idx, {}).get("object_depths", {})
            instances: List[Dict[str, Any]] = []
            label_to_instances: Dict[str, List[Dict[str, Any]]] = {}
            label_counts: Dict[str, int] = {}

            for det_idx, det in enumerate(dets):
                label = str(det.get("label", ""))
                if not label:
                    continue
                count = label_counts.get(label, 0) + 1
                label_counts[label] = count
                depth_key = label if count == 1 else f"{label}#{count}"
                depth_info = obj_depths.get(depth_key, obj_depths.get(label, {}))
                if isinstance(depth_info, dict):
                    depth = depth_info.get("mean_depth", 0.0)
                elif isinstance(depth_info, (int, float)):
                    depth = float(depth_info)
                else:
                    depth = 0.0

                inst = {
                    "id": f"{label}_{det_idx}",
                    "label": label,
                    "bbox": det.get("bbox_2d", [0, 0, 0, 0]),
                    "depth": depth,
                }
                instances.append(inst)
                label_to_instances.setdefault(label, []).append(inst)

            contacts: Dict[str, Any] = {}
            frame_pairs: List[tuple[Dict[str, Any], Dict[str, Any]]] = []

            if requested_pairs:
                for obj_a, obj_b in requested_pairs:
                    matches_a = label_to_instances.get(obj_a, [])
                    matches_b = label_to_instances.get(obj_b, [])
                    if not matches_a or not matches_b:
                        key = f"{obj_a}__{obj_b}"
                        contacts[key] = {
                            "in_contact": False,
                            "contact_area_px": 0.0,
                            "contact_type": "none",
                        }
                        contact_state.setdefault(key, [])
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
                in_contact, area, ctype = _detect_contact_bbox(
                    inst_a["bbox"], inst_b["bbox"],
                    inst_a["depth"], inst_b["depth"],
                    contact_threshold,
                )
                contacts[key] = {
                    "in_contact": in_contact,
                    "contact_area_px": area,
                    "contact_type": ctype,
                    "source_label": inst_a["label"],
                    "target_label": inst_b["label"],
                }
                contact_state.setdefault(key, [])
                if in_contact:
                    contact_state[key].append(int(frame_idx))

            frame_contacts[frame_idx] = contacts

        # Detect contiguous contact events
        contact_events = []
        for key, frames_in_contact in contact_state.items():
            if not frames_in_contact:
                continue
            obj_a, obj_b = key.split("__")
            frames_sorted = sorted(frames_in_contact)
            start = frames_sorted[0]
            for i in range(1, len(frames_sorted)):
                if frames_sorted[i] != frames_sorted[i - 1] + 1:
                    contact_events.append({
                        "pair": [obj_a, obj_b],
                        "start_frame": start,
                        "end_frame": frames_sorted[i - 1],
                        "duration_frames": frames_sorted[i - 1] - start + 1,
                    })
                    start = frames_sorted[i]
            contact_events.append({
                "pair": [obj_a, obj_b],
                "start_frame": start,
                "end_frame": frames_sorted[-1],
                "duration_frames": frames_sorted[-1] - start + 1,
            })

        data: Dict[str, Any] = {
            "num_frames": len(frame_contacts),
            "frame_contacts": frame_contacts,
            "contact_events": contact_events,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"pairs_requested": pairs},
        )

    def _load_cached(self, tool_name: str, video_id: str) -> Dict[str, Any]:
        """Load cached tool results."""
        return self._load_upstream_cache(tool_name, video_id)
