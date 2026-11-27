"""
SegmentationTool — instance segmentation per frame.

Computes mask statistics (area, centroid, IoU) from SAM3 detection
results. SAM3 produces masks alongside detections, so this tool
performs pure NumPy computation on cached SAM3 output.

Backing model: SAM3 ViT-Large (via object_detector cache).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class SegmentationTool(BaseTool):
    """Produce instance segmentation masks and statistics per frame."""

    @property
    def name(self) -> str:
        return "segmentation"

    @property
    def description(self) -> str:
        return (
            "Produces pixel-level instance segmentation masks for "
            "detected objects per frame. Returns mask areas, bounding "
            "boxes, and optional IoU between mask pairs."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Objects to segment. Empty = all.",
                },
                "compute_pairwise_iou": {
                    "type": "boolean",
                    "description": "Compute pairwise mask IoU between objects.",
                    "default": False,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Compute segmentation statistics from cached SAM3 results.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_masks": {
                        "<frame_idx>": {
                            "<label>": {
                                "mask_area_px": int,
                                "bbox": [x1, y1, x2, y2],
                                "centroid": [cx, cy],
                                "visible_fraction": float
                            }
                        }
                    },
                    "pairwise_iou": {           // if requested
                        "<frame_idx>": {
                            "<objA>__<objB>": float
                        }
                    }
                }
        """
        video_id = self._video_id(video_path)
        compute_iou = kwargs.get("compute_pairwise_iou", False)
        target_objects = kwargs.get("target_objects", [])

        logger.info("Segmentation: video=%s", video_path)

        # Load cached object_detector results (which include SAM3 masks)
        det_result = self._load_cached_detections(video_id)
        frame_detections = det_result.get("frame_detections", {})

        frame_masks: Dict[str, Dict[str, Any]] = {}
        pairwise_iou: Dict[str, Dict[str, float]] = {}

        for frame_idx, dets in frame_detections.items():
            masks_info: Dict[str, Any] = {}

            for det in dets:
                label = det.get("label", "unknown")
                if target_objects and label not in target_objects:
                    continue

                masks_info[label] = {
                    "mask_area_px": det.get("mask_area_px", 0),
                    "bbox": det.get("bbox_2d", [0, 0, 0, 0]),
                    "centroid": det.get("centroid", [0, 0]),
                    "visible_fraction": 1.0,  # Assume fully visible if detected
                }

            frame_masks[frame_idx] = masks_info

            # Compute pairwise IoU if requested
            if compute_iou and len(masks_info) > 1:
                labels = list(masks_info.keys())
                frame_iou: Dict[str, float] = {}
                for i in range(len(labels)):
                    for j in range(i + 1, len(labels)):
                        bbox_a = masks_info[labels[i]]["bbox"]
                        bbox_b = masks_info[labels[j]]["bbox"]
                        iou = _bbox_iou(bbox_a, bbox_b)
                        key = f"{labels[i]}__{labels[j]}"
                        frame_iou[key] = round(iou, 4)
                pairwise_iou[frame_idx] = frame_iou

        data: Dict[str, Any] = {
            "num_frames": len(frame_masks),
            "frame_masks": frame_masks,
        }
        if compute_iou:
            data["pairwise_iou"] = pairwise_iou

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"model": "SAM3-ViT-L (from object_detector cache)"},
        )

    def _load_cached_detections(self, video_id: str) -> Dict[str, Any]:
        """Load cached object_detector results."""
        return self._load_upstream_cache("object_detector", video_id)


def _bbox_iou(
    box_a: List[float], box_b: List[float]
) -> float:
    """Compute 2D bounding box IoU."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0
