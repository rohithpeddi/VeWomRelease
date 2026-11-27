"""
MaterialClassifierTool — material property estimation via VLM.

Classifies material properties of detected objects using
Qwen2.5-VL-7B-Instruct via vLLM. Uses object crops extracted
from SAM3 masks.

Backing model: Qwen2.5-VL-7B-Instruct (via vLLM).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from evaluation.tools.base_tool import BaseTool, ToolResult
from PIL import Image
try:
    import decord
except ImportError:
    decord = None
from evaluation.tools.backends.vlm_backend import VLMBackend

logger = logging.getLogger(__name__)

# Material property categories
MATERIAL_PROPERTIES = {
    "rigidity": ["rigid", "soft", "deformable", "elastic"],
    "transparency": ["opaque", "translucent", "transparent"],
    "surface": ["smooth", "rough", "textured"],
    "friction": ["low_friction", "medium_friction", "high_friction"],
    "material_type": [
        "metal", "wood", "plastic", "glass", "rubber",
        "fabric", "paper", "ceramic", "stone", "liquid",
    ],
}


class MaterialClassifierTool(BaseTool):
    """Classify material properties of objects using VLM."""

    def __init__(self, cache_dir=None, vlm=None, **kwargs):
        super().__init__(cache_dir=cache_dir, **kwargs)
        self._vlm = vlm

    @property
    def name(self) -> str:
        return "material_classifier"

    @property
    def description(self) -> str:
        return (
            "Classifies material properties of detected objects using "
            "vision-language model prompting. Returns rigidity, "
            "transparency, surface texture, friction estimate, and "
            "material type for each object."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Objects to classify materials for.",
                },
                "properties_to_check": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Which property axes to check. Options: "
                        "rigidity, transparency, surface, friction, material_type."
                    ),
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Classify materials in *video_path*.

        Pipeline:
        1. Load cached SAM3 detections to find best crop per object
        2. Extract object crops from the frame with largest mask area
        3. Run VLM (Qwen2.5-VL-7B via vLLM) for material classification

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "object_materials": {
                        "<label>": {
                            "rigidity": "rigid",
                            "transparency": "opaque",
                            "surface": "smooth",
                            "friction": "low_friction",
                            "material_type": "glass",
                            "restitution_estimate": 0.3,
                            "confidence": 0.85
                        }
                    }
                }
        """
        video_id = self._video_id(video_path)
        target_objects = kwargs.get("target_objects", [])

        logger.info(
            "MaterialClassifier: video=%s targets=%s", video_path, target_objects
        )

        # Load cached detections to find objects and best crops
        det_data = self._load_cached_detections(video_id)
        frame_detections = det_data.get("frame_detections", {})

        # Find the best frame for each object (largest mask area)
        best_crops = self._find_best_crops(
            video_path, frame_detections, target_objects
        )

        if not best_crops:
            logger.warning(
                "No object crops could be extracted for %s — "
                "returning empty material result.", video_path
            )
            return ToolResult(
                tool_name=self.name,
                video_id=video_id,
                data={"object_materials": {}},
                metadata={
                    "model": "Qwen2.5-VL-7B (vLLM)",
                    "property_categories": MATERIAL_PROPERTIES,
                    "note": "no_valid_crops",
                },
            )

        # Run VLM material classification
        object_materials = self._classify_materials(best_crops)

        data: Dict[str, Any] = {
            "object_materials": object_materials,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "Qwen2.5-VL-7B (vLLM)",
                "property_categories": MATERIAL_PROPERTIES,
            },
        )

    def _find_best_crops(
        self,
        video_path: str,
        frame_detections: Dict[str, list],
        target_objects: List[str],
    ) -> List[tuple]:
        """Find best crop for each object (frame with largest mask area).

        Returns list of (PIL.Image, object_name) tuples.
        """

        # Find best frame per detected object occurrence.  Detections do not
        # carry persistent instance IDs, so repeated labels are separated by
        # their per-frame occurrence index (label, label#2, ...).
        best_frame: Dict[str, tuple] = {}
        for frame_idx, dets in frame_detections.items():
            label_counts: Dict[str, int] = {}
            for det in dets:
                label = det.get("label", "")
                if target_objects and label not in target_objects:
                    continue
                count = label_counts.get(label, 0) + 1
                label_counts[label] = count
                object_key = label if count == 1 else f"{label}#{count}"
                area = det.get("mask_area_px", 0)
                if object_key not in best_frame or area > best_frame[object_key][2]:
                    best_frame[object_key] = (
                        int(frame_idx), det.get("bbox_2d"), area,
                        label, count - 1,
                    )

        if not best_frame:
            return []

        # Load the needed frames and extract crops
        try:
            if decord is None:
                raise ImportError("decord not installed")
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(video_path)

            crops = []
            for object_key, crop_info in best_frame.items():
                frame_idx, bbox, _, label, detection_index = crop_info
                if frame_idx >= len(vr):
                    continue
                frame = vr[frame_idx].asnumpy()
                if bbox:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        crop = Image.fromarray(frame[y1:y2, x1:x2])
                        crops.append((crop, object_key, label, detection_index))
            return crops
        except Exception as e:
            logger.warning("Failed to extract crops: %s", e)
            return []

    def _classify_materials(
        self, crops: List[tuple]
    ) -> Dict[str, Any]:
        """Run VLM material classification on object crops."""
        owns_vlm = self._vlm is None
        vlm = None
        try:
            if owns_vlm:
                vlm = VLMBackend.from_config()
                vlm.load()
            else:
                vlm = self._vlm

            vlm_inputs = [(crop, label) for crop, _key, label, _idx in crops]
            results = vlm.classify_materials_batch(vlm_inputs)

            object_materials = {}
            for crop_info, result in zip(crops, results):
                _, object_key, label, detection_index = crop_info
                material = dict(result) if isinstance(result, dict) else {}
                material.setdefault("label", label)
                material.setdefault("detection_index", detection_index)
                object_materials[object_key] = material
            return object_materials

        except Exception as e:
            raise RuntimeError(
                "VLM material classification failed: %s" % e
            ) from e
        finally:
            if owns_vlm and vlm is not None:
                vlm.unload()

    def _load_cached_detections(self, video_id: str) -> Dict[str, Any]:
        """Load cached object_detector results."""
        return self._load_upstream_cache("object_detector", video_id)
