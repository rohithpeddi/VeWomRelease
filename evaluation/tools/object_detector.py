"""
ObjectDetectorTool — 2D/3D object detection per frame.

Detects objects in video frames using SAM3 for 2D detection +
segmentation and BoxerNet for 3D OBB lifting. Object names are
discovered via VLM (Qwen2.5-VL-7B) or provided as parameters.

Backing models: Qwen2.5-VL-7B (vLLM) + SAM3 ViT-L + BoxerNet.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import decord
except ImportError:
    decord = None  # optional — falls back to imageio
import imageio.v3 as iio
import numpy as np

from evaluation.tools.backends.sam3_backend import SAM3Backend
from evaluation.tools.backends.vlm_backend import VLMBackend
from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ObjectDetectorTool(BaseTool):
    """Detect and localise objects in each video frame."""

    @property
    def name(self) -> str:
        return "object_detector"

    @property
    def description(self) -> str:
        return (
            "Detects objects in video frames, returns per-frame 2D bounding "
            "boxes (xyxy), class labels, confidence scores, and (when depth "
            "is available) estimated 3D oriented bounding boxes."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of object names to detect. "
                        "If empty, detect all visible objects."
                    ),
                },
                "frame_interval": {
                    "type": "integer",
                    "description": (
                        "Sample every N-th frame. Default 1 (every frame)."
                    ),
                    "default": 1,
                },
                "confidence_threshold": {
                    "type": "number",
                    "description": "Minimum detection confidence.",
                    "default": 0.3,
                },
            },
        }

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run object detection on *video_path*.

        Pipeline:
        1. Discover objects via VLM (if no target_objects provided)
        2. Detect + segment via SAM3 using discovered object names
        3. Lift to 3D OBBs via BoxerNet (if depth cache available)

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_detections": {
                        "<frame_idx>": [
                            {
                                "label": str,
                                "bbox_2d": [x1, y1, x2, y2],
                                "confidence": float,
                                "mask_area_px": int,
                                "centroid": [cx, cy],
                                "obb_3d": {  # optional
                                    "center": [x, y, z],
                                    "extents": [w, h, d],
                                    "rotation": [r00,...,r22]
                                }
                            },
                            ...
                        ]
                    },
                    "unique_objects": ["cup", "table", ...]
                }
        """
        target_objects = kwargs.get("target_objects", [])
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval"))
        confidence_threshold = kwargs.get("confidence_threshold", 0.3)

        video_id = self._video_id(video_path)
        logger.info(
            "ObjectDetector: video=%s targets=%s interval=%d thresh=%.2f",
            video_path, target_objects, frame_interval, confidence_threshold,
        )

        # Step 1: Discover objects if not provided
        if not target_objects:
            target_objects = self._discover_objects(video_path)
        if not target_objects:
            raise RuntimeError(
                "No objects discovered or provided for video: %s. "
                "Provide target_objects parameter or ensure VLM discovery succeeds." % video_path
            )

        # Step 2: Load video frames
        frames = self._load_frames(video_path, frame_interval)
        if not frames:
            raise RuntimeError(
                "No frames could be loaded from video: %s" % video_path
            )

        # Step 3: Run SAM3 detection + segmentation
        sam3_result = self._run_sam3(frames, target_objects, confidence_threshold)

        # Step 4: Optionally attach 3D OBBs from BoxerNet cache
        frame_detections = sam3_result.get("frame_detections", {})
        self._attach_3d_obbs(video_id, frame_detections)

        data: Dict[str, Any] = {
            "num_frames": len(frames),
            "frame_detections": frame_detections,
            "unique_objects": sam3_result.get("unique_objects", []),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "SAM3-ViT-L + BoxerNet",
                "confidence_threshold": confidence_threshold,
                "frame_interval": frame_interval,
                "target_objects": target_objects,
            },
        )

    # -- helper methods ---------------------------------------------------

    def _discover_objects(self, video_path: str) -> List[str]:
        """Try to load cached VLM discovery or run VLM backend."""
        video_id = self._video_id(video_path)
        cache_path = self.cache_dir / video_id / "vlm_discovery.json"

        if cache_path.exists():
            with open(cache_path) as f:
                wrapper = json.load(f)
            data = wrapper.get("data", wrapper) if isinstance(wrapper, dict) else {}
            if "objects" not in data:
                raise KeyError(
                    "VLM discovery cache at '%s' missing 'objects' key." % cache_path
                )
            return data["objects"]

        # Try running VLM backend directly
        vlm = None
        try:
            from configs import load_base_config
            _cfg = load_base_config()
            _pipeline_cfg = _cfg.get("pipeline") or {}
            _num_frames = _pipeline_cfg["vlm_discovery_num_frames"]
            vlm = VLMBackend()
            vlm.load()
            objects = vlm.discover_objects(video_path, num_frames=_num_frames)

            # Cache the result
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"objects": objects}, f)
            return objects
        except Exception as e:
            raise RuntimeError(
                "VLM object discovery failed for video '%s': %s" % (video_path, e)
            ) from e
        finally:
            if vlm is not None:
                vlm.unload()

    def _load_frames(self, video_path: str, frame_interval: int = 1):
        """Load video frames at the given interval."""
        try:
            if decord is None:
                raise ImportError("decord not installed")
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(video_path)
            total = len(vr)
            if total == 0:
                raise RuntimeError(
                    "Video file '%s' contains 0 frames." % video_path
                )
            indices = list(range(0, total, frame_interval))
            return [vr[i].asnumpy() for i in indices]
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning("decord failed (%s), trying imageio", e)
            try:
                frames = list(iio.imiter(video_path))
                if not frames:
                    raise RuntimeError(
                        "imageio loaded 0 frames from video: %s" % video_path
                    )
                return frames[::frame_interval]
            except RuntimeError:
                raise
            except Exception as e2:
                raise RuntimeError(
                    "Failed to load frames from video '%s' with both decord and imageio: %s"
                    % (video_path, e2)
                ) from e2

    def _run_sam3(
        self, frames, text_prompts, confidence_threshold
    ) -> Dict[str, Any]:
        """Run SAM3 detection or load from cache."""
        sam3 = None
        try:
            sam3 = SAM3Backend()
            sam3.load()
            result = sam3.detect_and_segment(
                frames, text_prompts, confidence_threshold
            )
            return result
        except Exception as e:
            raise RuntimeError(
                "SAM3 detection failed for video: %s" % e
            ) from e
        finally:
            if sam3 is not None:
                sam3.unload()

    def _attach_3d_obbs(
        self, video_id: str, frame_detections: Dict[str, Any]
    ) -> None:
        """Attach 3D OBBs from BoxerNet cache if available."""
        boxer_cache = self.cache_dir / video_id / "boxer_3d_obbs.json"
        if not boxer_cache.exists():
            return

        try:
            with open(boxer_cache) as f:
                obb_data = json.load(f)

            for frame_idx, dets in frame_detections.items():
                frame_obbs = obb_data.get(frame_idx, [])
                for det, obb in zip(dets, frame_obbs):
                    det["obb_3d"] = obb
        except Exception as e:
            logger.warning("Failed to attach 3D OBBs: %s", e)
