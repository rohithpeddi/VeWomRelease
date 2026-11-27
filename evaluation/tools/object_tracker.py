"""
ObjectTrackerTool — cross-frame object identity tracking.

Uses SAM3's built-in video propagation for consistent cross-frame
tracking with persistent object IDs, occlusion detection, and
re-identification.

Backing model: SAM3 ViT-Large.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from evaluation.tools.base_tool import BaseTool, ToolResult
import json
from evaluation.tools.backends.sam3_backend import SAM3Backend

logger = logging.getLogger(__name__)


class ObjectTrackerTool(BaseTool):
    """Track objects across video frames with persistent IDs."""

    @property
    def name(self) -> str:
        return "object_tracker"

    @property
    def description(self) -> str:
        return (
            "Tracks objects across video frames with persistent IDs. "
            "Handles occlusion, re-identification, and entry/exit. "
            "Returns per-object trajectories, visibility flags, and "
            "occlusion intervals."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Object labels to track. Empty = track all.",
                },
                "return_trajectories": {
                    "type": "boolean",
                    "description": "Return full position trajectories per object.",
                    "default": True,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Track objects in *video_path* using SAM3 video propagation.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "tracks": {
                        "<track_id>": {
                            "label": str,
                            "frames_visible": [int, ...],
                            "frames_occluded": [int, ...],
                            "trajectory": [
                                {"frame": int, "bbox": [x1,y1,x2,y2],
                                 "center": [cx,cy], "visible": bool}
                            ],
                            "first_seen": int,
                            "last_seen": int
                        }
                    },
                    "occlusion_events": [
                        {"track_id": str, "start_frame": int, "end_frame": int}
                    ]
                }
        """
        video_id = self._video_id(video_path)
        target_objects = kwargs.get("target_objects", [])

        logger.info("ObjectTracker: video=%s targets=%s", video_path, target_objects)

        # Discover objects if not provided
        if not target_objects:
            target_objects = self._discover_objects(video_id)

        # Run SAM3 video tracking
        sam3 = None
        try:
            sam3 = SAM3Backend()
            sam3.load()
            result = sam3.track_video(
                video_path,
                text_prompts=target_objects or ["object"],
            )
        except Exception as e:
            raise RuntimeError(
                "SAM3 tracking failed for video '%s': %s" % (video_path, e)
            ) from e
        finally:
            if sam3 is not None:
                sam3.unload()

        data: Dict[str, Any] = {
            "num_frames": result.get("num_frames", 0),
            "tracks": result.get("tracks", {}),
            "occlusion_events": result.get("occlusion_events", []),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"model": "SAM3-ViT-L", "target_objects": target_objects},
        )

    def _discover_objects(self, video_id: str) -> List[str]:
        """Load cached VLM discovery result."""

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
        raise FileNotFoundError(
            "VLM discovery cache not found at '%s'. "
            "Run VLM object discovery first." % cache_path
        )
