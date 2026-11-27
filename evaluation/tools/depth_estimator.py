"""
DepthEstimatorTool — per-pixel metric depth + camera pose estimation.

Uses DepthAnythingV3 (da3metric-large) for joint metric depth maps
(in metres) and camera-to-world 4×4 transforms per frame.

Backing model: DepthAnythingV3 Metric-Large.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.tools.base_tool import BaseTool, ToolResult
try:
    import decord
except ImportError:
    decord = None
import imageio.v3 as iio
import numpy as np
from evaluation.tools.backends.depth_backend import DepthAnythingV3Backend

logger = logging.getLogger(__name__)


class DepthEstimatorTool(BaseTool):
    """Estimate per-pixel metric depth and camera poses for video frames."""

    @property
    def name(self) -> str:
        return "depth_estimator"

    @property
    def description(self) -> str:
        return (
            "Produces dense per-pixel metric depth maps (metres) and "
            "camera-to-world poses for sampled video frames using "
            "DepthAnythingV3. Returns depth statistics per detected object."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "frame_interval": {
                    "type": "integer",
                    "description": "Sample every N-th frame.",
                    "default": 1,
                },
                "return_full_maps": {
                    "type": "boolean",
                    "description": (
                        "If true, store full depth arrays (large). "
                        "Otherwise store only per-object depth samples."
                    ),
                    "default": False,
                },
            },
        }

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run depth estimation on *video_path*.

        Saves per-frame ``.npy`` depth maps to a ``depth_maps/``
        subfolder alongside the cache JSON.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_depths": {
                        "<frame_idx>": {
                            "depth_range": [min, max],
                            "object_depths": {
                                "<label>": {
                                    "mean_depth": float,
                                    "median_depth": float,
                                    "bbox_center_depth": float
                                }
                            }
                        }
                    },
                    "camera_poses": {
                        "<frame_idx>": [[4x4 matrix as nested list]]
                    },
                    "depth_maps_dir": str
                }
        """
        video_id = self._video_id(video_path)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval"))
        return_full_maps = kwargs.get("return_full_maps", True)

        logger.info("DepthEstimator: video=%s interval=%d", video_path, frame_interval)

        # Load video frames
        frames = self._load_frames(video_path, frame_interval)
        if not frames:
            raise RuntimeError(
                "No frames could be loaded from video: %s" % video_path
            )

        # Run DA3
        da3 = DepthAnythingV3Backend()
        try:
            da3.load()
            depth_result = da3.estimate_joint(frames)
        except Exception as e:
            raise RuntimeError(
                "DA3 depth estimation failed for video '%s': %s" % (video_path, e)
            ) from e
        finally:
            da3.unload()

        # Load cached object detections for per-object depth sampling
        det_data = self._load_cached_detections(video_id)
        frame_detections = det_data.get("frame_detections", {})

        depth_maps_dir = None
        if return_full_maps and self.cache_dir is not None:
            depth_maps_dir = Path(self.cache_dir) / video_id / "depth_maps"
            depth_maps_dir.mkdir(parents=True, exist_ok=True)

        frame_depths: Dict[str, Any] = {}
        camera_poses: Dict[str, Any] = {}

        for i, depth_map in enumerate(depth_result.depth_maps):
            frame_idx = str(i)
            depth_range = [float(np.min(depth_map)), float(np.max(depth_map))]

            # Save raw depth map as .npy
            if depth_maps_dir is not None:
                npy_path = depth_maps_dir / f"frame_{i:04d}.npy"
                np.save(str(npy_path), depth_map.astype(np.float32))

            # Sample per-object depths
            object_depths = {}
            label_counts: Dict[str, int] = {}
            dets = frame_detections.get(frame_idx, [])
            for det in dets:
                label = det.get("label", "unknown")
                count = label_counts.get(label, 0) + 1
                label_counts[label] = count
                object_key = label if count == 1 else f"{label}#{count}"
                bbox = det.get("bbox_2d", [0, 0, 0, 0])
                x1, y1, x2, y2 = [int(v) for v in bbox]

                # Clamp to depth map bounds
                h, w = depth_map.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 > x1 and y2 > y1:
                    region = depth_map[y1:y2, x1:x2]
                    cx = min((x1 + x2) // 2, w - 1)
                    cy = min((y1 + y2) // 2, h - 1)
                    object_depths[object_key] = {
                        "label": label,
                        "detection_index": count - 1,
                        "mean_depth": float(np.mean(region)),
                        "median_depth": float(np.median(region)),
                        "bbox_center_depth": float(depth_map[cy, cx]),
                    }

            frame_depths[frame_idx] = {
                "depth_range": depth_range,
                "object_depths": object_depths,
            }

            # Store camera pose
            if i < len(depth_result.camera_poses):
                camera_poses[frame_idx] = depth_result.camera_poses[i].tolist()
            else:
                raise ValueError(
                    "DA3 returned fewer camera poses (%d) than depth maps (%d)." 
                    % (len(depth_result.camera_poses), len(depth_result.depth_maps))
                )

        data: Dict[str, Any] = {
            "num_frames": len(frames),
            "frame_depths": frame_depths,
            "camera_poses": camera_poses,
        }
        if depth_maps_dir is not None:
            data["depth_maps_dir"] = str(depth_maps_dir)

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "DepthAnythingV3-Metric-Large",
                "frame_interval": frame_interval,
            },
        )

    def _load_frames(self, video_path, frame_interval=1):
        """Load video frames."""
        try:
            if decord is None:
                raise ImportError("decord not installed")
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(video_path)
            indices = list(range(0, len(vr), frame_interval))
            return [vr[i].asnumpy() for i in indices]
        except Exception:
            try:
                return list(iio.imiter(video_path))[::frame_interval]
            except Exception:
                return []

    def _load_cached_detections(self, video_id):
        """Load cached object_detector results."""
        return self._load_upstream_cache("object_detector", video_id)
