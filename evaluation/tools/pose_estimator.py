"""
PoseEstimatorTool — 6DoF object and human pose estimation.

Human pose: VitPose-Plus-Huge (17 COCO keypoints per person).
Object 6DoF: Extracted from world-frame BoxerNet 3D OBBs (center +
rotation matrix).

Backing models: VitPose-Plus-Huge + BoxerNet.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
try:
    import decord
except ImportError:
    decord = None
import imageio.v3 as iio
from evaluation.tools.backends.vitpose_backend import VitPoseBackend

logger = logging.getLogger(__name__)


class PoseEstimatorTool(BaseTool):
    """Estimate 6DoF poses for objects and human keypoints."""

    @property
    def name(self) -> str:
        return "pose_estimator"

    @property
    def description(self) -> str:
        return (
            "Estimates 6DoF poses (position + orientation) for rigid "
            "objects from world-frame 3D OBBs, and 17-keypoint COCO "
            "human poses via VitPose-Plus-Huge."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Objects to estimate pose for.",
                },
                "estimate_humans": {
                    "type": "boolean",
                    "description": "Also estimate human poses.",
                    "default": True,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "depth_estimator"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Estimate poses in *video_path*.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_poses": {
                        "<frame_idx>": {
                            "<label>": {
                                "position": [x, y, z],
                                "rotation_matrix": [[r00,...], ...],
                                "forward_vector": [fx, fy, fz],
                                "confidence": float,
                                "pose_type": "object_6dof" | "human_keypoints"
                            }
                        }
                    },
                    "human_poses": {
                        "<frame_idx>": [
                            {"keypoints": [[x,y,conf], ...], "bbox": [...]}
                        ]
                    }
                }
        """
        video_id = self._video_id(video_path)
        estimate_humans = kwargs.get("estimate_humans", True)

        logger.info("PoseEstimator: video=%s", video_path)

        # Load cached detections for object 6DoF (from BoxerNet OBBs)
        det_data = self._load_cached_detections(video_id)
        frame_detections = det_data.get("frame_detections", {})

        frame_poses: Dict[str, Dict[str, Any]] = {}
        human_poses: Dict[str, list] = {}

        for frame_idx, dets in frame_detections.items():
            poses: Dict[str, Any] = {}
            for det in dets:
                label = det.get("label", "unknown")
                obb = det.get("obb_3d")
                if obb:
                    center = obb.get("center", [0, 0, 0])
                    rotation = obb.get("rotation", list(np.eye(3).flatten()))
                    rot_matrix = np.array(rotation).reshape(3, 3)
                    forward = rot_matrix[:, 0].tolist()  # First column
                    poses[label] = {
                        "position": center,
                        "rotation_matrix": rot_matrix.tolist(),
                        "forward_vector": forward,
                        "confidence": det.get("confidence", 0.0),
                        "pose_type": "object_6dof",
                    }
                else:
                    # Fallback: use centroid as position, identity rotation
                    centroid = det.get("centroid", [0, 0])
                    poses[label] = {
                        "position": [centroid[0], centroid[1], 0.0],
                        "rotation_matrix": np.eye(3).tolist(),
                        "forward_vector": [1.0, 0.0, 0.0],
                        "confidence": det.get("confidence", 0.0),
                        "pose_type": "object_6dof",
                    }
            frame_poses[frame_idx] = poses
            human_poses[frame_idx] = []

        # Run VitPose for human poses
        if estimate_humans:
            human_poses = self._run_vitpose(video_path, frame_detections)

        data: Dict[str, Any] = {
            "num_frames": len(frame_poses),
            "frame_poses": frame_poses,
            "human_poses": human_poses,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"model": "VitPose-Plus-Huge + BoxerNet"},
        )

    def _run_vitpose(
        self, video_path: str, frame_detections: Dict[str, list]
    ) -> Dict[str, list]:
        """Run VitPose on frames with person detections."""
        try:

            # Collect person boxes per frame
            person_dets: Dict[str, List[List[float]]] = {}
            for frame_idx, dets in frame_detections.items():
                boxes = [
                    det["bbox_2d"]
                    for det in dets
                    if det.get("label", "").lower() in ("person", "human", "man", "woman")
                ]
                person_dets[frame_idx] = boxes

            # Load frames and run VitPose
            frames = self._load_frames(video_path)
            if not frames:
                return {}

            vitpose = VitPoseBackend()
            try:
                vitpose.load()

                frame_indices = sorted(person_dets.keys(), key=int)
                frames_list = [frames[int(fi)] for fi in frame_indices if int(fi) < len(frames)]
                boxes_list = [person_dets[fi] for fi in frame_indices if int(fi) < len(frames)]

                result = vitpose.estimate_video_poses(frames_list, boxes_list)
            finally:
                vitpose.unload()

            # Map back to frame indices
            human_poses = {}
            for i, fi in enumerate(frame_indices):
                if int(fi) < len(frames):
                    human_poses[fi] = result.get(i, [])
            return human_poses

        except Exception as e:
            raise RuntimeError(
                "VitPose estimation failed for video '%s': %s" % (video_path, e)
            ) from e

    def _load_frames(self, video_path):
        """Load all video frames."""
        try:
            if decord is None:
                raise ImportError("decord not installed")
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(video_path)
            if len(vr) == 0:
                raise RuntimeError(
                    "Video file '%s' contains 0 frames." % video_path
                )
            return [vr[i].asnumpy() for i in range(len(vr))]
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
                return frames
            except RuntimeError:
                raise
            except Exception as e2:
                raise RuntimeError(
                    "Failed to load frames from video '%s': %s" % (video_path, e2)
                ) from e2

    def _load_cached_detections(self, video_id):
        """Load cached object_detector results."""
        return self._load_upstream_cache("object_detector", video_id)
