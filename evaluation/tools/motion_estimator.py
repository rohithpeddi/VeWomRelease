"""
MotionEstimatorTool — per-object velocity, acceleration, and trajectory.

Computes motion derivatives from tracked object positions via finite
differences on the trajectory output from ObjectTrackerTool.

Pure computation — no model needed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class MotionEstimatorTool(BaseTool):
    """Estimate per-object velocity and acceleration from tracks."""

    @property
    def name(self) -> str:
        return "motion_estimator"

    @property
    def description(self) -> str:
        return (
            "Computes per-object velocity, acceleration, and trajectory "
            "statistics from tracked positions. Uses finite differences "
            "on the trajectory from the object tracker."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_objects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Objects to compute motion for.",
                },
                "fps": {
                    "type": "number",
                    "description": "Video frame rate for velocity computation.",
                    "default": 30.0,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_tracker"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Compute motion from tracks in *video_path*.

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "fps": float,
                    "object_motion": {
                        "<label>": {
                            "positions": [[x,y], ...],
                            "velocities": [[vx,vy], ...],
                            "accelerations": [[ax,ay], ...],
                            "mean_speed": float,
                            "max_speed": float,
                            "total_displacement": float,
                            "path_length": float
                        }
                    }
                }
        """
        video_id = self._video_id(video_path)
        fps = kwargs.get("fps")
        if fps is None:
            # Default: the video's NATIVE fps. Trajectory "frame" fields
            # are native frame indices (even under frame skip), so
            # dt = (frame[i+1] - frame[i]) / native_fps is real seconds.
            try:
                from evaluation.tools.viz_utils import get_video_fps
                fps = get_video_fps(video_path) or 30.0
            except Exception:
                fps = 30.0
        target_objects = kwargs.get("target_objects", [])

        logger.info("MotionEstimator: video=%s fps=%.1f", video_path, fps)

        # Load cached tracker results
        tracker_data = self._load_cached_tracks(video_id)
        tracks = tracker_data.get("tracks", {})

        object_motion: Dict[str, Any] = {}
        label_counts: Dict[str, int] = {}
        for track in tracks.values():
            label = track.get("label", "unknown")
            if not target_objects or label in target_objects:
                label_counts[label] = label_counts.get(label, 0) + 1

        for track_id, track in tracks.items():
            label = track.get("label", track_id)
            if target_objects and label not in target_objects:
                continue
            object_key = (
                label if label_counts.get(label, 0) <= 1
                else f"{label}#{track_id}"
            )

            trajectory = track.get("trajectory", [])
            # Extract visible positions only
            visible_points = [
                t for t in trajectory if t.get("visible", True)
            ]
            if len(visible_points) < 2:
                object_motion[object_key] = {
                    "label": label,
                    "track_id": track_id,
                    "positions": [[p["center"][0], p["center"][1]] for p in visible_points],
                    "velocities": [],
                    "accelerations": [],
                    "mean_speed": 0.0,
                    "max_speed": 0.0,
                    "total_displacement": 0.0,
                    "path_length": 0.0,
                }
                continue

            positions = np.array([
                [p["center"][0], p["center"][1]] for p in visible_points
            ])
            frames = np.array([p["frame"] for p in visible_points])

            # Finite differences for velocity
            velocities = []
            for i in range(len(positions) - 1):
                dt = (frames[i + 1] - frames[i]) / fps
                if dt > 0:
                    v = (positions[i + 1] - positions[i]) / dt
                else:
                    v = np.zeros(2)
                velocities.append(v.tolist())

            # Finite differences for acceleration
            accelerations = []
            for i in range(len(velocities) - 1):
                dt = (frames[i + 2] - frames[i + 1]) / fps
                if dt > 0:
                    v_curr = np.array(velocities[i])
                    v_next = np.array(velocities[i + 1])
                    a = (v_next - v_curr) / dt
                else:
                    a = np.zeros(2)
                accelerations.append(a.tolist())

            # Statistics
            speeds = [np.linalg.norm(v) for v in velocities]
            displacements = np.diff(positions, axis=0)
            segment_lengths = np.linalg.norm(displacements, axis=1)

            total_disp = float(np.linalg.norm(positions[-1] - positions[0]))
            path_len = float(np.sum(segment_lengths))

            object_motion[object_key] = {
                "label": label,
                "track_id": track_id,
                "positions": positions.tolist(),
                "velocities": velocities,
                "accelerations": accelerations,
                "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
                "max_speed": float(np.max(speeds)) if speeds else 0.0,
                "total_displacement": total_disp,
                "path_length": path_len,
            }

        data: Dict[str, Any] = {
            "fps": fps,
            "object_motion": object_motion,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"method": "finite_differences", "fps": fps},
        )

    def _load_cached_tracks(self, video_id: str) -> Dict[str, Any]:
        """Load cached object_tracker results."""
        return self._load_upstream_cache("object_tracker", video_id)
