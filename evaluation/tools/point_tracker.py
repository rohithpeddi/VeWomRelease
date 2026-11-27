"""
PointTrackerTool — object-centric dense point tracking via CoTracker3.

For each detected object, samples a grid of query points within its
bounding box on the first frame, then tracks those points across all
frames using CoTracker3 (offline mode).  Produces per-object
trajectories keyed by label.

Backing model: facebook/cotracker3 (scaled_offline.pth).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

try:
    import decord
except ImportError:
    decord = None
import imageio.v3 as iio
import numpy as np

from evaluation.tools.backends.cotracker_backend import CoTrackerBackend
from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class PointTrackerTool(BaseTool):
    """Object-centric dense point tracking via CoTracker3."""

    @property
    def name(self) -> str:
        return "point_tracker"

    @property
    def description(self) -> str:
        return (
            "Tracks dense points within each detected object's bounding box "
            "across all video frames using CoTracker3. Produces per-object "
            "trajectories with visibility flags for cross-video comparison."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "grid_size": {
                    "type": "integer",
                    "description": "Global grid size for CoTracker3.",
                    "default": 20,
                },
                "points_per_object": {
                    "type": "integer",
                    "description": "Number of query points per object bbox.",
                    "default": 50,
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run object-centric point tracking on *video_path*.

        Returns
        -------
        ToolResult
            ``data`` contains per-object tracks keyed by label.
        """
        video_id = self._video_id(video_path)
        points_per_object = kwargs.get("points_per_object", 50)

        logger.info(
            "PointTracker: video=%s points_per_object=%d",
            video_path, points_per_object,
        )

        # Load video frames
        frames = self._load_frames(video_path)
        if not frames:
            raise RuntimeError(
                "No frames could be loaded from video: %s" % video_path
            )

        # Load cached object detections
        det_data = self._load_upstream_cache("object_detector", video_id)
        frame_detections = det_data.get("frame_detections", {})

        # Extract per-object bboxes from frame 0
        frame0_dets = frame_detections.get("0", [])
        if not frame0_dets:
            raise RuntimeError(
                "No detections found in frame 0 for video: %s. "
                "Run object_detector first." % video_path
            )

        # Build query points: for each object, sample a uniform grid
        # within its bbox on frame 0
        object_query_map: Dict[str, np.ndarray] = {}
        object_labels: Dict[str, str] = {}
        object_seed_bboxes: Dict[str, List[float]] = {}
        all_queries: List[np.ndarray] = []

        for det_idx, det in enumerate(frame0_dets):
            label = det.get("label", "unknown")
            object_key = f"{label}_{det_idx}"
            bbox = det.get("bbox_2d", [0, 0, 0, 0])
            x1, y1, x2, y2 = [float(v) for v in bbox]

            # Clamp to frame bounds
            H, W = frames[0].shape[:2]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(W), x2), min(float(H), y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # Sample uniform grid within bbox
            points = self._sample_grid_in_bbox(
                x1, y1, x2, y2, points_per_object,
            )
            # CoTracker expects queries as (frame_idx, x, y)
            queries = np.zeros((len(points), 3), dtype=np.float32)
            queries[:, 0] = 0  # frame 0
            queries[:, 1] = points[:, 0]  # x
            queries[:, 2] = points[:, 1]  # y

            object_query_map[object_key] = queries
            object_labels[object_key] = label
            object_seed_bboxes[object_key] = [x1, y1, x2, y2]
            all_queries.append(queries)

        if not all_queries:
            raise RuntimeError(
                "No valid object bboxes found for point seeding in video: %s"
                % video_path
            )

        # Concatenate all queries for a single tracking pass
        all_queries_np = np.concatenate(all_queries, axis=0)  # (total_N, 3)

        # Run CoTracker3
        backend = CoTrackerBackend()
        try:
            backend.load()
            result = backend.track_video(
                frames, query_points=all_queries_np,
            )
        except Exception as e:
            raise RuntimeError(
                "CoTracker3 point tracking failed for video '%s': %s"
                % (video_path, e)
            ) from e
        finally:
            backend.unload()

        # Partition tracks back into per-object groups
        object_tracks: Dict[str, Any] = {}
        offset = 0
        for object_key, queries in object_query_map.items():
            label = object_labels.get(object_key, object_key)
            n_pts = len(queries)
            obj_tracks = result.tracks[:, offset:offset + n_pts, :]  # (T, n_pts, 2)
            obj_vis = result.visibility[:, offset:offset + n_pts]     # (T, n_pts)
            offset += n_pts

            # Compute per-frame statistics
            T = obj_tracks.shape[0]
            mean_disp = []
            for t in range(1, T):
                disp = np.linalg.norm(
                    obj_tracks[t] - obj_tracks[t - 1], axis=1,
                )
                mean_disp.append(float(np.mean(disp)))

            vis_counts = [int(np.sum(obj_vis[t])) for t in range(T)]

            seed_bbox = object_seed_bboxes.get(object_key, [0, 0, 0, 0])

            object_tracks[object_key] = {
                "label": label,
                "num_points": n_pts,
                "seed_bbox": [float(v) for v in seed_bbox],
                "tracks": obj_tracks.tolist(),
                "visibility": obj_vis.tolist(),
                "mean_displacement_per_frame": mean_disp,
                "visible_point_count_per_frame": vis_counts,
            }

        data: Dict[str, Any] = {
            "num_frames": len(frames),
            "num_objects": len(object_tracks),
            "object_tracks": object_tracks,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "CoTracker3-Offline",
                "points_per_object": points_per_object,
            },
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _sample_grid_in_bbox(
        x1: float, y1: float, x2: float, y2: float, n_points: int,
    ) -> np.ndarray:
        """Sample a uniform grid of points inside a bounding box.

        Returns
        -------
        np.ndarray
            Shape (n_points, 2) with columns (x, y).
        """
        import math

        w = x2 - x1
        h = y2 - y1
        aspect = w / h if h > 0 else 1.0

        # Determine grid dimensions that respect aspect ratio
        n_cols = max(1, int(math.sqrt(n_points * aspect)))
        n_rows = max(1, int(math.ceil(n_points / n_cols)))

        xs = np.linspace(x1, x2, n_cols + 2)[1:-1]  # exclude edges
        ys = np.linspace(y1, y2, n_rows + 2)[1:-1]

        xx, yy = np.meshgrid(xs, ys)
        points = np.stack([xx.ravel(), yy.ravel()], axis=1)

        # Trim to exact n_points
        if len(points) > n_points:
            indices = np.linspace(0, len(points) - 1, n_points, dtype=int)
            points = points[indices]

        return points.astype(np.float32)

    @staticmethod
    def _load_frames(video_path: str, frame_interval: int = 1) -> List[np.ndarray]:
        """Load video frames.

        Point tracking (step 8) is ALWAYS full frame rate — exempt from
        the global frame-skip setting.
        """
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
