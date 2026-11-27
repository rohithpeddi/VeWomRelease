"""
SceneFlowEstimatorTool — object-centric 3D scene flow via ZeroMSF.

For each detected object, samples the predicted per-pixel 3D motion
field within its bounding box at each frame pair and computes per-object
scene-flow statistics (3D displacement magnitude and mean (Δx, Δy, Δz)).
Output is keyed by object label for direct cross-video comparison, and
the dense per-pair scene-flow maps are persisted as ``.npy`` files in a
``scene_flow/`` subfolder (analogous to ``depth_maps/``).

Backing model: NVlabs/zero-msf (zero-shot monocular scene flow).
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

from evaluation.tools.backends.sceneflow_backend import SceneFlowBackend
from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class SceneFlowEstimatorTool(BaseTool):
    """Object-centric 3D scene flow estimation via ZeroMSF."""

    @property
    def name(self) -> str:
        return "scene_flow_estimator"

    @property
    def description(self) -> str:
        return (
            "Estimates dense per-pixel 3D scene flow (camera-space motion "
            "field) using ZeroMSF and computes per-object scene-flow "
            "statistics by sampling within each object's bounding box. "
            "Produces per-object 3D motion time series for cross-video "
            "comparison, plus dense per-pair scene-flow maps."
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
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Run object-centric scene flow estimation.

        Returns
        -------
        ToolResult
            ``data`` contains per-object 3D scene-flow time series keyed by label.
        """
        video_id = self._video_id(video_path)
        # Scene flow (step 13) is ALWAYS full frame rate — exempt from
        # the global frame-skip setting (explicit kwarg still wins).
        frame_interval = kwargs.get("frame_interval", 1)

        logger.info(
            "SceneFlowEstimator: video=%s interval=%d",
            video_path, frame_interval,
        )

        # Load video frames
        frames = self._load_frames(video_path, frame_interval)
        if len(frames) < 2:
            raise RuntimeError(
                "ZeroMSF requires at least 2 frames, got %d from video: %s"
                % (len(frames), video_path)
            )

        # Run ZeroMSF
        backend = SceneFlowBackend()
        try:
            backend.load()
            sf_result = backend.estimate_flow(frames)
        except Exception as e:
            raise RuntimeError(
                "ZeroMSF scene flow failed for video '%s': %s"
                % (video_path, e)
            ) from e
        finally:
            backend.unload()

        # Persist dense per-pair scene-flow maps as .npy (analogous to depth_maps/)
        sf_dir = self.cache_dir / video_id / "scene_flow"
        sf_dir.mkdir(parents=True, exist_ok=True)
        for i, sf_map in enumerate(sf_result.scene_flow):
            np.save(str(sf_dir / f"pair_{i:04d}.npy"), sf_map.astype(np.float32))

        # Load cached object detections for per-object scene-flow sampling
        det_data = self._load_upstream_cache("object_detector", video_id)
        frame_detections = det_data.get("frame_detections", {})

        H, W = frames[0].shape[:2]

        object_flows = self._sample_object_flows(
            sf_result.scene_flow, frame_detections, W, H,
        )

        # Global scene-flow statistics
        global_mags: List[float] = []
        for sf_map in sf_result.scene_flow:
            mag = np.linalg.norm(sf_map, axis=2)
            global_mags.append(float(np.mean(mag)))

        data: Dict[str, Any] = {
            "num_pairs": sf_result.num_pairs,
            "num_objects": len(object_flows),
            "object_scene_flows": object_flows,
            "scene_flow_dir": str(sf_dir),
            "global_scene_flow_stats": {
                "mean_magnitude": float(np.mean(global_mags)) if global_mags else 0.0,
                "max_magnitude": float(np.max(global_mags)) if global_mags else 0.0,
            },
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "ZeroMSF",
                "frame_interval": frame_interval,
                "map_resolution": list(sf_result.scene_flow[0].shape[:2])
                if sf_result.scene_flow else [],
            },
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _sample_object_flows(
        scene_flow: List[np.ndarray],
        frame_detections: Dict[str, list],
        src_w: int,
        src_h: int,
    ) -> Dict[str, Dict[str, Any]]:
        """Sample per-object 3D scene-flow statistics from dense maps.

        Object bboxes are in source-image pixels; scene-flow maps are at
        the model resolution, so bboxes are scaled into map coordinates.
        """
        object_flows: Dict[str, Dict[str, Any]] = {}
        all_labels = set()
        for dets in frame_detections.values():
            for det in dets:
                all_labels.add(det.get("label", "unknown"))

        for label in sorted(all_labels):
            series: List[Dict[str, Any]] = []
            all_magnitudes: List[float] = []

            for pair_idx, sf_map in enumerate(scene_flow):
                # pair i → interior frame i+1. Detections may be decimated
                # (native keys at frame-skip interval multiples); floor to
                # the nearest sampled frame.
                from evaluation.tools.frame_sampling import nearest_sampled_index
                frame_idx = str(nearest_sampled_index(pair_idx + 1))
                dets = frame_detections.get(frame_idx, [])
                obj_dets = [d for d in dets if d.get("label") == label]
                for detection_index, obj_det in enumerate(obj_dets):
                    mH, mW = sf_map.shape[:2]
                    bbox = obj_det.get("bbox_2d", [0, 0, 0, 0])
                    x1, y1, x2, y2 = bbox
                    # Scale source-pixel bbox to scene-flow map coordinates.
                    x1 = int(max(0, x1 * mW / src_w))
                    x2 = int(min(mW, x2 * mW / src_w))
                    y1 = int(max(0, y1 * mH / src_h))
                    y2 = int(min(mH, y2 * mH / src_h))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    region = sf_map[y1:y2, x1:x2, :]  # (h, w, 3)
                    magnitudes = np.linalg.norm(region, axis=2)
                    mean_vec = region.mean(axis=(0, 1))  # (3,)
                    mean_mag = float(np.mean(magnitudes))
                    all_magnitudes.append(mean_mag)

                    series.append({
                        "pair_idx": pair_idx,
                        "detection_index": detection_index,
                        "mean_scene_flow": [
                            float(mean_vec[0]), float(mean_vec[1]), float(mean_vec[2]),
                        ],
                        "mean_magnitude": mean_mag,
                        "median_magnitude": float(np.median(magnitudes)),
                        "max_magnitude": float(np.max(magnitudes)),
                        "bbox_map": [x1, y1, x2, y2],
                    })

            if series:
                object_flows[label] = {
                    "label": label,
                    "scene_flow_time_series": series,
                    "overall_mean_magnitude": float(np.mean(all_magnitudes)),
                    "overall_max_magnitude": float(np.max(all_magnitudes)),
                }

        return object_flows

    @staticmethod
    def _load_frames(video_path: str, frame_interval: int = 1) -> List[np.ndarray]:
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
