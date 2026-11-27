"""
OpticalFlowEstimatorTool — object-centric dense optical flow via MEMFOF.

For each detected object, samples flow vectors within its bounding box
at each frame pair and computes per-object flow statistics.  Output is
keyed by object label for direct cross-video comparison.

Backing model: egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH.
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

from evaluation.tools.backends.memfof_backend import MEMFOFBackend
from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class OpticalFlowEstimatorTool(BaseTool):
    """Object-centric dense optical flow estimation via MEMFOF."""

    @property
    def name(self) -> str:
        return "optical_flow_estimator"

    @property
    def description(self) -> str:
        return (
            "Estimates dense per-pixel optical flow using MEMFOF and "
            "computes per-object flow statistics by sampling within each "
            "object's bounding box. Produces per-object flow time series "
            "for cross-video comparison."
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
        """Run object-centric optical flow estimation.

        Returns
        -------
        ToolResult
            ``data`` contains per-object flow time series keyed by label.
        """
        video_id = self._video_id(video_path)
        # Optical flow (step 9) is ALWAYS full frame rate — exempt from
        # the global frame-skip setting (explicit kwarg still wins).
        frame_interval = kwargs.get("frame_interval", 1)

        logger.info(
            "OpticalFlowEstimator: video=%s interval=%d",
            video_path, frame_interval,
        )

        # Load video frames
        frames = self._load_frames(video_path, frame_interval)
        if len(frames) < 3:
            raise RuntimeError(
                "MEMFOF requires at least 3 frames, got %d from video: %s"
                % (len(frames), video_path)
            )

        # Run MEMFOF
        backend = MEMFOFBackend()
        try:
            backend.load()
            flow_result = backend.estimate_flow(frames)
        except Exception as e:
            raise RuntimeError(
                "MEMFOF optical flow failed for video '%s': %s"
                % (video_path, e)
            ) from e
        finally:
            backend.unload()

        # Load cached object detections for per-object flow sampling
        det_data = self._load_upstream_cache("object_detector", video_id)
        frame_detections = det_data.get("frame_detections", {})

        # Build per-object flow statistics
        # Flow pairs correspond to interior frames: pair i → frame (i+1)
        # i.e., forward_flows[i] is flow from frame i+1 perspective
        object_flows: Dict[str, Dict[str, Any]] = {}
        H, W = frames[0].shape[:2]

        # Collect unique object labels across all frames
        all_labels = set()
        for dets in frame_detections.values():
            for det in dets:
                all_labels.add(det.get("label", "unknown"))

        for label in sorted(all_labels):
            flow_time_series: List[Dict[str, Any]] = []
            all_magnitudes: List[float] = []

            for pair_idx in range(flow_result.num_pairs):
                # Interior frame index = pair_idx + 1
                # Detections may be decimated (native keys at frame-skip
                # interval multiples); floor to the nearest sampled frame.
                from evaluation.tools.frame_sampling import nearest_sampled_index
                frame_idx = str(nearest_sampled_index(pair_idx + 1))
                dets = frame_detections.get(frame_idx, [])

                # Sample every same-label detection instead of silently
                # keeping only the first one in frames with repeated labels.
                obj_dets = [d for d in dets if d.get("label") == label]
                for detection_index, obj_det in enumerate(obj_dets):
                    bbox = obj_det.get("bbox_2d", [0, 0, 0, 0])
                    x1, y1, x2, y2 = [int(v) for v in bbox]

                    # Clamp to flow map bounds
                    fH, fW = flow_result.forward_flows[pair_idx].shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(fW, x2), min(fH, y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    # Sample flow within the object's bbox
                    flow_region = flow_result.forward_flows[pair_idx][y1:y2, x1:x2, :]

                    # Compute statistics
                    flow_magnitudes = np.linalg.norm(flow_region, axis=2)  # (h, w)
                    mean_flow = flow_region.mean(axis=(0, 1))  # (2,)
                    mean_mag = float(np.mean(flow_magnitudes))
                    median_mag = float(np.median(flow_magnitudes))
                    max_mag = float(np.max(flow_magnitudes))

                    all_magnitudes.append(mean_mag)

                    flow_time_series.append({
                        "pair_idx": pair_idx,
                        "detection_index": detection_index,
                        "mean_flow": [float(mean_flow[0]), float(mean_flow[1])],
                        "mean_magnitude": mean_mag,
                        "median_magnitude": median_mag,
                        "max_magnitude": max_mag,
                        "bbox": [x1, y1, x2, y2],
                    })

            if flow_time_series:
                object_flows[label] = {
                    "label": label,
                    "flow_time_series": flow_time_series,
                    "overall_mean_magnitude": float(np.mean(all_magnitudes)),
                    "overall_max_magnitude": float(np.max(all_magnitudes)),
                }

        # Global flow statistics
        global_mags: List[float] = []
        for flow_map in flow_result.forward_flows:
            mag = np.linalg.norm(flow_map, axis=2)
            global_mags.append(float(np.mean(mag)))

        data: Dict[str, Any] = {
            "num_pairs": flow_result.num_pairs,
            "num_objects": len(object_flows),
            "object_flows": object_flows,
            "global_flow_time_series": [
                {"pair_idx": i, "mean_magnitude": magnitude}
                for i, magnitude in enumerate(global_mags)
            ],
            "global_flow_stats": {
                "mean_magnitude": float(np.mean(global_mags)) if global_mags else 0.0,
                "max_magnitude": float(np.max(global_mags)) if global_mags else 0.0,
            },
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "model": "MEMFOF-Tartan-T-TSKH",
                "frame_interval": frame_interval,
            },
        )

    # -- helpers ----------------------------------------------------------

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
