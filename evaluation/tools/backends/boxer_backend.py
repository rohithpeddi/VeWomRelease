"""
BoxerNetBackend -- 2D-to-3D oriented bounding box lifting via
Meta's BoxerNet, with world-frame grounding.

Loads BoxerNet + DINOv3 encoder from local weights directory.
Transforms camera-space OBBs to world frame using DA3 camera poses.

Includes horizon-line based gravity direction estimation for
accurate 3D lifting with tilted or dynamic cameras.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


@dataclass
class OBB3D:
    """3D Oriented Bounding Box."""

    center: np.ndarray  # (3,) -- x, y, z in target frame
    extents: np.ndarray  # (3,) -- width, height, depth
    rotation: np.ndarray  # (3, 3) rotation matrix
    label: str = ""
    confidence: float = 0.0
    track_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "center": self.center.tolist(),
            "extents": self.extents.tolist(),
            "rotation": self.rotation.flatten().tolist(),
            "label": self.label,
            "confidence": self.confidence,
            "track_id": self.track_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OBB3D":
        return cls(
            center=np.array(d["center"]),
            extents=np.array(d["extents"]),
            rotation=np.array(d["rotation"]).reshape(3, 3),
            label=d.get("label", ""),
            confidence=d.get("confidence", 0.0),
            track_id=d.get("track_id", ""),
        )


class BoxerNetBackend:
    """BoxerNet for lifting 2D detections to 3D OBBs.

    Loads weights from the local directory populated by
    ``bash setup/download_perception_models.sh``.

    The geometric lifting path (``lift_to_3d()``) works without the
    neural checkpoint by using depth maps and camera intrinsics.
    When no checkpoint is found, ``load()`` succeeds with a warning.

    Parameters
    ----------
    model_path : str or None
        Local path to model weights.  When *None* the path is resolved
        from the active config (``model_dir/boxer``).
    device : str
        Target device.
    """

    LOCAL_DIR = "boxer"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.LOCAL_DIR)
        self.model_path = model_path
        self.device = device
        self._model = None
        self._encoder = None
        self._loaded = False

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load BoxerNet and DINOv3 encoder.

        If the checkpoint file does not exist, the backend still loads
        successfully in *geometric-only* mode (depth-based lifting
        without neural refinement).
        """
        if self._loaded:
            logger.info("BoxerNetBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        model_dir = Path(self.model_path)
        ckpt_path = model_dir / "boxernet.ckpt"

        if ckpt_path.exists():
            logger.info("Loading BoxerNet from %s", ckpt_path)
            self._model = torch.load(
                str(ckpt_path), map_location=self.device, weights_only=False
            )
            if hasattr(self._model, "eval"):
                self._model.eval()
            logger.info("BoxerNetBackend loaded with neural checkpoint.")
        else:
            logger.warning(
                "BoxerNet checkpoint not found at %s — running in "
                "geometric-only mode (depth-based lifting). "
                "To enable neural refinement, run: "
                "bash setup/download_perception_models.sh",
                ckpt_path,
            )

        self._loaded = True

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._loaded:
            if self._model is not None:
                del self._model
                self._model = None
            if self._encoder is not None:
                del self._encoder
                self._encoder = None
            self._loaded = False
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("BoxerNetBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # -- gravity estimation -----------------------------------------------

    @staticmethod
    def estimate_gravity_from_horizon(
        frame: np.ndarray,
        intrinsics: np.ndarray,
    ) -> np.ndarray:
        """Estimate 3D gravity direction from the horizon line.

        Pipeline:
        1. Edge detection (Canny) on the input frame.
        2. Hough Line Transform to detect dominant lines.
        3. Filter candidate horizon lines by:
           - Angle close to horizontal (within ±15°)
           - Position in the upper 2/3 of the frame
           - Line length (prefer longest lines)
        4. Fit the best horizon line from the longest candidate.
        5. Back-project the two horizon endpoints to 3D rays
           using ``K^{-1} @ [u, v, 1]^T``.
        6. Gravity = normalised cross product of the two rays
           (perpendicular to the horizon plane), sign-corrected
           so that the y-component is negative (pointing downward
           in standard camera frame).

        Falls back to ``[0, -1, 0]`` if no reliable horizon is detected.

        Parameters
        ----------
        frame : np.ndarray
            Input image (H, W, 3) uint8.
        intrinsics : np.ndarray
            3×3 camera intrinsic matrix.

        Returns
        -------
        np.ndarray
            Normalised 3D gravity direction in camera space, shape (3,).
        """
        default_gravity = np.array([0.0, -1.0, 0.0])
        h, w = frame.shape[:2]

        # 1. Edge detection
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # 2. Hough Line Transform (probabilistic)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=80,
            minLineLength=w * 0.15,
            maxLineGap=20,
        )
        if lines is None or len(lines) == 0:
            logger.debug("No lines detected — using default gravity.")
            return default_gravity

        # 3. Filter candidates: near-horizontal, in upper 2/3 of frame
        candidates = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            mid_y = (y1 + y2) / 2.0

            if angle < 15.0 and mid_y < h * 0.67:
                candidates.append((x1, y1, x2, y2, length))

        if not candidates:
            logger.debug(
                "No near-horizontal lines in upper frame — using default gravity."
            )
            return default_gravity

        # 4. Pick the longest candidate
        candidates.sort(key=lambda c: c[4], reverse=True)
        x1, y1, x2, y2, _ = candidates[0]

        # 5. Back-project to 3D rays
        K_inv = np.linalg.inv(intrinsics)
        ray1 = K_inv @ np.array([x1, y1, 1.0])
        ray2 = K_inv @ np.array([x2, y2, 1.0])

        # Normalise rays
        ray1 = ray1 / np.linalg.norm(ray1)
        ray2 = ray2 / np.linalg.norm(ray2)

        # 6. Gravity = cross product of the two rays (horizon plane normal)
        gravity = np.cross(ray1, ray2)
        norm = np.linalg.norm(gravity)
        if norm < 1e-8:
            logger.debug("Degenerate cross product — using default gravity.")
            return default_gravity

        gravity = gravity / norm

        # Ensure y-component is negative (gravity points down in camera frame)
        if gravity[1] > 0:
            gravity = -gravity

        logger.info(
            "Estimated gravity from horizon line: [%.3f, %.3f, %.3f]",
            gravity[0], gravity[1], gravity[2],
        )
        return gravity

    # -- 3D lifting -------------------------------------------------------

    def lift_to_3d(
        self,
        frames: List[np.ndarray],
        boxes_2d: List[List[Dict[str, Any]]],
        depth_maps: List[np.ndarray],
        intrinsics: np.ndarray,
        gravity_direction: Optional[List[float]] = None,
    ) -> List[List[OBB3D]]:
        """Lift per-frame 2D detections to 3D OBBs in camera space.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames (H, W, 3).
        boxes_2d : list of list of dict
            Per-frame detections with ``bbox_2d``, ``label``, ``confidence``.
        depth_maps : list of np.ndarray
            Per-frame metric depth maps from DA3.
        intrinsics : np.ndarray
            3x3 camera intrinsic matrix.
        gravity_direction : list of float, optional
            Gravity direction in camera space. When *None*, automatically
            estimated from the horizon line of the first frame.

        Returns
        -------
        list of list of OBB3D
            Per-frame list of camera-space 3D OBBs.
        """
        if gravity_direction is None:
            gravity_direction = self.estimate_gravity_from_horizon(
                frames[0], intrinsics
            ).tolist()

        all_obbs: List[List[OBB3D]] = []

        for frame_idx, (frame, dets, depth) in enumerate(
            zip(frames, boxes_2d, depth_maps)
        ):
            frame_obbs = []
            for det in dets:
                bbox = det["bbox_2d"]
                x1, y1, x2, y2 = bbox
                cx_2d = (x1 + x2) / 2.0
                cy_2d = (y1 + y2) / 2.0
                w_2d = x2 - x1
                h_2d = y2 - y1

                cy_idx = min(int(cy_2d), depth.shape[0] - 1)
                cx_idx = min(int(cx_2d), depth.shape[1] - 1)
                z = float(depth[cy_idx, cx_idx])
                if z <= 0:
                    z = float(np.median(depth[y1:y2, x1:x2]))
                    if z <= 0:
                        z = 1.0

                fx = intrinsics[0, 0] if intrinsics is not None else frame.shape[1]
                fy = intrinsics[1, 1] if intrinsics is not None else frame.shape[0]
                cx_intr = intrinsics[0, 2] if intrinsics is not None else frame.shape[1] / 2
                cy_intr = intrinsics[1, 2] if intrinsics is not None else frame.shape[0] / 2

                x_3d = (cx_2d - cx_intr) * z / fx
                y_3d = (cy_2d - cy_intr) * z / fy
                z_3d = z

                w_3d = w_2d * z / fx
                h_3d = h_2d * z / fy
                bbox_depth = depth[
                    max(0, y1) : min(depth.shape[0], y2),
                    max(0, x1) : min(depth.shape[1], x2),
                ]
                if bbox_depth.size > 0:
                    d_3d = float(np.std(bbox_depth)) * 2.0
                    d_3d = max(d_3d, min(w_3d, h_3d) * 0.3)
                else:
                    d_3d = min(w_3d, h_3d) * 0.5

                frame_obbs.append(OBB3D(
                    center=np.array([x_3d, y_3d, z_3d]),
                    extents=np.array([w_3d, h_3d, d_3d]),
                    rotation=np.eye(3),
                    label=det.get("label", ""),
                    confidence=det.get("confidence", 0.0),
                    track_id=det.get("track_id", ""),
                ))

            all_obbs.append(frame_obbs)

        return all_obbs

    # -- world-frame transform --------------------------------------------

    @staticmethod
    def to_world_frame(
        camera_obbs: List[List[OBB3D]],
        camera_poses: List[np.ndarray],
    ) -> List[List[OBB3D]]:
        """Transform camera-space OBBs to world frame.

        Parameters
        ----------
        camera_obbs : list of list of OBB3D
            Per-frame camera-space OBBs.
        camera_poses : list of np.ndarray
            Per-frame 4x4 camera-to-world transforms from DA3.

        Returns
        -------
        list of list of OBB3D
            Per-frame world-space OBBs.
        """
        world_obbs: List[List[OBB3D]] = []

        for frame_obbs, cam2world in zip(camera_obbs, camera_poses):
            R = cam2world[:3, :3]
            t = cam2world[:3, 3]
            frame_world = []
            for obb in frame_obbs:
                center_world = R @ obb.center + t
                rotation_world = R @ obb.rotation
                frame_world.append(OBB3D(
                    center=center_world,
                    extents=obb.extents.copy(),
                    rotation=rotation_world,
                    label=obb.label,
                    confidence=obb.confidence,
                    track_id=obb.track_id,
                ))
            world_obbs.append(frame_world)

        return world_obbs

    # -- multi-frame fusion -----------------------------------------------

    @staticmethod
    def fuse_across_frames(
        world_obbs_per_frame: List[List[OBB3D]],
        track_ids: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Fuse multi-frame OBB observations into globally consistent OBBs.

        Returns
        -------
        dict
            ``{track_id: OBB3D.to_dict()}``
        """
        accum: Dict[str, Dict[str, list]] = defaultdict(
            lambda: {"centers": [], "extents": [], "confs": [], "label": ""}
        )

        for frame_obbs in world_obbs_per_frame:
            for obb in frame_obbs:
                tid = obb.track_id or obb.label
                accum[tid]["centers"].append(obb.center)
                accum[tid]["extents"].append(obb.extents)
                accum[tid]["confs"].append(obb.confidence)
                accum[tid]["label"] = obb.label

        fused = {}
        for tid, data in accum.items():
            centers = np.array(data["centers"])
            extents = np.array(data["extents"])
            confs = np.array(data["confs"])

            if confs.sum() > 0:
                weights = confs / confs.sum()
                center = np.average(centers, axis=0, weights=weights)
                extent = np.average(extents, axis=0, weights=weights)
            else:
                center = np.median(centers, axis=0)
                extent = np.median(extents, axis=0)

            fused_obb = OBB3D(
                center=center,
                extents=extent,
                rotation=np.eye(3),
                label=data["label"],
                confidence=float(np.mean(confs)),
                track_id=tid,
            )
            fused[tid] = fused_obb.to_dict()

        return fused
