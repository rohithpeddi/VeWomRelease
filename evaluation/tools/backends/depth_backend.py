"""
DepthAnythingV3Backend — Joint metric depth + camera pose estimation.

Uses the ``depth-anything-3`` package with the ``da3metric-large``
model variant to produce per-pixel metric depth (metres) and
camera-to-world 4×4 transforms for each frame.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from configs import get_model_dir, validate_model_path
from depth_anything_3.api import DepthAnything3

logger = logging.getLogger(__name__)


@dataclass
class DepthResult:
    """Structured output from DepthAnythingV3 inference."""

    depth_maps: List[np.ndarray] = field(default_factory=list)
    """Per-frame metric depth maps [H, W] in metres."""

    camera_poses: List[np.ndarray] = field(default_factory=list)
    """Per-frame 4×4 camera-to-world transforms."""

    intrinsics: Optional[np.ndarray] = None
    """3×3 camera intrinsic matrix (shared across frames)."""


class DepthAnythingV3Backend:
    """DepthAnythingV3 (da3metric-large) for depth and camera pose.

    Loads weights from the local directory populated by
    ``bash setup/download_perception_models.sh``.

    Parameters
    ----------
    model_path : str or None
        Local path to model weights.  When *None* the path is resolved
        from the active config (``model_dir/da3metric-large``).
    device : str
        Target device.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "da3metric-large"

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

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load DA3 model onto the target device."""
        if self._model is not None:
            logger.info("DepthAnythingV3Backend already loaded.")
            return

        # Block any HuggingFace Hub downloads — use local weights only
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading DA3: %s → %s", validated, self.device)
        self._model = DepthAnything3.from_pretrained(
            validated, local_files_only=True,
        )
        self._model = self._model.to(device=self.device)
        self._model.eval()
        logger.info("DepthAnythingV3Backend loaded successfully.")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("DepthAnythingV3Backend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    def estimate_joint(
        self, frames: List[np.ndarray]
    ) -> DepthResult:
        """Estimate metric depth and camera poses for a list of frames.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 arrays.

        Returns
        -------
        DepthResult
            Contains depth_maps, camera_poses, and intrinsics.
        """
        assert self._model is not None, "Call load() first."

        logger.info("DA3 joint estimation: %d frames", len(frames))

        # Convert numpy frames to PIL for the API
        pil_frames = [Image.fromarray(f) for f in frames]

        # DA3 API accepts a list of images
        prediction = self._model.inference(pil_frames)

        # Extract depth maps
        depth_maps = []
        if hasattr(prediction, "depth"):
            depth = prediction.depth
            if isinstance(depth, np.ndarray):
                if depth.ndim == 3:
                    # (N, H, W)
                    depth_maps = [depth[i] for i in range(depth.shape[0])]
                elif depth.ndim == 2:
                    depth_maps = [depth]
            elif isinstance(depth, (list, tuple)):
                depth_maps = [np.asarray(d) for d in depth]
            elif hasattr(depth, "cpu"):
                depth_np = depth.cpu().numpy()
                if depth_np.ndim == 3:
                    depth_maps = [depth_np[i] for i in range(depth_np.shape[0])]
                else:
                    depth_maps = [depth_np]

        # Extract camera poses (4×4 cam-to-world)
        camera_poses = []
        if hasattr(prediction, "poses"):
            poses = prediction.poses
            if isinstance(poses, np.ndarray):
                if poses.ndim == 3:
                    camera_poses = [poses[i] for i in range(poses.shape[0])]
                else:
                    camera_poses = [poses]
            elif isinstance(poses, (list, tuple)):
                camera_poses = [np.asarray(p) for p in poses]
            elif hasattr(poses, "cpu"):
                poses_np = poses.cpu().numpy()
                if poses_np.ndim == 3:
                    camera_poses = [poses_np[i] for i in range(poses_np.shape[0])]
                else:
                    camera_poses = [poses_np]
        else:
            logger.warning(
                "DA3 model did not return camera poses — "
                "falling back to identity (static camera assumption)."
            )

        # Fall back to identity poses if missing or count mismatch
        if len(camera_poses) != len(frames):
            if camera_poses:
                logger.warning(
                    "DA3 returned %d camera poses for %d frames — "
                    "padding with identity matrices.",
                    len(camera_poses), len(frames),
                )
            camera_poses = [np.eye(4) for _ in frames]

        # Extract intrinsics
        intrinsics = None
        if hasattr(prediction, "intrinsics"):
            intr = prediction.intrinsics
            if isinstance(intr, np.ndarray):
                intrinsics = intr
            elif hasattr(intr, "cpu"):
                intrinsics = intr.cpu().numpy()

        # Validate depth map count
        if len(depth_maps) != len(frames):
            raise ValueError(
                "DA3 returned %d depth maps for %d frames. "
                "Output count mismatch." % (len(depth_maps), len(frames))
            )

        return DepthResult(
            depth_maps=depth_maps,
            camera_poses=camera_poses,
            intrinsics=intrinsics,
        )

    # -- utility ----------------------------------------------------------

    @staticmethod
    def sample_object_depths(
        depth_map: np.ndarray,
        object_masks: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """Sample depth statistics within each object mask.

        Parameters
        ----------
        depth_map : np.ndarray
            (H, W) metric depth in metres.
        object_masks : dict
            ``{label: bool_mask}`` where bool_mask is (H, W).

        Returns
        -------
        dict
            ``{label: {mean_depth, median_depth, bbox_center_depth}}``
        """
        result = {}
        for label, mask in object_masks.items():
            if not mask.any():
                raise ValueError(
                    "Object mask for '%s' is empty — no pixels to sample depth from. "
                    "Check upstream segmentation." % label
                )

            depths = depth_map[mask]
            ys, xs = np.where(mask)
            cx = int((xs.min() + xs.max()) / 2)
            cy = int((ys.min() + ys.max()) / 2)
            cy = min(cy, depth_map.shape[0] - 1)
            cx = min(cx, depth_map.shape[1] - 1)

            result[label] = {
                "mean_depth": float(np.mean(depths)),
                "median_depth": float(np.median(depths)),
                "bbox_center_depth": float(depth_map[cy, cx]),
            }
        return result
