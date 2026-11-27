"""
VitPoseBackend -- Human pose estimation via VitPose-Plus-Huge.

Uses HuggingFace ``VitPoseForPoseEstimation`` + ``AutoProcessor``
for top-down 17-keypoint COCO pose estimation. Requires person
bounding boxes (from SAM3) as input.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


@dataclass
class PoseResult:
    """Single person pose estimation result."""

    keypoints: List[List[float]]  # [[x, y, confidence], ...] x 17
    bbox: List[float]  # [x1, y1, x2, y2]

    def to_dict(self) -> Dict[str, Any]:
        return {"keypoints": self.keypoints, "bbox": self.bbox}


# COCO keypoint names for reference
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class VitPoseBackend:
    """VitPose-Plus-Huge for human pose estimation.

    Loads weights from the local directory populated by
    ``bash setup/download_perception_models.sh``.

    Parameters
    ----------
    model_path : str or None
        Local path to model weights.  When *None* the path is resolved
        from the active config (``model_dir/vitpose-plus-huge``).
    device : str
        Target device.
    """

    LOCAL_DIR = "vitpose-plus-huge"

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
        self._processor = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load VitPose model and processor."""
        if self._model is not None:
            logger.info("VitPoseBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading VitPose: %s -> %s", validated, self.device)
        self._processor = AutoProcessor.from_pretrained(
            validated, local_files_only=True,
        )
        self._model = VitPoseForPoseEstimation.from_pretrained(
            validated, local_files_only=True,
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("VitPoseBackend loaded successfully.")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("VitPoseBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    def estimate_poses(
        self,
        image: Image.Image,
        person_boxes: List[List[float]],
    ) -> List[PoseResult]:
        """Estimate poses for detected persons in a single image.

        Parameters
        ----------
        image : PIL.Image
            Input image.
        person_boxes : list of [x1, y1, x2, y2]
            Person bounding boxes from SAM3.

        Returns
        -------
        list of PoseResult
            17 COCO keypoints per detected person.
        """
        assert self._model is not None, "Call load() first."

        if not person_boxes:
            return []

        # Convert VOC [x1, y1, x2, y2] -> COCO [x, y, w, h] for the
        # HuggingFace VitPose processor, and wrap in a batch-level list
        # so the shape is [1, N, 4].
        coco_boxes = []
        for box in person_boxes:
            x1, y1, x2, y2 = box[:4]
            coco_boxes.append([x1, y1, x2 - x1, y2 - y1])

        inputs = self._processor(
            images=image,
            boxes=[coco_boxes],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            # dataset_index selects the expert head in VitPose-Plus:
            # 0=COCO, 1=AIC, 2=MPII, 3=AP-10K, 4=APT-36K, 5=COCO-WholeBody
            dataset_index = torch.tensor([0], device=self.device)
            outputs = self._model(**inputs, dataset_index=dataset_index)

        # Post-process to get keypoints
        results = self._processor.post_process_pose_estimation(
            outputs,
            boxes=[coco_boxes],
        )

        # post_process_pose_estimation returns a list with one entry per
        # image in the batch.  Each entry is a list of per-person dicts
        # with keys "keypoints" (Tensor [17, 2]) and "scores" (Tensor [17]).
        poses = []
        person_idx = 0  # tracks which person_box we are on

        for batch_entry in results:
            # Normalise: a single dict means one person, a list means N persons
            if isinstance(batch_entry, dict):
                person_dicts = [batch_entry]
            elif isinstance(batch_entry, (list, tuple)):
                person_dicts = batch_entry
            else:
                continue

            for r in person_dicts:
                kps = r.get("keypoints", [])
                scores = r.get("scores", [])
                keypoints = []
                for kp, sc in zip(kps, scores):
                    if hasattr(kp, "tolist"):
                        kp = kp.tolist()
                    if hasattr(sc, "item"):
                        sc = sc.item()
                    keypoints.append([kp[0], kp[1], sc])
                bbox = (
                    person_boxes[person_idx]
                    if person_idx < len(person_boxes)
                    else [0, 0, 0, 0]
                )
                poses.append(PoseResult(keypoints=keypoints, bbox=bbox))
                person_idx += 1

        return poses

    def estimate_video_poses(
        self,
        frames: List[np.ndarray],
        per_frame_person_boxes: List[List[List[float]]],
    ) -> Dict[int, List[Dict[str, Any]]]:
        """Batch estimate poses across all video frames.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames (H, W, 3).
        per_frame_person_boxes : list of list of [x1, y1, x2, y2]
            Person boxes per frame (from SAM3 with prompt "person").

        Returns
        -------
        dict
            ``{frame_idx: [PoseResult.to_dict(), ...]}``
        """
        results: Dict[int, List[Dict[str, Any]]] = {}

        for frame_idx, (frame, boxes) in enumerate(
            zip(frames, per_frame_person_boxes)
        ):
            if not boxes:
                results[frame_idx] = []
                continue

            image = Image.fromarray(frame)
            poses = self.estimate_poses(image, boxes)
            results[frame_idx] = [p.to_dict() for p in poses]

        return results
