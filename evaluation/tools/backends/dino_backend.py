"""
DINOBackend — per-frame DINO image-feature extraction for subject consistency.

VBench's *subject consistency* dimension scores how stable the main subject's
appearance is across frames using DINO features (cosine similarity of each
frame's feature against the first frame / against adjacent frames). VBench uses
the original DINO ViT-B/16; per the project's **proxy-only** decision (D2) we
substitute **DINOv2-base**, which is HuggingFace-``transformers``-loadable and
behaves equivalently as a self-supervised ViT feature extractor.

Backing model: ``facebook/dinov2-base`` (768-d CLS embedding), loaded from the
local directory populated by ``bash setup/download_perception_models.sh``
(``<model_dir>/dinov2``).

If the weights are not present the backend raises a clear ``FileNotFoundError``
on :meth:`load`; callers (the VBench consistency tool) catch this and record the
subject-consistency dimension as unavailable rather than crashing the pipeline.
"""

from __future__ import annotations

import logging
import os
from typing import List

import numpy as np
import torch
from PIL import Image

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


class DINOBackend:
    """DINOv2 image-feature extractor (HuggingFace transformers).

    Parameters
    ----------
    model_path : str or None
        Local directory containing the transformers-format DINOv2 weights.
        When *None* the path is resolved from the active config
        (``model_dir/dinov2``).
    device : str
        Target device.
    batch_size : int
        Frames per forward pass.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "dinov2"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        batch_size: int = 32,
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.LOCAL_DIR)
        self.model_path = model_path
        self.device = device
        self.batch_size = max(1, batch_size)
        self._model = None
        self._processor = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load the DINOv2 model + image processor onto the target device."""
        if self._model is not None:
            logger.info("DINOBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading DINOv2: %s → %s", validated, self.device)

        from transformers import AutoImageProcessor, AutoModel

        self._model = AutoModel.from_pretrained(
            validated, local_files_only=True,
        ).to(self.device).eval()
        self._processor = AutoImageProcessor.from_pretrained(
            validated, local_files_only=True,
        )
        logger.info("DINOBackend loaded successfully.")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._processor = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("DINOBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def embed_dim(self) -> int:
        """Hidden size of the loaded model (768 for DINOv2-base)."""
        if self._model is None:
            return 0
        return int(self._model.config.hidden_size)

    # -- inference --------------------------------------------------------

    def embed_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract L2-normalised DINOv2 CLS embeddings for a list of frames.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 RGB arrays.

        Returns
        -------
        np.ndarray
            Shape (N, D) float32, one L2-normalised CLS embedding per frame.
        """
        assert self._model is not None, "Call load() first."

        if not frames:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        logger.info("DINOv2: embedding %d frames (batch=%d)", len(frames), self.batch_size)

        out: List[np.ndarray] = []
        for i in range(0, len(frames), self.batch_size):
            chunk = frames[i:i + self.batch_size]
            pil = [Image.fromarray(f).convert("RGB") for f in chunk]
            inputs = self._processor(images=pil, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                outputs = self._model(**inputs)
                # CLS token (index 0) of the last hidden state is the global
                # image descriptor for DINO/DINOv2.
                feats = outputs.last_hidden_state[:, 0, :]  # (b, D)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            out.append(feats.float().cpu().numpy())

        return np.concatenate(out, axis=0).astype(np.float32)
