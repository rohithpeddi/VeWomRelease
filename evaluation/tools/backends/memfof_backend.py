"""
MEMFOFBackend — Memory-efficient multi-frame optical flow estimation.

Uses the MEMFOF model for dense per-pixel optical flow estimation
between consecutive frame triplets.  Produces forward and backward
flow maps for each interior frame.

Backing model: egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH (~600 MB).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


@dataclass
class OpticalFlowResult:
    """Structured output from MEMFOF inference."""

    forward_flows: List[np.ndarray] = field(default_factory=list)
    """Per-pair forward flow maps — each (H, W, 2) for pairs (0→1), (1→2), …"""

    backward_flows: List[np.ndarray] = field(default_factory=list)
    """Per-pair backward flow maps — each (H, W, 2) for pairs (1→0), (2→1), …"""

    num_pairs: int = 0
    """Number of frame pairs processed."""


class MEMFOFBackend:
    """MEMFOF optical flow model.

    Loads weights from the local directory populated by
    ``bash setup/download_perception_models.sh``.

    Parameters
    ----------
    model_path : str or None
        Local directory containing the pre-trained model files.
        When *None* the path is resolved from the active config
        (``model_dir/memfof-tartan-t-tskh``).
    device : str
        Target device.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "memfof-tartan-t-tskh"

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
        """Load MEMFOF model onto the target device."""
        if self._model is not None:
            logger.info("MEMFOFBackend already loaded.")
            return

        # Block any HuggingFace Hub downloads — use local weights only
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading MEMFOF: %s → %s", validated, self.device)

        from memfof import MEMFOF

        self._model = MEMFOF.from_pretrained(
            validated, local_files_only=True,
        )
        self._model = self._model.to(self.device)
        self._model.eval()
        logger.info("MEMFOFBackend loaded successfully.")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("MEMFOFBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    def estimate_flow(
        self, frames: List[np.ndarray],
    ) -> OpticalFlowResult:
        """Estimate dense optical flow for consecutive frame triplets.

        MEMFOF operates on triplets ``[t-1, t, t+1]``, producing
        backward flow (t → t-1) and forward flow (t → t+1) at each
        interior frame.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 arrays.
            Minimum 3 frames required.

        Returns
        -------
        OpticalFlowResult
            Contains ``forward_flows`` and ``backward_flows`` lists.
        """
        assert self._model is not None, "Call load() first."

        if len(frames) < 3:
            raise ValueError(
                "MEMFOF requires at least 3 frames, got %d." % len(frames)
            )

        logger.info("MEMFOF: estimating flow for %d frames", len(frames))

        forward_flows: List[np.ndarray] = []
        backward_flows: List[np.ndarray] = []

        # Process consecutive triplets: (0,1,2), (1,2,3), ...
        for t in range(1, len(frames) - 1):
            triplet = [frames[t - 1], frames[t], frames[t + 1]]

            # Stack → (3, H, W, 3) → (1, 3, 3, H, W) float [0, 255]
            triplet_np = np.stack(triplet, axis=0)  # (3, H, W, 3)
            triplet_tensor = (
                torch.from_numpy(triplet_np)
                .permute(0, 3, 1, 2)     # (3, 3, H, W)
                .unsqueeze(0)            # (1, 3, 3, H, W)
                .float()
                .to(self.device)
            )

            with torch.no_grad():
                output = self._model(triplet_tensor)

            # Extract flow: output["flow"][-1] → (1, 2, 2, H, W)
            # unbind(dim=1) → backward_flow, forward_flow each (1, 2, H, W)
            flow_pred = output["flow"][-1]
            bw_flow, fw_flow = flow_pred.unbind(dim=1)

            # Convert: (1, 2, H, W) → (H, W, 2)
            fw_np = fw_flow[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 2)
            bw_np = bw_flow[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 2)

            forward_flows.append(fw_np)
            backward_flows.append(bw_np)

        return OpticalFlowResult(
            forward_flows=forward_flows,
            backward_flows=backward_flows,
            num_pairs=len(forward_flows),
        )
