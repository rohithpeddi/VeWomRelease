"""
MUSIQBackend — VBench *imaging quality* via the MUSIQ no-reference IQA model.

VBench scores imaging quality (technical artefacts, blur, noise, sharpness)
with MUSIQ (Multi-scale Image Quality Transformer). We wrap the ``pyiqa``
implementation, which exposes MUSIQ as a ready-to-use metric.

``pyiqa`` downloads the MUSIQ weights to its own cache (``~/.cache``) on first
use, so this backend needs network access **once**; afterwards it runs offline.
If ``pyiqa`` is not installed, :meth:`load` raises ``ImportError`` and the
VBench quality tool records the imaging-quality dimension as unavailable.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class MUSIQBackend:
    """No-reference imaging-quality scorer (MUSIQ via pyiqa).

    Parameters
    ----------
    device : str
        Target device.
    metric_name : str
        ``pyiqa`` metric key. Defaults to ``"musiq"`` (the VBench choice).
    """

    def __init__(self, device: str = "cuda", metric_name: str = "musiq"):
        self.device = device
        self.metric_name = metric_name
        self._metric = None
        self._score_range = (0.0, 100.0)  # MUSIQ native range

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        if self._metric is not None:
            logger.info("MUSIQBackend already loaded.")
            return
        try:
            import pyiqa
        except ImportError as e:
            raise ImportError(
                "pyiqa is required for MUSIQ imaging quality. "
                "Install it with: pip install pyiqa"
            ) from e

        logger.info("Loading MUSIQ (%s) → %s", self.metric_name, self.device)
        self._metric = pyiqa.create_metric(self.metric_name, device=self.device)
        self._metric.eval()
        # MUSIQ's native score range is 0–100; normalise() maps it to [0, 1].
        self._score_range = (0.0, 100.0)
        logger.info("MUSIQBackend loaded (range=%s).", self._score_range)

    def unload(self) -> None:
        if self._metric is not None:
            del self._metric
            self._metric = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("MUSIQBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._metric is not None

    # -- inference --------------------------------------------------------

    def score_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Return the raw MUSIQ score (native range, ~0–100) for each frame.

        Parameters
        ----------
        frames : list of np.ndarray
            (H, W, 3) uint8 RGB frames.

        Returns
        -------
        np.ndarray
            Shape (N,) float32 MUSIQ scores. Callers normalise to [0, 1] using
            :attr:`score_range`.
        """
        assert self._metric is not None, "Call load() first."
        if not frames:
            return np.zeros((0,), dtype=np.float32)

        scores: List[float] = []
        for f in frames:
            # pyiqa accepts a CHW float tensor in [0,1] with a batch dim.
            img = Image.fromarray(f).convert("RGB")
            arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                s = self._metric(tensor)
            scores.append(float(s.item()))

        return np.asarray(scores, dtype=np.float32)

    @property
    def score_range(self) -> tuple:
        return self._score_range

    def normalise(self, raw: np.ndarray) -> np.ndarray:
        """Map raw MUSIQ scores into [0, 1] using the metric's score range."""
        lo, hi = self._score_range
        if hi <= lo:
            return np.clip(raw, 0.0, 1.0)
        return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
