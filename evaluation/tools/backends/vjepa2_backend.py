"""
VJEPA2Backend — video clip embeddings via V-JEPA 2 (HuggingFace transformers).

Where CLIP embeds single frames (appearance/semantics), V-JEPA 2 is a
self-supervised **video** encoder whose clip-level embeddings capture
temporal dynamics — the representation an anticipation benchmark should
compare futures in (it is also the representation behind the JEDi metric).

The backend embeds sliding temporal WINDOWS over the (already subsampled)
frame sequence: each window of ``window_size`` sampled frames is uniformly
resampled to ``frames_per_clip`` frames, run through the encoder, and its
patch tokens mean-pooled into one L2-normalised vector.

Backing model: facebook/vjepa2-vitl-fpc64-256 (1024-d ViT-L), loaded from
the local directory populated by ``bash setup/download_perception_models.sh``.
Window parameters can be overridden in ``configs/all_models/perception.yaml``
under the ``vjepa2:`` block.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

from configs import get_model_dir, load_model_config, validate_model_path

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE = 16     # sampled frames per embedding window
DEFAULT_WINDOW_STRIDE = 8    # sampled frames between window starts
DEFAULT_FRAMES_PER_CLIP = 16  # frames fed to the encoder per window


def _vjepa2_cfg() -> dict:
    """The optional ``vjepa2:`` block from perception.yaml ({} if absent)."""
    try:
        return load_model_config("perception").get("vjepa2", {}) or {}
    except (OSError, KeyError, TypeError):
        return {}


class VJEPA2Backend:
    """V-JEPA 2 windowed video-feature extractor (HuggingFace transformers).

    Parameters
    ----------
    model_path : str or None
        Local directory containing the transformers-format V-JEPA 2
        weights. When *None* the path is resolved from the active config
        (``model_dir/vjepa2-vitl``).
    device : str
        Target device.
    window_size, window_stride : int or None
        Sliding-window geometry in SAMPLED frames (i.e. after the global
        frame-skip). ``None`` reads the ``vjepa2:`` block of
        perception.yaml, falling back to 16 / 8.
    frames_per_clip : int or None
        Number of frames each window is uniformly resampled to before the
        forward pass. The released checkpoints were trained at fpc=64;
        16 is ~4x cheaper and works well for embedding similarity — bump
        via perception.yaml if embeddings look degenerate.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "vjepa2-vitl"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        window_size: Optional[int] = None,
        window_stride: Optional[int] = None,
        frames_per_clip: Optional[int] = None,
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.LOCAL_DIR)
        cfg = _vjepa2_cfg()
        self.model_path = model_path
        self.device = device
        self.window_size = max(2, int(
            window_size if window_size is not None
            else cfg.get("window_size", DEFAULT_WINDOW_SIZE)
        ))
        self.window_stride = max(1, int(
            window_stride if window_stride is not None
            else cfg.get("window_stride", DEFAULT_WINDOW_STRIDE)
        ))
        self.frames_per_clip = max(2, int(
            frames_per_clip if frames_per_clip is not None
            else cfg.get("frames_per_clip", DEFAULT_FRAMES_PER_CLIP)
        ))
        self._model = None
        self._processor = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load the V-JEPA 2 model + video processor onto the device."""
        if self._model is not None:
            logger.info("VJEPA2Backend already loaded.")
            return

        # Block any HuggingFace Hub downloads — use local weights only
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading V-JEPA 2: %s → %s", validated, self.device)

        from transformers import AutoModel, AutoVideoProcessor

        self._model = AutoModel.from_pretrained(
            validated, local_files_only=True,
        ).to(self.device).eval()
        self._processor = AutoVideoProcessor.from_pretrained(
            validated, local_files_only=True,
        )
        logger.info("VJEPA2Backend loaded successfully.")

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
            logger.info("VJEPA2Backend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    @property
    def embed_dim(self) -> int:
        """Hidden dimension of the loaded encoder (1024 for ViT-L)."""
        if self._model is None:
            return 0
        return int(self._model.config.hidden_size)

    def _window_starts(self, num_frames: int) -> List[int]:
        """Start indices (sampled rows) of the sliding windows."""
        if num_frames <= 0:
            return []
        if num_frames <= self.window_size:
            return [0]
        starts = list(range(0, num_frames - self.window_size + 1,
                            self.window_stride))
        # Cover the tail: ensure the final window reaches the last frame.
        last = num_frames - self.window_size
        if starts[-1] != last:
            starts.append(last)
        return starts

    def _embed_clip(self, frames: List[np.ndarray]) -> np.ndarray:
        """One L2-normalised embedding for one window of frames."""
        # Uniform resample to the encoder's clip length.
        idx = np.round(
            np.linspace(0, len(frames) - 1, self.frames_per_clip)
        ).astype(int)
        clip = np.stack([frames[i] for i in idx])  # (T, H, W, 3) uint8
        inputs = self._processor(
            videos=list(clip), return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        tokens = outputs.last_hidden_state  # (1, N_tokens, D)
        feat = tokens.mean(dim=1)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        return feat.float().cpu().numpy()[0]

    def embed_windows(
        self, frames: List[np.ndarray],
    ) -> Tuple[np.ndarray, List[int]]:
        """Embed sliding temporal windows of a frame sequence.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 RGB arrays, already at the
            pipeline's sampled cadence.

        Returns
        -------
        (np.ndarray, list of int)
            ``(num_windows, D)`` float32 L2-normalised embeddings and the
            window start positions in SAMPLED-row indices (native frame =
            ``start_row * frame_interval``).
        """
        assert self._model is not None, "Call load() first."
        starts = self._window_starts(len(frames))
        if not starts:
            return np.zeros((0, self.embed_dim), dtype=np.float32), []

        logger.info(
            "V-JEPA 2: embedding %d windows (size=%d, stride=%d, fpc=%d) "
            "over %d frames",
            len(starts), self.window_size, self.window_stride,
            self.frames_per_clip, len(frames),
        )
        out: List[np.ndarray] = []
        for s in starts:
            window = frames[s:s + self.window_size] or frames
            out.append(self._embed_clip(window))
        return np.stack(out).astype(np.float32), starts
