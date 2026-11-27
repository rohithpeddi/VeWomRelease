"""
LAIONAestheticBackend — VBench *aesthetic quality* predictor.

VBench scores aesthetic quality with the LAION "improved aesthetic predictor":
a small MLP head trained on CLIP **ViT-L/14** image features (768-d) that
regresses a 1–10 human aesthetic rating. We reproduce that exactly.

The cached CLIP features from Step 14 (``clip_features/features.npy``) are
produced by CLIPBackend using the same ViT-L/14 model and L2 normalisation,
so :meth:`score_embeddings` can score those directly — skipping the ~1.7 GB
CLIP model load entirely. When cached features are unavailable,
:meth:`score_frames` loads its own CLIP model as a fallback.

Weights (populated by ``download_perception_models.sh``):
- CLIP ViT-L/14  → ``<model_dir>/clip-vit-l-14``
- Aesthetic head → ``<model_dir>/aesthetic/sac+logos+ava1-l14-linearMSE.pth``

If either is missing, :meth:`load` raises ``FileNotFoundError``; the VBench
quality tool catches it and records the aesthetic dimension as unavailable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


class _AestheticMLP(nn.Module):
    """Improved-aesthetic-predictor MLP head (operates on 768-d CLIP-L feats)."""

    def __init__(self, input_size: int = 768):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class LAIONAestheticBackend:
    """LAION aesthetic-quality predictor (CLIP ViT-L/14 + MLP head).

    Supports two modes:

    1. **Cached features** (preferred): call :meth:`load_head_only` then
       :meth:`score_embeddings` with pre-computed CLIP-L/14 features from
       Step 14.  Only the tiny MLP head is loaded (~100 KB).
    2. **Full mode** (fallback): call :meth:`load` then
       :meth:`score_frames`.  Loads the full CLIP ViT-L/14 (~1.7 GB).

    Parameters
    ----------
    clip_path : str or None
        Local CLIP ViT-L/14 directory. ``None`` → ``model_dir/clip-vit-l-14``.
    head_path : str or None
        Path to the aesthetic ``.pth`` head. ``None`` → resolved under
        ``model_dir/aesthetic/``.
    device : str
        Target device.
    batch_size : int
        Frames per forward pass.
    """

    CLIP_LOCAL_DIR = "clip-vit-l-14"
    HEAD_LOCAL_DIR = "aesthetic"
    HEAD_FILENAME = "sac+logos+ava1-l14-linearMSE.pth"

    def __init__(
        self,
        clip_path: str | None = None,
        head_path: str | None = None,
        device: str = "cuda",
        batch_size: int = 32,
    ):
        if clip_path is None:
            clip_path = str(get_model_dir() / self.CLIP_LOCAL_DIR)
        if head_path is None:
            head_path = str(get_model_dir() / self.HEAD_LOCAL_DIR / self.HEAD_FILENAME)
        self.clip_path = clip_path
        self.head_path = head_path
        self.device = device
        self.batch_size = max(1, batch_size)
        self._clip = None
        self._processor = None
        self._head = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        if self._clip is not None:
            logger.info("LAIONAestheticBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated_clip = validate_model_path(self.clip_path)
        head_file = Path(self.head_path)
        if not head_file.exists():
            raise FileNotFoundError(
                f"Aesthetic head not found at: {head_file}\n"
                f"Download it with: bash setup/download_perception_models.sh"
            )

        logger.info("Loading CLIP ViT-L/14 (aesthetic): %s → %s", validated_clip, self.device)
        from transformers import CLIPModel, CLIPProcessor

        self._clip = CLIPModel.from_pretrained(
            validated_clip, local_files_only=True,
        ).to(self.device).eval()
        self._processor = CLIPProcessor.from_pretrained(
            validated_clip, local_files_only=True,
        )

        input_size = int(self._clip.config.projection_dim)  # 768 for ViT-L/14
        self._head = _AestheticMLP(input_size).to(self.device).eval()
        state = torch.load(str(head_file), map_location=self.device)
        self._head.load_state_dict(state)
        logger.info("LAIONAestheticBackend loaded successfully (full CLIP + head).")

    def load_head_only(self) -> None:
        """Load only the MLP head (skip the full CLIP model).

        Use this when you already have precomputed CLIP ViT-L/14 features
        (e.g. from Step 14's ``clip_features/features.npy``) and only need
        to score them via :meth:`score_embeddings`.
        """
        if self._head is not None:
            logger.info("LAIONAestheticBackend head already loaded.")
            return

        head_file = Path(self.head_path)
        if not head_file.exists():
            raise FileNotFoundError(
                f"Aesthetic head not found at: {head_file}\n"
                f"Download it with: bash setup/download_perception_models.sh"
            )

        self._head = _AestheticMLP(768).to(self.device).eval()
        state = torch.load(str(head_file), map_location=self.device)
        self._head.load_state_dict(state)
        logger.info("LAIONAestheticBackend loaded (head only — no CLIP model).")

    def unload(self) -> None:
        if self._clip is not None:
            del self._clip, self._head
            self._clip = None
            self._processor = None
            self._head = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("LAIONAestheticBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._clip is not None

    # -- inference --------------------------------------------------------

    def score_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Score pre-computed L2-normalised CLIP ViT-L/14 embeddings.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape (N, 768) float32, L2-normalised CLIP image features
            (identical to what CLIPBackend.embed_frames produces).

        Returns
        -------
        np.ndarray
            Shape (N,) float32 aesthetic scores in ~1–10 range.
        """
        assert self._head is not None, "Call load() or load_head_only() first."
        if len(embeddings) == 0:
            return np.zeros((0,), dtype=np.float32)

        scores: List[np.ndarray] = []
        for i in range(0, len(embeddings), self.batch_size):
            chunk = torch.from_numpy(
                embeddings[i:i + self.batch_size]
            ).float().to(self.device)
            with torch.inference_mode():
                preds = self._head(chunk).squeeze(-1)  # (b,)
            scores.append(preds.float().cpu().numpy())

        return np.concatenate(scores, axis=0).astype(np.float32)

    def score_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Return a raw 1–10 aesthetic score for each frame.

        Parameters
        ----------
        frames : list of np.ndarray
            (H, W, 3) uint8 RGB frames.

        Returns
        -------
        np.ndarray
            Shape (N,) float32 aesthetic scores in the predictor's native
            ~1–10 range. Callers normalise to [0, 1] (``/10``) as VBench does.
        """
        assert self._clip is not None, "Call load() first."
        if not frames:
            return np.zeros((0,), dtype=np.float32)

        scores: List[np.ndarray] = []
        for i in range(0, len(frames), self.batch_size):
            chunk = frames[i:i + self.batch_size]
            pil = [Image.fromarray(f).convert("RGB") for f in chunk]
            inputs = self._processor(images=pil, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                feats = self._clip.get_image_features(**inputs)  # (b, 768)
                # Some transformers versions return an output object
                # instead of a plain (batch, D) tensor — unwrap.
                if not isinstance(feats, torch.Tensor):
                    img_emb = getattr(feats, "image_embeds", None)
                    pool_out = getattr(feats, "pooler_output", None)
                    if img_emb is not None:
                        feats = img_emb
                    elif pool_out is not None:
                        feats = pool_out
                    else:
                        feats = feats.last_hidden_state[:, 0, :]
                if feats.dim() == 3:
                    feats = feats[:, 0, :]  # CLS token
                feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
                preds = self._head(feats).squeeze(-1)  # (b,)
            scores.append(preds.float().cpu().numpy())

        return np.concatenate(scores, axis=0).astype(np.float32)
