"""
CLIPBackend — Image feature extraction via CLIP (HuggingFace transformers).

Extracts per-frame CLIP image embeddings using the ``transformers``
``CLIPModel`` / ``CLIPProcessor`` API.  The processor handles resize,
center-crop, rescale and normalisation internally, so raw RGB frames can
be passed directly.  Embeddings are L2-normalised for cosine-similarity
use.

Backing model: openai/clip-vit-large-patch14 (768-d), loaded
from the local directory populated by
``bash setup/download_perception_models.sh``.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


class CLIPBackend:
    """CLIP image-feature extractor (HuggingFace transformers).

    Parameters
    ----------
    model_path : str or None
        Local directory containing the transformers-format CLIP weights
        (``config.json``, ``model.safetensors``, ``preprocessor_config.json``).
        When *None* the path is resolved from the active config
        (``model_dir/clip-vit-l-14``).
    device : str
        Target device.
    batch_size : int
        Frames per forward pass.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "clip-vit-l-14"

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
        """Load the CLIP model + processor onto the target device."""
        if self._model is not None:
            logger.info("CLIPBackend already loaded.")
            return

        # Block any HuggingFace Hub downloads — use local weights only
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading CLIP: %s → %s", validated, self.device)

        from transformers import CLIPModel, CLIPProcessor

        self._model = CLIPModel.from_pretrained(
            validated, local_files_only=True,
        ).to(self.device).eval()
        self._processor = CLIPProcessor.from_pretrained(
            validated, local_files_only=True,
        )
        logger.info("CLIPBackend loaded successfully.")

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
            logger.info("CLIPBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    @property
    def embed_dim(self) -> int:
        """Projection dimension of the loaded model (768 for ViT-L/14)."""
        if self._model is None:
            return 0
        return int(self._model.config.projection_dim)

    def embed_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract L2-normalised CLIP image embeddings for a list of frames.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 RGB arrays.

        Returns
        -------
        np.ndarray
            Shape (N, D) float32, one L2-normalised embedding per frame
            (D = 768 for ViT-L/14).
        """
        assert self._model is not None, "Call load() first."

        if not frames:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        logger.info("CLIP: embedding %d frames (batch=%d)", len(frames), self.batch_size)

        out: List[np.ndarray] = []
        for i in range(0, len(frames), self.batch_size):
            chunk = frames[i:i + self.batch_size]
            pil = [Image.fromarray(f).convert("RGB") for f in chunk]
            inputs = self._processor(images=pil, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                feats = self._model.get_image_features(**inputs)
            # Some model/transformers combos return an output object
            # instead of a plain (batch, D) tensor — unwrap if needed.
            # NB: Python `or` calls bool() on tensors, which crashes.
            if not isinstance(feats, torch.Tensor):
                img_emb = getattr(feats, "image_embeds", None)
                pool_out = getattr(feats, "pooler_output", None)
                if img_emb is not None:
                    feats = img_emb
                elif pool_out is not None:
                    feats = pool_out
                else:
                    feats = feats.last_hidden_state[:, 0, :]
            # Guard against 3D (batch, seq, hidden) leaked through
            if feats.dim() == 3:
                feats = feats[:, 0, :]  # CLS token
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            out.append(feats.float().cpu().numpy())

        return np.concatenate(out, axis=0).astype(np.float32)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Extract L2-normalised CLIP text embeddings for a list of strings.

        Used by the VBench-style alignment metrics (color, scene, appearance
        style, overall consistency) which score CLIP text↔image cosine
        similarity. The returned embeddings live in the same joint space as
        :meth:`embed_frames`, so a dot product gives the cosine similarity.

        Parameters
        ----------
        texts : list of str
            Prompts / phrases to embed.

        Returns
        -------
        np.ndarray
            Shape (N, D) float32, one L2-normalised embedding per text.
        """
        assert self._model is not None, "Call load() first."

        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        out: List[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            inputs = self._processor(
                text=chunk, return_tensors="pt", padding=True, truncation=True,
            ).to(self.device)
            with torch.inference_mode():
                feats = self._model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                txt_emb = getattr(feats, "text_embeds", None)
                pool_out = getattr(feats, "pooler_output", None)
                if txt_emb is not None:
                    feats = txt_emb
                elif pool_out is not None:
                    feats = pool_out
                else:
                    feats = feats.last_hidden_state[:, 0, :]
            if feats.dim() == 3:
                feats = feats[:, 0, :]
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            out.append(feats.float().cpu().numpy())

        return np.concatenate(out, axis=0).astype(np.float32)
