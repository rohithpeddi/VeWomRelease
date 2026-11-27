"""
ViCLIPBackend — video-text alignment for VBench *temporal style* and
*overall consistency*.

Uses InternVideo's ViCLIP (video-CLIP) to embed a whole clip and score it
against a text prompt. Weights are vendored at ``<model_dir>/viclip`` together
with the importable ``viclip`` package (``viclip.viclip.ViCLIP`` class and
``viclip.simple_tokenizer.SimpleTokenizer``).

**No graceful degradation:** if the ``viclip`` package is not importable or the
weights are missing, :meth:`load` raises — the pipeline fails loudly so the
issue is visible.
"""

from __future__ import annotations

import glob
import logging
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


class ViCLIPBackend:
    """Video-text aligner (InternVideo ViCLIP).

    Parameters
    ----------
    model_path : str or None
        Local ViCLIP directory. ``None`` → ``model_dir/viclip``.
    device : str
        Target device.
    max_frames : int
        Frames uniformly sampled to represent the clip (8 matches ViCLIP).
    """

    LOCAL_DIR = "viclip"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        max_frames: int = 8,
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.LOCAL_DIR)
        self.model_path = model_path
        self.device = device
        self.max_frames = max(1, max_frames)
        self._viclip = None
        self._tokenizer = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        if self._viclip is not None:
            logger.info("ViCLIPBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading ViCLIP: %s → %s", validated, self.device)

        # The vendored viclip package lives at <model_dir>/viclip/.
        # Its parent must be on sys.path for ``from viclip.viclip import ...``.
        parent = os.path.dirname(validated)
        if parent not in sys.path:
            sys.path.insert(0, parent)

        # The vendored simple_tokenizer.py does ``from vbench.utils import CACHE_DIR``.
        # Rather than installing the full vbench package, stub it out.
        import types
        if "vbench" not in sys.modules:
            vbench_pkg = types.ModuleType("vbench")
            vbench_pkg.__path__ = []  # make it a package
            sys.modules["vbench"] = vbench_pkg
        if "vbench.utils" not in sys.modules:
            vbench_utils = types.ModuleType("vbench.utils")
            vbench_utils.CACHE_DIR = os.path.join(  # type: ignore[attr-defined]
                os.path.expanduser("~"), ".cache", "vbench"
            )
            sys.modules["vbench.utils"] = vbench_utils

        from viclip.viclip import ViCLIP  # type: ignore
        from viclip.simple_tokenizer import SimpleTokenizer  # type: ignore

        # Locate the .pth weight file inside the viclip directory.
        pth_files = glob.glob(os.path.join(validated, "*.pth"))
        if not pth_files:
            raise FileNotFoundError(
                f"No .pth weight file found in {validated}. "
                f"Download ViCLIP weights with: bash setup/download_vbench_models.sh"
            )
        weight_path = pth_files[0]
        logger.info("  ViCLIP weights: %s", weight_path)

        self._tokenizer = SimpleTokenizer()

        # The checkpoint pickle references ``utils.easydict.EasyDict`` from
        # the original training codebase. Stub it so the unpickler resolves.
        if "utils" not in sys.modules:
            utils_pkg = types.ModuleType("utils")
            utils_pkg.__path__ = []  # make it a package
            sys.modules["utils"] = utils_pkg
        if "utils.easydict" not in sys.modules:

            class _EasyDict(dict):
                """Minimal EasyDict stub — attribute-accessible dict."""
                def __getattr__(self, k):
                    try:
                        return self[k]
                    except KeyError:
                        raise AttributeError(k)
                def __setattr__(self, k, v):
                    self[k] = v
                def __delattr__(self, k):
                    del self[k]

            easydict_mod = types.ModuleType("utils.easydict")
            easydict_mod.EasyDict = _EasyDict  # type: ignore[attr-defined]
            sys.modules["utils.easydict"] = easydict_mod

        # The vendored viclip.py calls torch.load() without weights_only=False,
        # but PyTorch ≥2.6 defaults to weights_only=True and the checkpoint
        # uses EasyDict (not in the safe-globals list). Temporarily patch
        # torch.load to inject weights_only=False.
        import functools
        _orig_load = torch.load
        @functools.wraps(_orig_load)
        def _patched_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(*args, **kwargs)
        torch.load = _patched_load
        try:
            self._viclip = ViCLIP(
                tokenizer=self._tokenizer, pretrain=weight_path,
            ).to(self.device).eval()
        finally:
            torch.load = _orig_load
        logger.info("ViCLIPBackend loaded successfully.")

    def unload(self) -> None:
        if self._viclip is not None:
            del self._viclip
            self._viclip = None
            self._tokenizer = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("ViCLIPBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._viclip is not None

    @property
    def backbone_name(self) -> str:
        return "viclip"

    # -- inference --------------------------------------------------------

    def _sample(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        if len(frames) <= self.max_frames:
            return frames
        idx = np.linspace(0, len(frames) - 1, self.max_frames).round().astype(int)
        return [frames[i] for i in idx]

    def video_text_similarity(
        self, frames: List[np.ndarray], texts: List[str],
    ) -> np.ndarray:
        """Cosine similarity in [0, 1] between the clip and each text.

        Returns shape (len(texts),) float32 similarities mapped to [0, 1]
        (``0.5 * (cos + 1)``).
        """
        assert self._viclip is not None, "Call load() first."
        if not frames:
            raise RuntimeError("video_text_similarity received no frames")
        if not texts:
            return np.zeros((0,), dtype=np.float32)

        import torch.nn.functional as F

        sampled = self._sample(frames)
        with torch.inference_mode():
            vid = np.stack(sampled).astype(np.float32) / 255.0  # (F, H, W, 3)
            vid_t = torch.from_numpy(vid).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
            v_emb = F.normalize(self._viclip.get_vid_features(vid_t), dim=-1)
            sims = []
            for txt in texts:
                # get_text_features takes (raw_text, tokenizer) — NOT tokenised ids
                t_emb = self._viclip.get_text_features(txt, self._tokenizer)
                t_emb = F.normalize(t_emb, dim=-1)
                sims.append(float((v_emb @ t_emb.T).item()))
        cos = np.asarray(sims, dtype=np.float32)
        return np.clip(0.5 * (cos + 1.0), 0.0, 1.0).astype(np.float32)
