"""
SceneFlowBackend — Zero-shot monocular scene flow via NVlabs/zero-msf.

ZeroMSF (CVPR 2025) predicts, for a pair of consecutive RGB frames, a
per-pixel 3D motion field (scene flow) of the first frame's points to
their positions in the second frame, plus the frame-1 3D point cloud.
Unlike 2D optical flow (per-pixel image-plane displacement), scene flow
is a 3D displacement (Δx, Δy, Δz) in camera space.

The model is a MASt3R/DUSt3R fork and is **not** packaged on PyPI — the
``zmsf`` repository is cloned and made importable via ``sys.path``.  The
network is instantiated from the repo's YAML config (which references the
local checkpoint).  Camera intrinsics and depth are NOT required inputs:
focal length is self-estimated.

Backing model: zero-msf (Lightning ``*.ckpt``, downloaded from Google Drive).
Repo: https://github.com/NVlabs/zero-msf
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from configs import get_model_dir, load_model_config, validate_model_path

logger = logging.getLogger(__name__)

#: Fixed network input resolution (W, H) used by the demo.
_MODEL_W, _MODEL_H = 512, 384


@dataclass
class SceneFlowResult:
    """Structured output from ZeroMSF inference for a frame pair."""

    scene_flow: List[np.ndarray] = field(default_factory=list)
    """Per-pair scene flow maps — each (H, W, 3) at source resolution."""

    point_clouds: List[np.ndarray] = field(default_factory=list)
    """Per-pair frame-1 3D point clouds — each (H, W, 3) at source resolution."""

    num_pairs: int = 0
    """Number of consecutive frame pairs processed."""


def _instantiate_component(config: Any) -> Any:
    """Recursively instantiate a zmsf YAML config node (mirrors demo.py)."""
    if isinstance(config, dict) and "class_path" in config:
        module_path, class_name = config["class_path"].rsplit(".", 1)
        cls = getattr(importlib.import_module(module_path), class_name)
        init_args = {
            k: _instantiate_component(v)
            for k, v in (config.get("init_args") or {}).items()
        }
        return cls(**init_args)
    if isinstance(config, dict):
        return {k: _instantiate_component(v) for k, v in config.items()}
    return config


class SceneFlowBackend:
    """ZeroMSF scene flow estimator.

    Parameters
    ----------
    repo_dir : str or None
        Path to the cloned ``zero-msf`` repository (added to ``sys.path``).
        When *None*, resolved from config ``zero_msf.repo_dir`` or
        ``model_dir/zero-msf``.
    config_path : str or None
        Path to the model YAML config inside the repo.  When *None*,
        resolved from config ``zero_msf.config`` relative to ``repo_dir``.
    checkpoint_path : str or None
        Path to the Lightning ``*.ckpt``.  When *None*, resolved from
        config ``zero_msf.checkpoint`` relative to ``repo_dir``.
    device : str
        Target device.
    """

    LOCAL_DIR = "zero-msf"

    def __init__(
        self,
        repo_dir: str | None = None,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str = "cuda",
    ):
        cfg = load_model_config("perception").get("zero_msf", {})

        if repo_dir is None:
            repo_dir = cfg.get("repo_dir") or str(get_model_dir() / self.LOCAL_DIR)
        self.repo_dir = str(Path(repo_dir).expanduser())

        if config_path is None:
            rel = cfg.get(
                "config",
                "zmsf/configs/"
                "zmsf_shift+dynamicreplica+vkitti+kubric+pointodyssey+spring_adap_241106.yaml",
            )
            config_path = str(Path(self.repo_dir) / rel)
        self.config_path = config_path

        if checkpoint_path is None:
            rel = cfg.get(
                "checkpoint",
                "checkpoints/"
                "zmsf_shift+dynamicreplica+vkitti+kubric+pointodyssey+spring_adap_241106_last.ckpt",
            )
            checkpoint_path = str(Path(self.repo_dir) / rel)
        self.checkpoint_path = checkpoint_path

        self.device = device
        self._model = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load the ZeroMSF model from its YAML config + local checkpoint."""
        if self._model is not None:
            logger.info("SceneFlowBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import yaml

        validate_model_path(self.repo_dir)
        validate_model_path(self.config_path)
        validate_model_path(self.checkpoint_path)

        if self.repo_dir not in sys.path:
            sys.path.insert(0, self.repo_dir)
        # ZeroMSF nests mast3r/dust3r/croco as git submodules whose code
        # uses bare imports like ``from models.dpt_block ...``.  Each
        # submodule directory must be on sys.path for those to resolve.
        # The key one is dust3r's ``croco/`` which contains ``models/``.
        for sub in [
            os.path.join(self.repo_dir, "zmsf", "mast3r"),
            os.path.join(self.repo_dir, "zmsf", "mast3r", "dust3r"),
            os.path.join(self.repo_dir, "zmsf", "mast3r", "dust3r", "croco"),
        ]:
            if os.path.isdir(sub):
                if sub not in sys.path:
                    sys.path.insert(0, sub)
                logger.info("  sys.path += %s", sub)
            else:
                logger.warning("  submodule dir MISSING: %s", sub)

        # Pre-register the CroCo ``models`` package in sys.modules so
        # ``from models.dpt_block import ...`` inside dust3r resolves
        # correctly even if another ``models`` package shadows it or
        # croco/models/ lacks __init__.py.
        _croco = os.path.join(
            self.repo_dir, "zmsf", "mast3r", "dust3r", "croco",
        )
        _models_dir = os.path.join(_croco, "models")
        _dpt = os.path.join(_models_dir, "dpt_block.py")
        if os.path.isfile(_dpt):
            _init = os.path.join(_models_dir, "__init__.py")
            if os.path.isfile(_init):
                spec = importlib.util.spec_from_file_location(
                    "models", _init,
                    submodule_search_locations=[_models_dir],
                )
                mod = importlib.util.module_from_spec(spec)
                sys.modules["models"] = mod
                spec.loader.exec_module(mod)
            else:
                # No __init__.py — create a synthetic namespace package.
                import types
                mod = types.ModuleType("models")
                mod.__path__ = [_models_dir]
                mod.__package__ = "models"
                sys.modules["models"] = mod
            logger.info("  Pre-registered 'models' package from %s", _models_dir)
        else:
            logger.error(
                "CRITICAL: models/dpt_block.py not found at %s. "
                "Run: cd %s && git submodule update --init --recursive",
                _dpt, self.repo_dir,
            )

        logger.info(
            "Loading ZeroMSF: repo=%s config=%s ckpt=%s → %s",
            self.repo_dir, self.config_path, self.checkpoint_path, self.device,
        )

        with open(self.config_path, "r", encoding="utf-8") as f:
            model_cfg = yaml.safe_load(f)

        # Force the predictor to load our local (absolute) checkpoint.
        self._override_weight_path(model_cfg, self.checkpoint_path)

        result = _instantiate_component(model_cfg)
        logger.info(
            "  _instantiate_component returned: %s", type(result).__name__,
        )

        # If the config has a top-level wrapper (e.g. Lightning CLI format),
        # the result may be a dict with the model as a value.
        if isinstance(result, dict):
            # Find the first object with a .forward() method
            for k, v in result.items():
                if hasattr(v, "forward"):
                    logger.info("  Extracted model from dict key '%s'", k)
                    result = v
                    break

        if result is None or not hasattr(result, "forward"):
            raise RuntimeError(
                f"ZeroMSF model instantiation failed — got {type(result)} "
                f"(no .forward()). Check YAML at {self.config_path}"
            )

        self._model = result
        # St3RModel has .to() but is NOT an nn.Module — call if available.
        if hasattr(self._model, "to"):
            self._model = self._model.to(self.device) or self._model
        # .eval() may not exist on custom wrappers — call only if present.
        if hasattr(self._model, "eval"):
            self._model.eval()
        logger.info("SceneFlowBackend loaded successfully.")

    @staticmethod
    def _override_weight_path(node: Any, ckpt: str) -> None:
        """Recursively set every ``weight_path`` init_arg to *ckpt*."""
        if isinstance(node, dict):
            init_args = node.get("init_args")
            if isinstance(init_args, dict) and "weight_path" in init_args:
                init_args["weight_path"] = ckpt
            for v in node.values():
                SceneFlowBackend._override_weight_path(v, ckpt)
        elif isinstance(node, list):
            for v in node:
                SceneFlowBackend._override_weight_path(v, ckpt)

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("SceneFlowBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    def _prep_view(self, frame: np.ndarray, name: str) -> Dict[str, Any]:
        """Build a single zmsf view dict (no intrinsics → self-estimated focal)."""
        import cv2

        rgb = cv2.resize(
            frame, (_MODEL_W, _MODEL_H), interpolation=cv2.INTER_AREA,
        ).astype(np.float32) / 255.0
        img = (
            torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )  # (1, 3, H, W)
        return {
            "img": img,
            "camera_pose": torch.eye(4)[None].to(self.device),
            "dataset": "video_eval",
            "instance": name,
        }

    def estimate_flow(
        self, frames: List[np.ndarray],
    ) -> SceneFlowResult:
        """Estimate scene flow for consecutive frame pairs (0→1, 1→2, …).

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 arrays. Minimum 2 frames.

        Returns
        -------
        SceneFlowResult
            ``scene_flow`` (H, W, 3) and ``point_clouds`` (H, W, 3) per pair,
            rescaled to the source resolution.
        """
        assert self._model is not None, "Call load() first."

        if len(frames) < 2:
            raise ValueError(
                "ZeroMSF requires at least 2 frames, got %d." % len(frames)
            )

        H, W = frames[0].shape[:2]
        # X/Y are rescaled from model space back to source aspect (Z left as-is).
        sx = W / float(_MODEL_W)
        sy = H / float(_MODEL_H)

        logger.info("ZeroMSF: estimating scene flow for %d frames", len(frames))

        scene_flow: List[np.ndarray] = []
        point_clouds: List[np.ndarray] = []

        for t in range(len(frames) - 1):
            view1 = self._prep_view(frames[t], f"f{t}")
            view2 = self._prep_view(frames[t + 1], f"f{t + 1}")
            batch = [view1, view2]
            input_dict = {
                "view1": view1,
                "view2": view2,
                "camera_space": getattr(self._model, "camera_space", True),
                "first_camera": getattr(self._model, "first_camera", False),
                "align_scale": False,
            }

            with torch.no_grad():
                output_dict = self._model.forward(input_dict, batch, None)
                sf = self._model.get_sf(batch, output_dict)  # (1, 3, Hm, Wm)

            # (1, 3, Hm, Wm) → (Hm, Wm, 3)
            sf_np = sf[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            sf_np[..., 0] *= sx  # Δx scaled to source width
            sf_np[..., 1] *= sy  # Δy scaled to source height
            scene_flow.append(sf_np)

            xyz = output_dict.get("xyz_1")
            if xyz is not None:
                pc = xyz[0].cpu().numpy().astype(np.float32)  # (Hm, Wm, 3)
                pc[..., 0] *= sx
                pc[..., 1] *= sy
                point_clouds.append(pc)

            del output_dict
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        return SceneFlowResult(
            scene_flow=scene_flow,
            point_clouds=point_clouds,
            num_pairs=len(scene_flow),
        )
