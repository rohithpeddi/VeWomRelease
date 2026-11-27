"""
VBenchAlignmentTool — prompt-conditioned alignment dimensions.

Scores how well the video matches its generation prompt:

- **scene**             — CLIP image↔text similarity (video vs prompt)
- **color**             — CLIP similarity vs a colour-framed prompt
- **appearance_style**  — CLIP similarity vs a style-framed prompt
- **overall_consistency** — mean of the CLIP image↔text similarity and the
  ViCLIP video↔text similarity
- **temporal_style**    — ViCLIP video↔text similarity vs a motion-framed prompt

Colour/style/temporal use lightweight prompt templates (documented proxies,
``exact_vbench: false``).

**No graceful degradation:** a missing prompt, CLIP backend, ViCLIP backend, or
cached CLIP features raises immediately.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools import vbench_common as vc

logger = logging.getLogger(__name__)


class VBenchAlignmentTool(BaseTool):
    """Prompt-conditioned alignment scores (CLIP + ViCLIP) in [0, 1]."""

    def __init__(self, cache_dir=None, clip_backend: Any = None,
                 viclip_backend: Any = None):
        super().__init__(cache_dir=cache_dir)
        self.clip_backend = clip_backend
        self.viclip_backend = viclip_backend
        # Per-video settings (set by the runner before .run()).
        self.prompt: Optional[str] = None
        self.frame_interval = None  # None -> global frame-skip setting

    @property
    def name(self) -> str:
        return "vbench_alignment"

    @property
    def description(self) -> str:
        return (
            "VBench-style prompt alignment: scene, color, appearance style, "
            "temporal style, and overall consistency (CLIP + ViCLIP) in [0, 1]."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Generation prompt."},
                "frame_interval": {"type": "integer", "default": 1},
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["clip_extractor"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        video_id = self._video_id(video_path)
        prompt = kwargs.get("prompt", self.prompt)
        from evaluation.tools.frame_sampling import resolve_frame_interval
        frame_interval = resolve_frame_interval(kwargs.get("frame_interval", self.frame_interval))

        if not prompt:
            raise RuntimeError(
                f"No prompt resolved for {video_path}. Alignment dimensions are "
                f"prompt-conditioned; ensure the generation manifest covers this "
                f"video (see VBenchPromptResolver)."
            )
        if self.clip_backend is None:
            raise RuntimeError("VBenchAlignmentTool requires a CLIP backend.")
        if self.viclip_backend is None:
            raise RuntimeError("VBenchAlignmentTool requires a ViCLIP backend.")

        # Video image embedding (mean of cached CLIP features from step 14).
        feats = vc.load_cached_clip_features(self.cache_dir, video_id)
        video_emb = feats.astype(np.float32).mean(axis=0)
        n = np.linalg.norm(video_emb)
        if n > 0:
            video_emb = video_emb / n

        clip_scores = self._clip_alignment(video_emb, prompt)

        frames = vc.load_frames(video_path, frame_interval)
        temporal = self._viclip_score(frames, f"the motion and temporal dynamics of {prompt}")
        viclip_overall = self._viclip_score(frames, prompt)

        overall = float(np.mean([clip_scores["overall"]["score"], viclip_overall["score"]]))

        data: Dict[str, Any] = {
            "scene": clip_scores["scene"],
            "color": clip_scores["color"],
            "appearance_style": clip_scores["appearance_style"],
            "temporal_style": temporal,
            "overall_consistency": {"score": overall},
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={
                "exact_vbench": False,
                "prompt_used": prompt,
                "backbones": {"text": "clip-vit-l-14",
                              "video_text": self.viclip_backend.backbone_name},
            },
        )

    # -- helpers ----------------------------------------------------------

    def _clip_alignment(self, video_emb: np.ndarray, prompt: str) -> Dict[str, Dict[str, Any]]:
        templates = {
            "scene": prompt,
            "color": f"the colors of {prompt}",
            "appearance_style": f"the visual appearance and style of {prompt}",
            "overall": prompt,
        }
        keys = list(templates.keys())
        text_embs = self.clip_backend.embed_texts([templates[k] for k in keys])
        out: Dict[str, Dict[str, Any]] = {}
        for i, k in enumerate(keys):
            cos = float(np.dot(text_embs[i], video_emb))
            out[k] = {"score": vc.cosine_to_unit(cos)}
        return out

    def _viclip_score(self, frames: List[np.ndarray], text: str) -> Dict[str, Any]:
        sim = self.viclip_backend.video_text_similarity(frames, [text])
        if sim.size == 0:
            raise RuntimeError("ViCLIP returned no similarity score")
        return {"score": float(sim[0])}
