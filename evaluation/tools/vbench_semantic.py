"""
VBenchSemanticTool — object class, multiple objects, human action, spatial
relationship.

CPU-only, prompt-conditioned proxies derived entirely from existing caches
(no new model). VBench uses RAM/GRiT here; we substitute the detections,
poses, captions and RCC-8 relations this repo already computes:

- **object_class**         — fraction of prompt content-words realised by a
  detected object label (``object_detector``).
- **multiple_objects**     — fraction of frames showing ≥ 2 distinct objects.
- **human_action**         — person presence (``object_detector`` / ``vitpose``)
  blended with prompt↔caption keyword overlap (``video_captioner``).
- **spatial_relationship** — fraction of RCC-8 relations (``spatial_relation``)
  consistent with the topological relation stated in the prompt.

**No graceful degradation:** a missing prompt, missing cache, or a prompt that
does not express a (topological) spatial relation raises immediately — the
caller is expected to feed prompts/caches appropriate to the dimensions.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

from evaluation.tools.base_tool import BaseTool, ToolResult
from evaluation.tools import vbench_common as vc

logger = logging.getLogger(__name__)

_STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "with", "is",
    "are", "was", "were", "be", "by", "for", "from", "this", "that", "these",
    "those", "it", "its", "as", "into", "onto", "over", "under", "video",
    "scene", "frame", "continue", "naturally",
}

# Topological prompt keyword → RCC-8 relation codes that satisfy it.
_TOPO_MAP: Dict[str, Set[str]] = {
    "inside": {"NTPP", "TPP"},
    "within": {"NTPP", "TPP"},
    "in": {"NTPP", "TPP"},
    "contains": {"NTPPi", "TPPi"},
    "containing": {"NTPPi", "TPPi"},
    "touching": {"EC", "TPP", "TPPi", "PO"},
    "on": {"EC", "TPP", "TPPi"},
    "overlapping": {"PO"},
    "separate": {"DC"},
    "apart": {"DC"},
    "away": {"DC"},
}
_RCC8_CODES = {"DC", "EC", "PO", "EQ", "TPP", "NTPP", "TPPi", "NTPPi"}
_PERSON_LABELS = {"person", "human", "man", "woman", "people", "hand", "child", "boy", "girl"}


def _content_words(text: str) -> List[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


class VBenchSemanticTool(BaseTool):
    """Object/relation/action prompt-alignment proxies from existing caches."""

    def __init__(self, cache_dir=None):
        super().__init__(cache_dir=cache_dir)
        self.prompt: Optional[str] = None

    @property
    def name(self) -> str:
        return "vbench_semantic"

    @property
    def description(self) -> str:
        return (
            "VBench-style object class, multiple objects, human action, and "
            "spatial relationship proxies from detector/pose/caption/RCC-8 caches."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"prompt": {"type": "string", "description": "Generation prompt."}},
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation", "video_captioner"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        video_id = self._video_id(video_path)
        prompt = kwargs.get("prompt", self.prompt)
        if not prompt:
            raise RuntimeError(
                f"No prompt resolved for {video_path}. The semantic dimensions "
                f"are prompt-conditioned; ensure the generation manifest covers "
                f"this video (see VBenchPromptResolver)."
            )

        det = self._load_upstream_cache("object_detector", video_id)

        data: Dict[str, Any] = {
            "object_class": self._object_class(det, prompt),
            "multiple_objects": self._multiple_objects(det),
            "human_action": self._human_action(video_id, det, prompt),
            "spatial_relationship": self._spatial_relationship(video_id, prompt),
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"exact_vbench": False, "prompt_used": prompt,
                      "backbones": {"objects": "sam3", "poses": "vitpose",
                                    "caption": "vlm", "spatial": "rcc8"}},
        )

    # -- dimensions -------------------------------------------------------

    def _object_class(self, det: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        labels = [str(l).lower() for l in det.get("unique_objects", [])]
        if not labels:
            raise ValueError("object_detector cache has no detected objects")
        words = _content_words(prompt)
        if not words:
            raise ValueError(f"prompt has no content words: {prompt!r}")
        label_tokens: Set[str] = set()
        for lab in labels:
            label_tokens.update(lab.split())
        matched = sum(1 for w in words if w in label_tokens)
        return {"score": float(matched / len(words)),
                "matched_words": matched, "prompt_words": len(words)}

    def _multiple_objects(self, det: Dict[str, Any]) -> Dict[str, Any]:
        frame_dets = det.get("frame_detections", {})
        if not frame_dets:
            raise ValueError("object_detector cache has no per-frame detections")
        multi = 0
        total = 0
        for _, dets in frame_dets.items():
            total += 1
            distinct = {str(d.get("label", "")).lower() for d in dets}
            distinct.discard("")
            if len(distinct) >= 2:
                multi += 1
        return {"score": float(multi / total), "frames_with_multiple": multi,
                "frames": total}

    def _human_action(self, video_id: str, det: Dict[str, Any], prompt: str) -> Dict[str, Any]:
        labels = {str(l).lower() for l in det.get("unique_objects", [])}
        person_present = bool(labels & _PERSON_LABELS)
        if not person_present:
            poses = self._load_upstream_cache("vitpose_poses", video_id)
            person_present = bool(poses.get("poses"))

        cap = self._load_upstream_cache("video_captioner", video_id)
        caption_text = str(cap.get("caption", ""))
        keywords = [str(k).lower() for k in cap.get("action_keywords", [])]
        cap_words = set(_content_words(caption_text)) | set(keywords)
        prompt_words = set(_content_words(prompt))
        if not prompt_words:
            raise ValueError(f"prompt has no content words: {prompt!r}")
        overlap = len(prompt_words & cap_words) / len(prompt_words)

        score = float(np.mean([1.0 if person_present else 0.0, overlap]))
        return {"score": score, "person_present": person_present,
                "caption_overlap": overlap}

    def _spatial_relationship(self, video_id: str, prompt: str) -> Dict[str, Any]:
        keywords = [k for k in _TOPO_MAP if re.search(rf"\b{k}\b", prompt.lower())]
        if not keywords:
            raise ValueError(
                f"prompt expresses no topological spatial relation "
                f"(supported: {sorted(_TOPO_MAP)}; directional relations are not "
                f"verifiable with RCC-8): {prompt!r}"
            )
        rel = self._load_upstream_cache("spatial_relation", video_id)

        expected: Set[str] = set()
        for k in keywords:
            expected |= _TOPO_MAP[k]

        codes = self._collect_rcc8_codes(rel)
        if not codes:
            raise ValueError(
                f"spatial_relation cache for {video_id} contains no RCC-8 relations"
            )
        matched = sum(1 for c in codes if c in expected)
        return {"score": float(matched / len(codes)),
                "expected": sorted(expected), "matched": matched,
                "total_relations": len(codes)}

    @staticmethod
    def _collect_rcc8_codes(obj: Any) -> List[str]:
        """Walk a nested structure and collect any RCC-8 relation codes found."""
        found: List[str] = []

        def _walk(node: Any) -> None:
            if isinstance(node, str):
                if node in _RCC8_CODES:
                    found.append(node)
            elif isinstance(node, dict):
                for v in node.values():
                    _walk(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    _walk(v)

        _walk(obj)
        return found
