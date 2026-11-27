"""
Context Compressor — Keyframe Selection, State Extraction, Prompt Building.

Externalizes long-horizon reasoning from video generation models by
compressing the observed video context into a structured world-state
summary.  The video generation model (LTX, Wan) then acts as a
**renderer**, receiving only:

    1. A visual prefix (last ~3 seconds of observed video)
    2. A state-faithful text prompt derived from the world-state summary

The VLM is **purely observational** — it is never told that errors exist
or what to look for.  It simply describes what it sees in the keyframes.
If something unusual happened, it should independently notice it.

The ``StateMemory`` abstract interface enables future backends (3D point
cloud memory, object tracking, scene graphs) to slot in alongside or
replace the VLM.

Usage::

    from models.vlms.context_compressor import (
        KeyframeSelector,
        VLMStateMemory,
        build_state_faithful_prompt,
    )

    selector = KeyframeSelector()
    keyframes = selector.select(
        total_pre_pnr_frames=120,
        pnr_index=90,
        fps=30.0,
    )

    memory = VLMStateMemory(vlm_device="cuda:1")
    state = memory.extract(analysis_frames, keyframes.analysis_roles)

    prompt, neg = build_state_faithful_prompt(state, chunk_index=0)
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────


@dataclass
class KeyframeSelection:
    """Result of keyframe selection for a single video segment.

    Attributes
    ----------
    analysis_indices : list of int
        Frame indices selected for VLM analysis (4–6 sparse frames).
    analysis_roles : list of str
        Semantic role for each analysis frame (e.g. ``"scene_setup"``).
    prefix_indices : list of int
        Frame indices for dense visual prefix (last ~3 seconds).
        Used as V2V conditioning in the generation phase.
    """

    analysis_indices: List[int]
    analysis_roles: List[str]
    prefix_indices: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KeyframeSelection":
        return cls(**d)


@dataclass
class WorldStateSummary:
    """Structured world-state extracted from video context.

    Produced by any ``StateMemory`` backend.  Consumed by the
    ``PromptBuilder`` to generate state-faithful text prompts.

    All fields are derived from visual observation only — no
    annotation text, error labels, or hints are included.
    """

    scene: str = ""
    actors: str = ""
    task: str = ""
    sequence_of_events: str = ""
    noteworthy_observations: str = ""
    final_state: Dict[str, str] = field(default_factory=dict)
    physical_constraints: List[str] = field(default_factory=list)
    predicted_continuation: Dict[str, str] = field(default_factory=dict)
    raw_json: Dict[str, Any] = field(default_factory=dict)
    source: str = ""  # "vlm", "3d_memory", "cached"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WorldStateSummary":
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known_fields}
        return cls(**filtered)


# ──────────────────────────────────────────────────────────────────────
# Keyframe Selector
# ──────────────────────────────────────────────────────────────────────


class KeyframeSelector:
    """Deterministic keyframe selection from pre-PNR context.

    Picks a small set of semantically meaningful frames for VLM analysis
    and a dense visual prefix for video-generation conditioning.
    No GPU required.
    """

    def select(
        self,
        total_pre_pnr_frames: int,
        pnr_index: int,
        fps: float,
        max_keyframes: int = 6,
        visual_prefix_seconds: float = 3.0,
    ) -> KeyframeSelection:
        """Select keyframes from the pre-PNR frame range.

        Parameters
        ----------
        total_pre_pnr_frames : int
            Number of frames from segment start to PNR (inclusive).
        pnr_index : int
            Index of the PNR frame within the segment.
        fps : float
            Frame rate of the segment.
        max_keyframes : int
            Maximum sparse keyframes for VLM analysis.
        visual_prefix_seconds : float
            Duration of the dense visual prefix (last N seconds).

        Returns
        -------
        KeyframeSelection
            Selected frame indices and their semantic roles.
        """
        if total_pre_pnr_frames <= 0:
            return KeyframeSelection(
                analysis_indices=[0],
                analysis_roles=["transition"],
                prefix_indices=[0],
            )

        pnr_index = min(pnr_index, total_pre_pnr_frames - 1)

        # ── Analysis keyframes (sparse, for VLM) ──
        analysis = []  # list of (index, role)

        # Frame 0: scene establishment
        analysis.append((0, "scene_setup"))

        # Mid-action: ~1/3 of the way through
        mid_idx = total_pre_pnr_frames // 3
        if mid_idx > 0 and mid_idx != pnr_index:
            analysis.append((mid_idx, "mid_action"))

        # Pre-transition: ~1 second before PNR
        pre_transition_idx = max(0, pnr_index - int(fps * 1.0))
        if pre_transition_idx not in {a[0] for a in analysis}:
            analysis.append((pre_transition_idx, "pre_transition"))

        # Transition moment: the PNR frame itself
        if pnr_index not in {a[0] for a in analysis}:
            analysis.append((pnr_index, "transition"))

        # If we still have budget, add a frame at 2/3 of the way
        if len(analysis) < max_keyframes:
            two_third_idx = (total_pre_pnr_frames * 2) // 3
            if two_third_idx not in {a[0] for a in analysis}:
                analysis.append((two_third_idx, "late_action"))

        # Sort by frame index, cap at max_keyframes
        analysis.sort(key=lambda x: x[0])
        analysis = analysis[:max_keyframes]

        analysis_indices = [a[0] for a in analysis]
        analysis_roles = [a[1] for a in analysis]

        # ── Visual prefix (dense, for V2V conditioning) ──
        prefix_frame_count = max(1, int(fps * visual_prefix_seconds))
        prefix_start = max(0, pnr_index - prefix_frame_count + 1)
        prefix_indices = list(range(prefix_start, pnr_index + 1))

        return KeyframeSelection(
            analysis_indices=analysis_indices,
            analysis_roles=analysis_roles,
            prefix_indices=prefix_indices,
        )


# ──────────────────────────────────────────────────────────────────────
# State Memory — Abstract Interface
# ──────────────────────────────────────────────────────────────────────


class StateMemory(ABC):
    """Pluggable world-state extraction from video context.

    Current implementations:
        - ``VLMStateMemory`` — VLM-based visual analysis
    Future implementations:
        - 3D point cloud memory
        - Object tracking + scene graphs
    """

    @abstractmethod
    def extract(
        self,
        keyframes: List[Image.Image],
        roles: List[str],
    ) -> WorldStateSummary:
        """Extract world state from selected keyframes.

        Parameters
        ----------
        keyframes : list of PIL.Image.Image
            Selected analysis keyframes.
        roles : list of str
            Semantic role of each keyframe (e.g. ``"scene_setup"``).

        Returns
        -------
        WorldStateSummary
            Structured world-state summary.
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Release resources (GPU memory, API connections, etc.)."""
        ...


# ──────────────────────────────────────────────────────────────────────
# VLM State Memory
# ──────────────────────────────────────────────────────────────────────

# VLM prompts are loaded from configs/prompts/vlm/state_extraction.yaml


class VLMStateMemory(StateMemory):
    """Observe video keyframes via VLM and extract world state.

    The VLM is given NO hints about errors, annotations, or expected
    behavior.  It simply describes what it observes in the frames.

    Supports two backend modes based on ``perception.yaml``:
        - ``engine: "vllm"`` — batched inference via ``VLMBackend``
        - ``engine: "transformers"`` — direct GPU via model class
          (Qwen 3.6)

    Parameters
    ----------
    vlm_model : str
        VLM model key (e.g. ``"qwen25_vl_7b"``, ``"qwen36"``).
    vlm_device : str
        GPU device for VLM inference (e.g. ``"cuda:1"``).
    """

    def __init__(
        self,
        vlm_model: str = "qwen25_vl_7b",
        vlm_device: str = "cuda:1",
        config_overrides: dict | None = None,
    ):
        self.vlm_model = vlm_model
        self.vlm_device = vlm_device
        # Machine-specific engine overrides (same shape as the model's
        # perception.yaml entry); deep-merged over it at load time.
        self._config_overrides = dict(config_overrides or {})
        self._backend = None          # VLMBackend (vLLM)
        self._direct_model = None     # Direct Transformers model
        self._backend_type = None     # "vllm" or "transformers"

    def _ensure_loaded(self):
        """Lazy-load the VLM backend on first use.

        Checks ``perception.yaml`` for the model's ``engine`` field:
        - ``"vllm"`` (default) → ``VLMBackend.from_config()``
        - ``"transformers"`` → direct model class (KimiK26Model, Qwen36Model)
        """
        if self._backend is not None or self._direct_model is not None:
            return

        logger.info(
            "Loading VLM %s on %s for state extraction...",
            self.vlm_model, self.vlm_device,
        )

        # Determine engine type from perception.yaml (+ machine overrides)
        engine = "vllm"  # default
        try:
            from configs import load_model_config
            perception_cfg = load_model_config("perception")
            vlm_cfg = perception_cfg.get("vlm", {})
            model_cfg = vlm_cfg.get(self.vlm_model, {})
            engine = self._config_overrides.get(
                "engine", model_cfg.get("engine", "vllm")
            )
        except Exception as exc:
            logger.warning(
                "Could not read perception.yaml for engine type, "
                "defaulting to vllm: %s", exc,
            )

        if engine == "transformers":
            self._load_transformers_backend()
        else:
            self._load_vllm_backend()

    def _load_vllm_backend(self):
        """Load VLM via vLLM batched inference (default path)."""
        try:
            from evaluation.tools.backends.vlm_backend import VLMBackend
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "VLMBackend not available. Ensure the evaluation tools "
                "are installed (evaluation/tools/backends/vlm_backend.py).\n"
                f"Original error: {exc}"
            )

        try:
            self._backend = VLMBackend.from_config(
                self.vlm_model,
                device_override=self.vlm_device,
                overrides=self._config_overrides or None,
            )
            self._backend.load()
        except Exception:
            self._backend = None
            raise
        self._backend_type = "vllm"
        logger.info("VLM loaded successfully (vLLM backend).")

    def _load_transformers_backend(self):
        """Load a direct Transformers VLM (Qwen 3.6)."""
        if self.vlm_model == "qwen36":
            from models.vlms.qwen36 import Qwen36Model
            self._direct_model = Qwen36Model()
        else:
            raise ValueError(
                f"No transformers backend available for '{self.vlm_model}'. "
                f"Supported: qwen36"
            )
        self._backend_type = "transformers"
        logger.info(
            "VLM loaded successfully (transformers backend: %s).",
            self.vlm_model,
        )

    def extract(
        self,
        keyframes: List[Image.Image],
        roles: List[str],
    ) -> WorldStateSummary:
        """Extract world state by querying the VLM with keyframes.

        The VLM receives all keyframes in a single multi-image prompt
        with neutral role labels (e.g. "early in the video," "middle,"
        "final observed moment").  No error hints or annotation text.
        """
        self._ensure_loaded()

        # Load VLM prompts from YAML config
        from configs.prompts import get_vlm_prompts
        vlm_cfg = get_vlm_prompts()
        vlm_system = vlm_cfg.get("system_prompt", "").rstrip()
        vlm_user_template = vlm_cfg.get("user_prompt_template", "")
        role_labels = vlm_cfg.get("role_labels", {})

        # Build frame descriptions for the prompt
        frame_descs = []
        for i, (frame, role) in enumerate(zip(keyframes, roles)):
            label = role_labels.get(role, f"frame {i + 1}")
            frame_descs.append(f"- Frame {i + 1} ({label}): [image]")
        frame_descriptions = "\n".join(frame_descs)

        user_prompt = vlm_user_template.format(
            frame_descriptions=frame_descriptions,
        )

        full_prompt = f"{vlm_system}\n\n{user_prompt}"

        # Dispatch based on backend type
        if self._backend_type == "transformers":
            raw_text = self._query_transformers(full_prompt, keyframes)
        else:
            # vLLM path: batched query
            results = self._backend.query_batch(
                prompts=[full_prompt],
                images_per_prompt=[keyframes],
            )
            raw_text = results[0] if results else ""

        return self._parse_vlm_response(raw_text)

    def _query_transformers(
        self,
        prompt: str,
        keyframes: List[Image.Image],
        max_new_tokens: int = 2048,
    ) -> str:
        """Query a direct Transformers VLM with multi-image prompt.

        Uses ``generate_from_image()`` with the first keyframe and
        embeds all frame descriptions in the text prompt.  For models
        that support multi-image input, all keyframes are passed.
        """
        assert self._direct_model is not None

        # Both KimiK26Model and Qwen36Model support generate_from_image
        # with a single PIL image.  For multi-frame analysis, we compose
        # a grid or use the first + last frames as visual anchors.
        if len(keyframes) == 1:
            return self._direct_model.generate_from_image(
                keyframes[0], prompt,
                enable_thinking=False,
                max_new_tokens=max_new_tokens,
            )

        # Multi-image: use the model's native multi-image support
        # by building a composite prompt with all frames
        try:
            # Try multi-image via _build_messages if available
            messages = self._direct_model._build_messages(
                prompt, images=keyframes,
            )
            params = self._direct_model._get_sampling_params("instruct")
            import torch

            text = self._direct_model.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self._direct_model.processor(
                text=[text],
                images=keyframes,
                return_tensors="pt",
                padding=True,
            ).to(self._direct_model.model.device)
            self._direct_model._strip_unsupported_keys(inputs)

            with torch.inference_mode():
                output_ids = self._direct_model.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    **params,
                )
            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            response = self._direct_model.processor.batch_decode(
                generated_ids, skip_special_tokens=True,
            )[0]
            return response
        except Exception as exc:
            logger.warning(
                "Multi-image query failed (%s), falling back to "
                "single-image with first keyframe.", exc,
            )
            return self._direct_model.generate_from_image(
                keyframes[0], prompt,
                enable_thinking=False,
                max_new_tokens=max_new_tokens,
            )

    @staticmethod
    def _parse_vlm_response(raw_text: str) -> WorldStateSummary:
        """Parse VLM JSON response into WorldStateSummary.

        Handles common VLM output quirks: markdown code fences,
        trailing text after JSON, etc.
        """
        text = raw_text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            first_newline = text.index("\n") if "\n" in text else len(text)
            text = text[first_newline + 1:]
        if text.endswith("```"):
            text = text[:-3].rstrip()

        # Try to extract JSON object
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON within the text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    data = json.loads(text[start:end])
                except json.JSONDecodeError:
                    logger.warning(
                        "Failed to parse VLM response as JSON. "
                        "Using raw text as sequence_of_events."
                    )
                    data = {"sequence_of_events": raw_text[:500]}
            else:
                data = {"sequence_of_events": raw_text[:500]}

        return WorldStateSummary(
            scene=data.get("scene", ""),
            actors=data.get("actors", ""),
            task=data.get("task", ""),
            sequence_of_events=data.get("sequence_of_events", ""),
            noteworthy_observations=data.get("noteworthy_observations", ""),
            final_state=data.get("final_state", {}),
            physical_constraints=data.get("physical_constraints", []),
            predicted_continuation=data.get("predicted_continuation", {}),
            raw_json=data,
            source="vlm",
        )

    def unload(self) -> None:
        """Release VLM GPU memory."""
        if self._backend is not None:
            self._backend.unload()
            self._backend = None
        if self._direct_model is not None:
            del self._direct_model
            self._direct_model = None
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        self._backend_type = None
        logger.info("VLM state memory unloaded.")


# ──────────────────────────────────────────────────────────────────────
# Prompt Builder
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────
# Hand-reference sanitizer
# ──────────────────────────────────────────────────────────────────────

import re

# Patterns that trigger hand hallucination in diffusion models.
# Order matters — longer patterns first to avoid partial replacement.
_HAND_PATTERNS = [
    (re.compile(r"\b(held|holding|gripping|grasping) in (right|left) hand\b", re.I),
     r"\1"),
    (re.compile(r"\b(right|left) hand (holds?|grips?|grasps?)\b", re.I),
     r"\2"),
    (re.compile(r"\bhands? (resting|placed|positioned) on\b", re.I),
     r"resting on"),
    (re.compile(r"\bwith (both |two )?hands?\b", re.I),
     r""),
    (re.compile(r"\bin (right|left) hand\b", re.I),
     r""),
    (re.compile(r"\bhands?\b", re.I),
     r"grip"),
]


def _sanitize_hand_refs(text: str) -> str:
    """Replace hand-specific language with neutral alternatives.

    Diffusion models interpret explicit hand references as instructions
    to synthesize hands, which frequently produces phantom/disembodied
    hand artifacts.  This replaces common VLM hand descriptions with
    neutral action-oriented alternatives.
    """
    result = text
    for pattern, replacement in _HAND_PATTERNS:
        result = pattern.sub(replacement, result)
    # Clean up double spaces from removals
    result = re.sub(r"  +", " ", result).strip()
    return result


def _truncate_to_last_sentences(text: str, max_sentences: int = 3) -> str:
    """Keep only the last *max_sentences* sentences from a text block.

    Handles ``→``-separated window segments (from windowed VLM queries)
    by taking only the last segment, then truncating to *max_sentences*.
    """
    # If text contains window separators, take only the last window
    if "→" in text:
        segments = [s.strip() for s in text.split("→")]
        text = segments[-1]

    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sentences) <= max_sentences:
        return text.strip()
    return " ".join(sentences[-max_sentences:])


def _deduplicate_text(text_a: str, text_b: str) -> bool:
    """Return True if text_a and text_b are substantially the same."""
    # Simple heuristic: if 80%+ of words overlap, consider them duplicates
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
    return overlap > 0.8


def build_state_faithful_prompt(
    state: WorldStateSummary,
    chunk_index: int = 0,
    chunk_duration_seconds: float = 10.0,
    total_chunks: int = 1,
    prompt_style: str = "state_baseline",
) -> Tuple[str, str]:
    """Build a state-faithful generation prompt from world-state summary.

    The prompt faithfully describes the observed world state.  It does
    NOT use words like "error," "mistake," or "wrong."  If the VLM
    noticed something unusual, that observation flows into the prompt
    naturally through ``noteworthy_observations`` and ``final_state``.

    Parameters
    ----------
    state : WorldStateSummary
        Pre-computed world-state summary.
    chunk_index : int
        Rolling chunk index (0 = first chunk after observed context).
    chunk_duration_seconds : float
        Duration of each chunk in seconds.
    total_chunks : int
        Total number of chunks to generate.
    prompt_style : str
        ``"state_baseline"`` (original) or ``"anticipated"`` (clean).

    Returns
    -------
    tuple of (str, str)
        ``(positive_prompt, negative_prompt)``.
    """
    duration = int(chunk_duration_seconds)

    # Determine which continuation anchor to use
    time_offset = (chunk_index + 1) * chunk_duration_seconds
    anchor_key = f"+{int(time_offset)}s"
    # Find the closest anchor from the predicted continuation
    continuation_text = ""
    if state.predicted_continuation:
        # Try exact match first, then closest
        if anchor_key in state.predicted_continuation:
            continuation_text = state.predicted_continuation[anchor_key]
        else:
            # Use the closest anchor that doesn't exceed our time
            sorted_keys = sorted(
                state.predicted_continuation.keys(),
                key=lambda k: abs(int(k.strip("+s")) - time_offset)
                if k.strip("+s").isdigit() else 999,
            )
            if sorted_keys:
                continuation_text = state.predicted_continuation[sorted_keys[0]]

    # Format final state — sanitize hand references to avoid triggering
    # the diffusion model to hallucinate extra/disembodied hands.
    final_state_lines = []
    for obj, obj_state in state.final_state.items():
        # Skip actor_pose entries that are heavily hand-focused
        if obj == "actor_pose":
            # Rephrase to avoid hand triggers
            sanitized = _sanitize_hand_refs(obj_state)
            final_state_lines.append(f"  - {obj}: {sanitized}")
        else:
            final_state_lines.append(
                f"  - {obj}: {_sanitize_hand_refs(obj_state)}"
            )
    final_state_text = "\n".join(final_state_lines) if final_state_lines else ""

    # Format physical constraints
    constraints_text = ""
    if state.physical_constraints:
        constraints_lines = [f"  - {c}" for c in state.physical_constraints]
        constraints_text = "\n".join(constraints_lines)

    # ── "anticipated" style: cleaner prompt for V2V generation ──
    if prompt_style == "anticipated":
        return _build_anticipated_prompt(
            state, chunk_index, duration,
            continuation_text, final_state_text, constraints_text,
        )

    # ── Original prompt assembly (used by state_baseline) ──
    if chunk_index == 0:
        # First chunk: full state description
        parts = [
            "The video continues from the observed sequence.",
        ]

        if state.actors and state.task and state.scene:
            parts.append(
                f"{state.actors} has been {state.task} in {state.scene}."
            )

        if state.sequence_of_events:
            parts.append(
                f"Observed progression: {state.sequence_of_events}"
            )

        if state.noteworthy_observations:
            parts.append(state.noteworthy_observations)

        if final_state_text:
            parts.append(f"At the final moment:\n{final_state_text}")

        if continuation_text:
            parts.append(
                f"Continue the next {duration}s naturally given this state: "
                f"{continuation_text}"
            )
        else:
            parts.append(
                f"Continue the next {duration}s naturally given this state."
            )

        if constraints_text:
            parts.append(
                f"Physical continuity:\n{constraints_text}"
            )

        parts.append(
            "Maintain the same environment, camera angle, lighting, "
            "and person identity."
        )

        positive = "\n".join(parts)

    else:
        # Subsequent chunks: lighter prompt
        parts = [
            "Continuing naturally from the previous moment.",
        ]

        if continuation_text:
            parts.append(f"{continuation_text}")

        if constraints_text:
            parts.append(f"Physical continuity:\n{constraints_text}")

        parts.append("Maintain visual consistency.")

        positive = "\n".join(parts)

    negative = (
        "blurry, out of focus, flickering, distorted proportions, "
        "sudden scene change, different person, different environment"
    )

    # ── state_baseline: add camera anticipation + consistency ──
    from configs.setting_aliases import normalize_setting
    prompt_style = normalize_setting(prompt_style)
    if prompt_style == "state_baseline":
        from configs.prompts import (
            get_anticipation_prompt_config,
            get_negative_prompt,
        )
        ant_cfg = get_anticipation_prompt_config()

        if chunk_index == 0:
            positive = (
                positive
                + "\n" + ant_cfg.get("camera_suffix", "")
                + "\n" + ant_cfg.get("consistency_footer", "")
            )
        else:
            positive = (
                positive
                + "\n" + ant_cfg.get("subsequent_camera", "")
                + "\n" + ant_cfg.get("consistency_short", "")
            )

        negative = get_negative_prompt("anticipation")

    return positive, negative


def _build_anticipated_prompt(
    state: WorldStateSummary,
    chunk_index: int,
    duration: int,
    continuation_text: str,
    final_state_text: str,
    constraints_text: str,
) -> Tuple[str, str]:
    """Build a clean anticipated prompt for V2V generation.

    Addresses issues found in the original template:
    - Uses labeled sections instead of interpolated phrases
    - Truncates sequence_of_events to last window / 3 sentences
    - Deduplicates noteworthy_observations vs physical_constraints
    - Uses object values as labels in final_state display
    """
    from configs.prompts import (
        get_anticipation_prompt_config,
        get_negative_prompt,
    )
    ant_cfg = get_anticipation_prompt_config()

    if chunk_index == 0:
        parts = [
            "The video continues from the observed sequence.",
        ]

        # Labeled sections — avoids broken grammar from sentence-length fields
        if state.scene:
            parts.append(f"Setting: {state.scene.rstrip('.')}.")

        if state.actors:
            parts.append(f"Person: {state.actors.rstrip('.')}.")

        if state.task:
            parts.append(f"Activity: {state.task.rstrip('.')}.")

        # Truncated sequence — only the most recent observations
        if state.sequence_of_events:
            truncated = _truncate_to_last_sentences(
                state.sequence_of_events, max_sentences=3,
            )
            parts.append(f"Recent actions: {truncated}")

        # Noteworthy observations (only if not duplicated in constraints)
        noteworthy_is_dup = False
        if state.noteworthy_observations and state.physical_constraints:
            combined_constraints = " ".join(state.physical_constraints)
            noteworthy_is_dup = _deduplicate_text(
                state.noteworthy_observations, combined_constraints,
            )

        if state.noteworthy_observations and not noteworthy_is_dup:
            parts.append(state.noteworthy_observations.rstrip(".") + ".")

        # Final state — use object values as labels where possible
        if final_state_text:
            parts.append(f"At the final moment:\n{final_state_text}")

        # Continuation prediction
        if continuation_text:
            parts.append(
                f"Continue the next {duration}s naturally: "
                f"{continuation_text}"
            )
        else:
            parts.append(
                f"Continue the next {duration}s naturally."
            )

        # Physical constraints (deduplicated)
        if constraints_text and not noteworthy_is_dup:
            parts.append(f"Physical continuity:\n{constraints_text}")

        parts.append(
            "Maintain the same environment, camera angle, lighting, "
            "and person identity."
        )

        # Camera + consistency suffixes
        parts.append(ant_cfg.get("camera_suffix", ""))
        parts.append(ant_cfg.get("consistency_footer", ""))

        positive = "\n".join(p for p in parts if p)

    else:
        # Subsequent chunks: lighter prompt
        parts = [
            "Continuing naturally from the previous moment.",
        ]

        if continuation_text:
            parts.append(continuation_text)

        if constraints_text:
            parts.append(f"Physical continuity:\n{constraints_text}")

        parts.append("Maintain visual consistency.")
        parts.append(ant_cfg.get("subsequent_camera", ""))
        parts.append(ant_cfg.get("consistency_short", ""))

        positive = "\n".join(p for p in parts if p)

    negative = get_negative_prompt("anticipation")

    return positive, negative


# ──────────────────────────────────────────────────────────────────────
# Persistence helpers
# ──────────────────────────────────────────────────────────────────────


def save_state_json(state: WorldStateSummary, path: str) -> None:
    """Save a WorldStateSummary to disk as JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)
    logger.debug("State summary saved: %s", path)


def load_state_json(path: str) -> Optional[WorldStateSummary]:
    """Load a cached WorldStateSummary from disk."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = WorldStateSummary.from_dict(data)
    summary.source = "cached"
    return summary


def save_keyframe_selection(selection: KeyframeSelection, path: str) -> None:
    """Save a KeyframeSelection to disk as JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(selection.to_dict(), f, indent=2)


def load_keyframe_selection(path: str) -> Optional[KeyframeSelection]:
    """Load a cached KeyframeSelection from disk."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return KeyframeSelection.from_dict(data)
