"""
Prompt Builder — Cinematography-Aware Prompts for Video Generation.

Builds high-quality, structured prompts for video-to-video continuation
and anticipation generation using a 6-layer "golden stack":

    1. Subject & action
    2. Environment
    3. Motion & physics
    4. Camera behavior — follow & anticipate
    5. Consistency constraints
    6. Rendering style

The builder is dataset-aware: CaptainCook segments receive kitchen-specific
physics descriptors, HoloAssist receives assembly-oriented language, and
Oops receives generic but physically grounded descriptions.

Camera anticipation (Layer 4) is a key feature — prompts explicitly instruct
the model to follow the established camera movement and anticipate where
the camera would naturally move next based on the action trajectory.

All prompt text is loaded from YAML configs in ``configs/prompts/v2v/``.

Usage::

    from models.vid_gen.prompt_builder import V2VPromptBuilder, PromptStyle

    builder = V2VPromptBuilder()
    prompt = builder.build(
        sample=dataset_sample,
        dataset_name="captaincook",
        prompt_style="baseline",
    )
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from configs.setting_aliases import normalize_setting
from configs.prompts import (
    get_anticipation_prompt_config,
    get_negative_prompt,
    get_v2v_prompt_config,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Prompt Styles
# ──────────────────────────────────────────────────────────────────────


class PromptStyle(Enum):
    """Available prompt styles for video generation."""

    BASELINE = "baseline"
    """V2V: Rich continuation prompt with camera anticipation."""

    BASELINE_DETAILED = "baseline_detailed"
    """V2V: Maximum detail variant with lens/material/energy language."""

    STATE_BASELINE = "state_baseline"
    """Anticipation: World-state content + cinematography directives."""

    ANTICIPATED = "anticipated"
    """V2V: Prompt sourced from pre-computed textual anticipation JSONs."""


# ──────────────────────────────────────────────────────────────────────
# V2V Prompt Builder
# ──────────────────────────────────────────────────────────────────────


class V2VPromptBuilder:
    """Builds video-to-video continuation prompts with camera anticipation.

    The builder constructs prompts using a 6-layer golden stack:

    1. **Subject & action** — from metadata or generic
    2. **Environment** — dataset-specific
    3. **Motion & physics** — dataset-specific material descriptors
    4. **Camera** — follow & anticipate directives
    5. **Consistency** — temporal coherence constraints
    6. **Style** — rendering language

    All prompt text is loaded from YAML configs in
    ``configs/prompts/v2v/``.

    Parameters
    ----------
    prompt_config : dict, optional
        Runtime overrides for environments, physics, camera, etc.
        Merged on top of YAML defaults.
    """

    def __init__(self, prompt_config: Optional[Dict[str, Any]] = None):
        cfg = prompt_config or {}

        # Load YAML defaults for both styles
        baseline_cfg = get_v2v_prompt_config("baseline")
        detailed_cfg = get_v2v_prompt_config("baseline_detailed")

        # Layer 2: Environments — YAML defaults + runtime overrides
        self._environments = {
            **baseline_cfg.get("dataset_environments", {}),
            **cfg.get("dataset_environments", {}),
        }

        # Layer 3: Physics — YAML defaults + runtime overrides
        self._physics = {
            **baseline_cfg.get("dataset_physics", {}),
            **cfg.get("dataset_physics", {}),
        }

        # Layer 3: Motion template
        self._motion_template = baseline_cfg.get(
            "motion_template",
            "Smooth, natural object manipulation with realistic "
            "physical interactions, {physics}.",
        )

        # Layer 4: Camera anticipation
        self._camera = cfg.get(
            "camera_anticipation",
            baseline_cfg.get("camera_anticipation", ""),
        )
        self._camera_detailed = cfg.get(
            "camera_anticipation_detailed",
            detailed_cfg.get("camera_anticipation", ""),
        )

        # Layer 5: Consistency constraints
        self._consistency = cfg.get(
            "consistency_constraints",
            baseline_cfg.get("consistency_constraints", ""),
        )
        # If constraints come as a list from YAML, join them
        if isinstance(self._consistency, list):
            self._consistency = ". ".join(
                c.rstrip(".") for c in self._consistency
            ) + "."

        # Layer 6: Rendering style
        self._style = cfg.get(
            "rendering_style",
            baseline_cfg.get("rendering_style", ""),
        )
        self._style_detailed = cfg.get(
            "rendering_style_detailed",
            detailed_cfg.get("rendering_style", ""),
        )

        # Motion energy modifiers (baseline_detailed only)
        self._motion_energy = detailed_cfg.get("motion_energy", {})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        sample: Dict[str, Any],
        dataset_name: str,
        prompt_style: str = "baseline",
    ) -> str:
        """Build a V2V continuation prompt.

        Parameters
        ----------
        sample : dict
            A dataset sample from ``PNRSegmentDataset.__getitem__()``.
        dataset_name : str
            Dataset key (``"captaincook"``, ``"holoassist"``, ``"oops"``).
        prompt_style : str
            ``"baseline"`` or ``"baseline_detailed"``.

        Returns
        -------
        str
            The assembled prompt text.
        """
        # Old style names ("cinematic", ...) map to the renamed ones.
        style = PromptStyle(normalize_setting(prompt_style))

        if style == PromptStyle.BASELINE:
            return self._build_baseline(sample, dataset_name)
        elif style == PromptStyle.BASELINE_DETAILED:
            return self._build_baseline_detailed(sample, dataset_name)
        else:
            raise ValueError(
                f"V2VPromptBuilder does not support style {prompt_style!r}. "
                f"Use 'baseline' or 'baseline_detailed'."
            )

    # ------------------------------------------------------------------
    # Layer extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_subject_action(sample: Dict[str, Any]) -> str:
        """Layer 1: Extract subject & action from sample metadata."""
        meta = sample.get("metadata", {})

        # Try modified_description first (includes error modification)
        desc = meta.get("modified_description", "")
        if desc and desc.strip():
            # Clean up the prefix pattern like "Cut -Cut..." or "Pour-Pour..."
            text = desc.strip()
            # Remove action prefix duplication (e.g., "Cut -Cut the...")
            if " -" in text:
                text = text.split(" -", 1)[1].strip()
            elif text.count("-") == 1 and text.index("-") < 10:
                text = text.split("-", 1)[1].strip()
            return f"A person {text[0].lower()}{text[1:]}" if text else ""

        # Try step_description
        desc = meta.get("step_description", "")
        if desc and desc.strip():
            text = desc.strip()
            if " -" in text:
                text = text.split(" -", 1)[1].strip()
            elif text.count("-") == 1 and text.index("-") < 10:
                text = text.split("-", 1)[1].strip()
            return f"A person {text[0].lower()}{text[1:]}" if text else ""

        # No description available — generic but grounded
        return "A person performing a hands-on task"

    def _get_environment(self, dataset_name: str) -> str:
        """Layer 2: Get dataset-specific environment description."""
        return self._environments.get(dataset_name, "everyday environment")

    def _get_physics(self, dataset_name: str) -> str:
        """Layer 3: Get dataset-specific physics descriptors."""
        return self._physics.get(
            dataset_name,
            "realistic everyday physics and natural object interactions",
        )

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def _build_baseline(
        self,
        sample: Dict[str, Any],
        dataset_name: str,
    ) -> str:
        """Build a ``baseline`` style prompt."""
        # Layer 1: Subject & action
        subject_action = self._extract_subject_action(sample)

        # Layer 2: Environment
        environment = self._get_environment(dataset_name)

        # Layer 3: Motion & physics
        physics = self._get_physics(dataset_name)
        motion = self._motion_template.format(physics=physics)

        parts = [
            # Subject in environment
            f"{subject_action} in {environment}.",
            # Motion & physics
            motion,
            # Camera anticipation (Layer 4)
            self._camera,
            # Consistency constraints (Layer 5)
            self._consistency,
            # Rendering style (Layer 6)
            self._style,
        ]

        prompt = " ".join(parts)
        logger.debug("V2V baseline prompt (%s): %s", dataset_name, prompt)
        return prompt

    def _build_baseline_detailed(
        self,
        sample: Dict[str, Any],
        dataset_name: str,
    ) -> str:
        """Build a ``baseline_detailed`` style prompt.

        Adds lens language, enhanced material physics, and motion energy
        matching on top of the base baseline prompt.
        """
        subject_action = self._extract_subject_action(sample)
        environment = self._get_environment(dataset_name)
        physics = self._get_physics(dataset_name)
        motion = self._motion_template.format(physics=physics)

        # Estimate motion energy from segment duration
        pnr_ts = sample.get("pnr_frame_ts", 0)
        end_time = sample.get("end_time", 0)
        if end_time > 0:
            post_pnr_duration = end_time - pnr_ts
        else:
            post_pnr_duration = 3.0  # default guess

        if post_pnr_duration < 2.0:
            energy_modifier = self._motion_energy.get(
                "fast", "quick, dynamic action with purposeful movement",
            )
        elif post_pnr_duration > 5.0:
            energy_modifier = self._motion_energy.get(
                "slow", "steady, measured pacing with deliberate actions",
            )
        else:
            energy_modifier = self._motion_energy.get(
                "normal",
                "natural pacing with fluid transitions between actions",
            )

        parts = [
            # Subject in environment
            f"{subject_action} in {environment}.",
            # Motion energy & physics
            f"{energy_modifier}. {motion}",
            # Enhanced camera anticipation (Layer 4)
            self._camera_detailed,
            # Consistency constraints (Layer 5)
            self._consistency,
            # Enhanced rendering style (Layer 6)
            self._style_detailed,
        ]

        prompt = " ".join(parts)
        logger.debug(
            "V2V baseline_detailed prompt (%s): %s", dataset_name, prompt,
        )
        return prompt


# ──────────────────────────────────────────────────────────────────────
# Anticipation Prompt Helpers
# ──────────────────────────────────────────────────────────────────────
# Loaded from configs/prompts/v2v/anticipation/state_baseline.yaml.
# Exported here for backward compatibility with context_compressor.py.
# ──────────────────────────────────────────────────────────────────────


def _load_anticipation_constants():
    """Load anticipation prompt fragments from YAML (cached)."""
    cfg = get_anticipation_prompt_config()
    return (
        cfg.get("camera_suffix", ""),
        cfg.get("consistency_footer", ""),
        cfg.get("consistency_short", ""),
        cfg.get("subsequent_camera", ""),
    )


# Lazy-loaded on first access
_ant_cache: Optional[Tuple[str, str, str, str]] = None


def _get_ant():
    global _ant_cache
    if _ant_cache is None:
        _ant_cache = _load_anticipation_constants()
    return _ant_cache


# Public constants — backward-compatible thin wrappers
class _LazyStr:
    """Lazy string that loads from YAML on first use."""

    def __init__(self, index: int):
        self._index = index
        self._value: Optional[str] = None

    def __str__(self) -> str:
        if self._value is None:
            self._value = _get_ant()[self._index]
        return self._value

    def __repr__(self) -> str:
        return repr(str(self))

    def __add__(self, other):
        return str(self) + other

    def __radd__(self, other):
        return other + str(self)

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))


ANTICIPATION_CAMERA_SUFFIX = _LazyStr(0)
ANTICIPATION_CONSISTENCY_FOOTER = _LazyStr(1)
ANTICIPATION_CONSISTENCY_SHORT = _LazyStr(2)

# Negative prompt loaded directly from YAML
ANTICIPATION_NEGATIVE_PROMPT = None  # Sentinel, loaded on first import


def _get_anticipation_negative() -> str:
    """Load anticipation negative prompt from YAML."""
    return get_negative_prompt("anticipation")


class _LazyNegativeStr:
    """Lazy string for the anticipation negative prompt."""

    _value: Optional[str] = None

    def __str__(self) -> str:
        if self._value is None:
            self._value = _get_anticipation_negative()
        return self._value

    def __repr__(self) -> str:
        return repr(str(self))

    def __add__(self, other):
        return str(self) + other

    def __radd__(self, other):
        return other + str(self)

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))


ANTICIPATION_NEGATIVE_PROMPT = _LazyNegativeStr()
