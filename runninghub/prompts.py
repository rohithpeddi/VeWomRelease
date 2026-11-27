"""
Per-dataset prompt + negative_prompt for the Wan-2.7 video-extend pipeline.

The two prompt strings are pre-assembled from the baseline 6-layer golden
stack used by models/prompt_builder.py:

    Layer 1  -- Subject & action          (generic per dataset; we don't
                                           have per-clip step descriptions
                                           in the RH runner)
    Layer 2  -- Environment               (dataset_environments)
    Layer 3  -- Motion & physics          (motion_template + dataset_physics)
    Layer 4  -- Camera anticipation       (camera_anticipation)
    Layer 5  -- Consistency constraints   (consistency_constraints, joined)
    Layer 6  -- Rendering style           (rendering_style)

Source YAML: configs/prompts/v2v/baseline.yaml.

The negative prompt is the more aggressive "anticipation" variant from
configs/prompts/negative/anticipation.yaml -- it additionally suppresses
scene change, identity shift, jittery camera, and unrealistic physics,
which are the failure modes most likely to hurt forward extensions.

Both negatives respect Wan-2.7's 500-character cap on `negativePrompt`.
"""

from pathlib import Path
from typing import Optional, Tuple


# --------------------------------------------------------------------------- #
# Layer-by-layer building blocks (matches baseline.yaml verbatim where
# applicable; cleaned up whitespace and joined the consistency list with ". ")
# --------------------------------------------------------------------------- #

_CAMERA = (
    "Follow the established camera movement and anticipate where the "
    "camera would naturally move next based on the ongoing action. "
    "If the camera has been tracking the subject's activity, continue "
    "following the primary interaction point. Maintain the same focal "
    "distance and perspective."
)

_CONSISTENCY = (
    "Preserve temporal consistency with stable frame-to-frame geometry. "
    "Maintain character identity, body proportions, and clothing. "
    "Coherent lighting and shadows across all frames. "
    "Anatomically consistent body proportions throughout."
)

_STYLE = (
    "Documentary realism, natural lighting, practical textures, "
    "consistent color grading across frames."
)


def _assemble(subject_action: str, environment: str, physics: str) -> str:
    """Compose all six layers into a single prompt string."""
    motion = (
        "Smooth, natural object manipulation with realistic physical "
        f"interactions, {physics}."
    )
    return " ".join([
        f"{subject_action} in {environment}.",  # Layers 1 + 2
        motion,                                  # Layer 3
        _CAMERA,                                 # Layer 4
        _CONSISTENCY,                            # Layer 5
        _STYLE,                                  # Layer 6
    ])


# --------------------------------------------------------------------------- #
# Enriched prompts (anticipation/detection conditioning)
# --------------------------------------------------------------------------- #
# The compile step (scripts/compile_closed_prompts.py) turns the anticipation
# benchmark's per-segment predictions into a semantic "core" sentence
# describing the anticipated continuation (or detected mishap). enrich_prompt
# wraps that core with the SAME baseline scaffolding the static prompts use
# (Layers 4-6: camera anticipation + consistency + style) plus an optional
# per-dataset environment framing, so that across the static / detection /
# anticipation settings ONLY the semantic content differs — a fair ablation.

#: Layers 4-6 as a reusable suffix, identical to what _assemble appends.
BASELINE_TAIL = " ".join([_CAMERA, _CONSISTENCY, _STYLE])

#: Per-dataset environment framing (Layer 2), reused to give the detection
#: mishap clause — which carries no scene description — a place to happen.
DATASET_ENVIRONMENT = {
    "captaincook": (
        "an indoor kitchen workspace with countertops, cooking utensils, "
        "and a food preparation area"
    ),
    "oops": "an everyday environment",
}


def enrich_prompt(core_text: str, dataset: Optional[str] = None,
                  include_environment: bool = True) -> str:
    """Wrap a compiled anticipation/detection ``core_text`` for the API.

    Produces ``[scene framing] <core> <BASELINE_TAIL>`` so the anticipated
    content leads (budget-critical text first) while the camera/consistency/
    style constraints are preserved verbatim from the static stack.
    """
    parts = []
    env = DATASET_ENVIRONMENT.get(dataset or "")
    if include_environment and env:
        parts.append(f"The scene is {env}.")
    parts.append(core_text.strip())
    parts.append(BASELINE_TAIL)
    return " ".join(p for p in parts if p and p.strip())


# --------------------------------------------------------------------------- #
# Per-dataset prompts
# --------------------------------------------------------------------------- #

CAPTAINCOOK_PROMPT = _assemble(
    subject_action="A person performing a hands-on cooking task",
    environment=(
        "an indoor kitchen workspace with countertops, cooking utensils, "
        "and a food preparation area"
    ),
    physics=(
        "realistic food and cooking material physics, "
        "liquid and steam behavior"
    ),
)

OOPS_PROMPT = _assemble(
    subject_action="A person performing an everyday activity",
    environment="an everyday environment",
    physics="realistic everyday physics and natural object interactions",
)


# --------------------------------------------------------------------------- #
# Shared negative prompt -- from configs/prompts/negative/anticipation.yaml.
# 410 chars, comfortably under Wan-2.7's 500-char limit.
# --------------------------------------------------------------------------- #

NEGATIVE_PROMPT_ANTICIPATION = (
    "blurry, out of focus, flickering, distorted proportions, "
    "sudden scene change, different person, different environment, "
    "jittery camera, temporal inconsistency, deformed hands, extra hands, "
    "disembodied hands, floating hands, multiple hands, extra fingers, "
    "fused fingers, missing fingers, bad anatomy, extra limbs, "
    "unrealistic physics, floating objects, warped geometry, "
    "sudden lighting change, identity shift"
)


# --------------------------------------------------------------------------- #
# Public registry
# --------------------------------------------------------------------------- #

PROMPTS = {
    "captaincook": {
        "prompt":          CAPTAINCOOK_PROMPT,
        "negative_prompt": NEGATIVE_PROMPT_ANTICIPATION,
    },
    "oops": {
        "prompt":          OOPS_PROMPT,
        "negative_prompt": NEGATIVE_PROMPT_ANTICIPATION,
    },
}

# Used when the dataset can't be detected -- conservative neutral fallback.
DEFAULT_PROMPT = _assemble(
    subject_action="A person performing an everyday activity",
    environment="a real-world setting",
    physics="realistic physics and natural object interactions",
)


# --------------------------------------------------------------------------- #
# Dataset detection from a clip path
# --------------------------------------------------------------------------- #

def detect_dataset(clip: Path) -> Optional[str]:
    """
    Infer the dataset key for a clip from its parent folder name or its
    filename prefix. Returns the key (matches PROMPTS) or None when no rule
    matches.

    Recognised conventions:
        parent folder 'CaptainCook' (case-insensitive) OR filename
        starting 'ood_captaincook_'  ->  "captaincook"
        parent folder 'OOPS'         OR filename starting 'ood_oops_'
                                     ->  "oops"
    """
    parent = clip.parent.name.lower()
    name = clip.name.lower()
    if parent == "captaincook" or name.startswith("ood_captaincook_"):
        return "captaincook"
    if parent == "oops" or name.startswith("ood_oops_"):
        return "oops"
    return None


def get_prompts(clip: Path) -> Tuple[str, str, Optional[str]]:
    """
    Return (prompt, negative_prompt, dataset_key) for a clip. Falls back to
    DEFAULT_PROMPT + NEGATIVE_PROMPT_ANTICIPATION with dataset_key=None when
    detection fails.
    """
    ds = detect_dataset(clip)
    if ds and ds in PROMPTS:
        return PROMPTS[ds]["prompt"], PROMPTS[ds]["negative_prompt"], ds
    return DEFAULT_PROMPT, NEGATIVE_PROMPT_ANTICIPATION, None
