"""
Cosmos3 Structured JSON Prompts.

NVIDIA trains/evaluates Cosmos3 with a structured JSON caption (the
"prompt upsampling" format) and recommends it for best quality; plain
text is valid but off the quality baseline. This module wraps the
repo's conditioning-axis text into that schema WITHOUT an LLM
upsampler: the conditioning text is the experimental variable and must
pass through verbatim, so it is placed into the schema's free-text
fields (``context`` / ``temporal_caption``) and the structured
prediction events the anticipation pipeline already produces are
mapped onto the schema's timestamped ``actions`` list. The wrapping is
a FIXED transform applied identically to every conditioning arm, so
cross-arm comparability is preserved.

Schema source: assets/example_*_prompt.json shipped inside the
nvidia/Cosmos3-Super weights repo (all top-level keys reproduced here;
empty strings/lists are schema-legitimate — the official examples use
them for unknown fields).

The default negative prompt is the official
``assets/negative_prompt.json`` from the weights dir, passed as a JSON
string exactly like the official examples.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_EMPTY_LIGHTING = {
    "conditions": "", "direction": "", "shadows": "",
    "illumination_effect": "",
}
_EMPTY_AESTHETICS = {
    "composition": "", "color_scheme": "", "mood_atmosphere": "",
    "patterns": "",
}

# Egocentric defaults matching the benchmark datasets (CaptainCook /
# HoloAssist / Oops-style footage).
_DEFAULT_CINEMATOGRAPHY = {
    "camera_motion": "Handheld egocentric viewpoint following the "
                     "camera wearer's head and hand movements",
    "framing": "First-person view centered on the ongoing activity",
    "camera_angle": "Eye-level, first-person perspective",
    "depth_of_field": "",
    "focus": "On the hands and manipulated objects",
    "lens_focal_length": "",
}


def _aspect_ratio_label(width: int, height: int) -> str:
    """Nearest aspect-ratio label in the official comma format
    (the example assets use ``"16,9"``, not ``"16:9"``)."""
    if height <= 0:
        return ""
    ratio = width / height
    known = {"16,9": 16 / 9, "9,16": 9 / 16, "4,3": 4 / 3,
             "3,4": 3 / 4, "1,1": 1.0, "21,9": 21 / 9}
    label = min(known, key=lambda k: abs(known[k] - ratio))
    return label


def _mmss(seconds: float) -> str:
    """``m:ss`` timestamp in the official format (``0:00``, ``0:03``)."""
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def events_to_actions(
    intent_events: Optional[List[Dict[str, Any]]],
    duration_s: float,
) -> List[Dict[str, str]]:
    """Map anticipation intent events onto the schema's actions list.

    ``intent_events`` entries are ``{"phrase": str, "start": float,
    "end": float}`` with start/end as FRACTIONS of the generated span.
    Time ranges use the official ``m:ss-m:ss`` format
    (``"0:00-0:03"`` in the example assets).
    """
    actions: List[Dict[str, str]] = []
    for ev in intent_events or []:
        phrase = str(ev.get("phrase", "")).strip()
        if not phrase:
            continue
        try:
            t0 = float(ev.get("start", 0.0)) * duration_s
            t1 = float(ev.get("end", 1.0)) * duration_s
            time_label = f"{_mmss(t0)}-{_mmss(t1)}"
        except (TypeError, ValueError):
            time_label = ""
        actions.append({"time": time_label, "description": phrase})
    return actions


def build_json_prompt(
    text: str,
    *,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    intent_events: Optional[List[Dict[str, Any]]] = None,
    style_medium: str = "Live-action video",
    artistic_style: str = "Realistic egocentric activity footage",
) -> str:
    """Wrap conditioning text into the Cosmos3 structured JSON prompt.

    Returns the ``json.dumps`` string the pipeline expects. The
    conditioning ``text`` goes verbatim into ``context`` and
    ``temporal_caption``; run metadata fills the resolution/duration/
    fps fields (the same facts the pipeline's plain-text tokenizer
    would append as metadata sentences).
    """
    prompt: Dict[str, Any] = {
        "subjects": [],
        "background_setting": "",
        "lighting": dict(_EMPTY_LIGHTING),
        "aesthetics": dict(_EMPTY_AESTHETICS),
        "cinematography": dict(_DEFAULT_CINEMATOGRAPHY),
        "style_medium": style_medium,
        "artistic_style": artistic_style,
        "context": text,
        "actions": events_to_actions(intent_events, duration_s),
        "text_and_signage_elements": [],
        "segments": [],
        "transitions": [],
        "temporal_caption": text,
        "audio_description": "",
        # Official metadata formats (verified against the example
        # assets): resolution is a {"W", "H"} object, aspect ratio is
        # comma-form, duration is compact ("7s"), fps is numeric.
        "resolution": {"W": int(width), "H": int(height)},
        "aspect_ratio": _aspect_ratio_label(width, height),
        "duration": f"{max(1, int(round(duration_s)))}s",
        "fps": int(round(fps)),
    }
    return json.dumps(prompt)


def load_model_yaml_defaults() -> Dict[str, Any]:
    """inference.default_params from configs/all_models/cosmos3_super.yaml.

    Shared by the native wrapper and the vLLM backend so both read the
    same experiment knobs (prompt_format, condition_latent_indexes).
    Guarded: returns {} on any failure.
    """
    try:
        import yaml
        path = (
            Path(__file__).resolve().parents[2] / "configs"
            / "all_models" / "cosmos3_super.yaml"
        )
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        return dict(
            cfg.get("inference", {}).get("default_params", {}) or {}
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Cosmos3: could not read cosmos3_super.yaml defaults (%s).", e,
        )
        return {}


def load_default_negative(model_dir: str) -> Optional[str]:
    """Load the official negative prompt JSON from the weights dir.

    Returns the ``json.dumps`` string, or None when the asset is
    missing (caller falls back to its plain-text default). Cached per
    model_dir.
    """
    return _load_negative_cached(str(model_dir))


_NEG_CACHE: Dict[str, Optional[str]] = {}


def _load_negative_cached(model_dir: str) -> Optional[str]:
    if model_dir in _NEG_CACHE:
        return _NEG_CACHE[model_dir]
    result = None
    # negative_prompt_i2v.json is what the official I2V/V2V examples
    # use; fall back to the generic one.
    for name in ("negative_prompt_i2v.json", "negative_prompt.json"):
        path = Path(model_dir) / "assets" / name
        if path.exists():
            try:
                result = json.dumps(json.loads(path.read_text()))
                logger.info("Cosmos3: default negative prompt loaded "
                            "from %s", path)
                break
            except (OSError, json.JSONDecodeError) as e:
                logger.warning("Cosmos3: failed to read %s: %s", path, e)
    if result is None:
        logger.warning(
            "Cosmos3: no negative-prompt asset found under %s/assets — "
            "falling back to the repo's plain-text negative prompt.",
            model_dir,
        )
    _NEG_CACHE[model_dir] = result
    return result
