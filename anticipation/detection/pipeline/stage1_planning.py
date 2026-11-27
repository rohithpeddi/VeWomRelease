"""
Stage 1 — Scene-aware planning (model_tools pipeline).

Perceives the scene from pre-PNR frames and generates observable physics rules
that must hold for the activity to succeed.  Model-agnostic (any VLM via
:class:`anticipation.vlm_runner.VLMRunner`); prompts come from
``configs/prompts/anticipation/staged/stage1_planning.yaml``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from anticipation.common import prompts as P
from anticipation.common.vlm_runner import (
    VLMRunner, coerce_json_dict, parse_json_from_response,
)

logger = logging.getLogger(__name__)


def _format_rules_for_heuristic(rules: List[Dict[str, Any]]) -> str:
    lines = []
    for r in rules:
        lines.append(f"- {r.get('rule_id', '?')}: {r.get('description', '')}")
        lines.append(f"  Cue: {r.get('observable_cue', '')}")
    return "\n".join(lines)


def run_stage1(
    runner: VLMRunner,
    frames: List[Any],
    video_id: str,
    prior_context: str = "",
) -> Dict[str, Any]:
    """Run scene perception + physics-rule generation.

    Parameters
    ----------
    frames : list of PIL.Image
        Pre-sampled frames (early-context + pre-PNR).  Sampling is owned by the
        caller (``anticipation.frames``) so all stages share one sampler.
    prior_context : str
        Summarized context from earlier video batches (long-video support).
        Prepended to image-bearing prompts so the VLM has full video awareness.
    """
    # 1a — scene perception (image query)
    scene_prompt = P.detection_prompt("stage1_planning", "scene_perception")
    if prior_context:
        scene_prompt = f"{prior_context}\n\n{scene_prompt}"
    scene = coerce_json_dict(parse_json_from_response(runner.query(scene_prompt, frames)))

    # 1b — physics rules (text-only query conditioned on the scene)
    rules_prompt = P.render(
        P.detection_prompt("stage1_planning", "physics_rules"),
        intended_action=scene.get("intended_action", "unknown activity"),
        environment=scene.get("environment", "unknown"),
        equipment=json.dumps(scene.get("equipment", [])),
    )
    rules_obj = runner.query_json(rules_prompt)
    physics_rules = rules_obj.get("physics_rules", [])

    # 1c — concise heuristic prompt (optional; aids stage 2)
    heuristic = ""
    if physics_rules:
        heuristic = runner.query_text(P.render(
            P.detection_prompt("stage1_planning", "heuristic"),
            activity=rules_obj.get("activity", scene.get("intended_action", "unknown")),
            rules_text=_format_rules_for_heuristic(physics_rules),
        )).strip()

    return {
        "video_id": video_id,
        "scene_description": scene,
        "physics_rules": physics_rules,
        "heuristic_prompt": heuristic,
    }
