"""
Stage 2 — P2C-CoT mishap detection (Early Detection pipeline).

Takes the stage-1 scene description + physics rules and the pre-PNR frames, then
reasons step-by-step (global → local → rule-check → consequence) about whether a
failure is imminent.  Model-agnostic; prompt from
``configs/prompts/detection/stage2_detection.yaml``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from anticipation.common import prompts as P
from anticipation.common.vlm_runner import VLMRunner

logger = logging.getLogger(__name__)


def _format_rules(rules: List[Dict[str, Any]]) -> str:
    lines = []
    for r in rules:
        lines.append(f"{r.get('rule_id', '?')}: {r.get('description', '')}")
        lines.append(f"    Observable cue: {r.get('observable_cue', '')}")
        lines.append(f"    If violated: {r.get('violation_consequence', '')}")
        lines.append("")
    return "\n".join(lines)


def run_stage2(
    runner: VLMRunner,
    frames: List[Any],
    stage1_data: Dict[str, Any],
    prior_context: str = "",
) -> Dict[str, Any]:
    """Run P2C-CoT anticipation; returns the parsed prediction dict.

    Keys include ``reasoning``, ``status``, ``confidence``,
    ``is_failure_anticipated``, ``violated_rules``, ``mishap_type``,
    ``anticipated_outcome``.  On a JSON parse failure the returned dict
    carries ``parse_error: True`` — the orchestrator must check it.

    Parameters
    ----------
    prior_context : str
        Summarized context from earlier video batches (long-video support).
    """
    scene = stage1_data.get("scene_description", {})
    rules = stage1_data.get("physics_rules", [])
    if not rules:
        logger.warning("Stage 2: no physics rules from stage 1.")
        return {"status": "Insufficient", "confidence": 0.0,
                "is_failure_anticipated": None, "reasoning": {},
                "note": "no physics rules"}

    equipment = scene.get("equipment", "unknown")
    if isinstance(equipment, list):
        equipment = ", ".join(str(e) for e in equipment)

    prompt = P.render(
        P.detection_prompt("stage2_detection", "p2c_cot"),
        environment=scene.get("environment", "unknown"),
        actor_description=scene.get("actor_description", "unknown"),
        intended_action=scene.get("intended_action", "unknown"),
        equipment=equipment,
        rules_text=_format_rules(rules),
    )
    if prior_context:
        prompt = f"{prior_context}\n\n{prompt}"
    result = runner.query_json(prompt, frames)
    logger.info(
        "Stage 2: status=%s conf=%s failure=%s",
        result.get("status"), result.get("confidence"),
        result.get("is_failure_anticipated"),
    )
    return result
