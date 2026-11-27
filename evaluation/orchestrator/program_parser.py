"""
program_parser.py — Parses LLM output into executable plans.

Converts the JSON program synthesised by the orchestrator LLM into
structured ``EvaluationPlan`` objects that the orchestrator can execute.
Includes schema validation for task IDs, skill names, and tool calls.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set

logger = logging.getLogger(__name__)

# Valid task IDs and skill names for validation
VALID_TASK_IDS: FrozenSet[str] = frozenset(
    [f"S{i}" for i in range(1, 17)] + ["D1"]
)

VALID_SKILL_NAMES: FrozenSet[str] = frozenset([
    "rcc8_consistency", "rcc8_transitive_closure", "topological_forecasting",
    "viewpoint_disambiguation", "depth_ordering", "solidity_violation",
    "size_constancy", "object_permanence", "spatiotemporal_continuity",
    "container_affordance", "allocentric_spatial", "tunnel_effect",
    "shell_game", "invisible_displacement", "support_relation",
    "efficiency", "material_consistency",
])

VALID_TOOL_NAMES: FrozenSet[str] = frozenset([
    "object_detector", "depth_estimator", "spatial_relation",
    "object_tracker", "pose_estimator", "motion_estimator",
    "contact_detector", "material_classifier", "scene_graph_builder",
    "segmentation", "geometry",
])


@dataclass
class ToolCall:
    """A single tool invocation planned by the orchestrator."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationPlan:
    """The complete execution plan synthesised by the orchestrator LLM.

    Attributes:
        task_id:     e.g. "S1", "D1"
        template_id: e.g. "T3"
        skill_name:  e.g. "rcc8_consistency"
        slot_values: extracted slot values from the question
        tool_calls:  ordered list of tool invocations
        raw_output:  the original LLM output (for debugging)
        validation_warnings: issues found during parsing
    """

    task_id: str = ""
    template_id: str = ""
    skill_name: str = ""
    slot_values: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[ToolCall] = field(default_factory=list)
    raw_output: str = ""
    validation_warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Whether the plan has all required fields and no critical errors."""
        return bool(self.task_id and self.skill_name)


def _extract_json(raw: str) -> str:
    """Extract JSON from LLM output, handling code fences and thinking tags."""
    text = raw

    # Strip thinking-mode tags
    if "<think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Extract JSON from markdown fences
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if json_match:
        text = json_match.group(1)
    else:
        # Try to find bare JSON object
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            text = json_match.group(0)

    text = text.strip()

    # Fix trailing commas (common LLM mistake)
    text = re.sub(r",\s*([}\]])", r"\1", text)

    return text


def _validate_plan(plan: EvaluationPlan) -> None:
    """Validate the plan fields and add warnings for issues."""
    if plan.task_id and plan.task_id not in VALID_TASK_IDS:
        plan.validation_warnings.append(
            f"Unknown task_id '{plan.task_id}'. Valid: {sorted(VALID_TASK_IDS)}"
        )

    if plan.skill_name and plan.skill_name not in VALID_SKILL_NAMES:
        plan.validation_warnings.append(
            f"Unknown skill_name '{plan.skill_name}'. Valid: {sorted(VALID_SKILL_NAMES)}"
        )

    for tc in plan.tool_calls:
        if tc.name not in VALID_TOOL_NAMES:
            plan.validation_warnings.append(
                f"Unknown tool '{tc.name}' in plan. Valid: {sorted(VALID_TOOL_NAMES)}"
            )

    if not plan.task_id:
        plan.validation_warnings.append("Missing task_id in plan.")

    if not plan.skill_name:
        plan.validation_warnings.append("Missing skill_name in plan.")

    if not plan.tool_calls:
        plan.validation_warnings.append("No tool_calls in plan.")

    for warning in plan.validation_warnings:
        logger.warning("Plan validation: %s", warning)


def parse_qwen_output(raw: str) -> EvaluationPlan:
    """Parse the LLM's JSON output into an EvaluationPlan.

    Handles common variations:
    - JSON wrapped in markdown code fences
    - JSON with trailing commas
    - Thinking-mode output with <think>...</think> tags

    Validates all fields against known task IDs, skill names, and
    tool names, logging warnings for unknowns.
    """
    plan = EvaluationPlan(raw_output=raw)

    text = _extract_json(raw)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        logger.warning("Failed to parse Qwen output as JSON: %s", e)
        logger.debug("Raw output: %s", raw[:500])
        plan.validation_warnings.append(f"JSON parse error: {e}")
        return plan

    if not isinstance(data, dict):
        plan.validation_warnings.append(
            f"Expected JSON object, got {type(data).__name__}"
        )
        return plan

    plan.task_id = str(data.get("task_id", ""))
    plan.template_id = str(data.get("template_id", ""))
    plan.skill_name = str(data.get("skill_name", ""))
    plan.slot_values = data.get("slot_values", {})

    if not isinstance(plan.slot_values, dict):
        plan.validation_warnings.append("slot_values is not a dict, resetting.")
        plan.slot_values = {}

    raw_calls = data.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        plan.validation_warnings.append("tool_calls is not a list, ignoring.")
        raw_calls = []

    for tc in raw_calls:
        if isinstance(tc, dict) and "name" in tc:
            plan.tool_calls.append(
                ToolCall(
                    name=str(tc["name"]),
                    params=tc.get("params", {}) if isinstance(tc.get("params"), dict) else {},
                )
            )

    # Validate
    _validate_plan(plan)

    logger.info(
        "Parsed plan: task=%s skill=%s tools=%s warnings=%d",
        plan.task_id, plan.skill_name,
        [tc.name for tc in plan.tool_calls],
        len(plan.validation_warnings),
    )

    return plan
