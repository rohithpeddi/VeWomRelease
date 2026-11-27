"""
prompt_templates.py — System prompts and few-shot examples for the orchestrator LLM.

The orchestrator uses these templates to instruct the LLM to:
1. Classify the incoming question to a task/template
2. Extract slot values (object names, relations, etc.)
3. Plan which tools to invoke
4. Route to the correct skill
"""

from __future__ import annotations
import json

# ──────────────────────────────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an evaluation orchestrator for a video physical reasoning benchmark.

Given a question about a video, you must:
1. Identify which TASK and TEMPLATE the question belongs to
2. Extract all slot values (object names, relations, timestamps, etc.)
3. Determine which TOOLS need to be called to gather evidence
4. Specify the SKILL to invoke for final logical validation

## Available Tools
{tool_manifest}

## Available Skills
{skill_manifest}

## Response Format
You MUST respond with a single JSON object (no markdown fences):
{{
  "task_id": "<task ID, e.g. S1, S12, D1>",
  "template_id": "<template, e.g. T3>",
  "skill_name": "<skill name from the list above>",
  "slot_values": {{
    "<slot_name>": "<extracted value>",
    ...
  }},
  "tool_calls": [
    {{"name": "<tool name>", "params": {{...}}}},
    ...
  ]
}}

Be precise with slot extraction. Object names should match what would
appear in the video. Relations should use RCC-8 codes when applicable.
"""

# ──────────────────────────────────────────────────────────────────────
# Few-shot examples
# ──────────────────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = [
    {
        "question": (
            "Based on the video, consider the following statements: "
            "A. The cup is inside the box, B. The box is disconnected "
            "from the table, C. The cup is touching the table. "
            "Which statement must be false?"
        ),
        "expected_output": {
            "task_id": "S1",
            "template_id": "T1",
            "skill_name": "rcc8_consistency",
            "slot_values": {
                "statements": [
                    {"label": "A", "subject": "cup", "object": "box", "relation": "NTPP"},
                    {"label": "B", "subject": "box", "object": "table", "relation": "DC"},
                    {"label": "C", "subject": "cup", "object": "table", "relation": "EC"},
                ],
            },
            "tool_calls": [
                {"name": "object_detector", "params": {"target_objects": ["cup", "box", "table"]}},
                {"name": "spatial_relation", "params": {"pairs": [["cup", "box"], ["box", "table"], ["cup", "table"]]}},
            ],
        },
    },
    {
        "question": (
            "The ball is inside the cup. The cup is inside the box. "
            "The box is inside the bag. What is the spatial relation "
            "between the ball and the bag?"
        ),
        "expected_output": {
            "task_id": "S2",
            "template_id": "T1",
            "skill_name": "rcc8_transitive_closure",
            "slot_values": {
                "chain": [
                    {"subject": "ball", "object": "cup", "relation": "NTPP"},
                    {"subject": "cup", "object": "box", "relation": "NTPP"},
                    {"subject": "box", "object": "bag", "relation": "NTPP"},
                ],
                "query_subject": "ball",
                "query_object": "bag",
            },
            "tool_calls": [
                {"name": "object_detector", "params": {"target_objects": ["ball", "cup", "box", "bag"]}},
                {"name": "spatial_relation", "params": {"pairs": [["ball", "cup"], ["cup", "box"], ["box", "bag"]]}},
            ],
        },
    },
    {
        "question": (
            "Object A moves completely behind Object B and is no "
            "longer visible. Does Object A still exist in the scene?"
        ),
        "expected_output": {
            "task_id": "S8",
            "template_id": "T1",
            "skill_name": "object_permanence",
            "slot_values": {
                "object": "Object A",
                "occluder": "Object B",
            },
            "tool_calls": [
                {"name": "object_detector", "params": {"target_objects": ["Object A", "Object B"]}},
                {"name": "object_tracker", "params": {"target_objects": ["Object A", "Object B"]}},
            ],
        },
    },
    {
        "question": (
            "Can the toy fit completely inside the box?"
        ),
        "expected_output": {
            "task_id": "S10",
            "template_id": "T1",
            "skill_name": "container_affordance",
            "slot_values": {
                "object": "toy",
                "container": "box",
            },
            "tool_calls": [
                {"name": "object_detector", "params": {"target_objects": ["toy", "box"]}},
                {"name": "segmentation", "params": {"target_objects": ["toy", "box"]}},
                {"name": "geometry", "params": {"operation": "fit_check", "inputs": {}}},
            ],
        },
    },
]


def build_system_prompt(tool_manifest: str, skill_manifest: str) -> str:
    """Build the full system prompt with injected manifests."""
    return SYSTEM_PROMPT.format(
        tool_manifest=tool_manifest,
        skill_manifest=skill_manifest,
    )


def format_few_shot_examples() -> str:
    """Format few-shot examples as a string for the prompt."""

    lines = ["## Few-Shot Examples\n"]
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        lines.append(f"### Example {i}")
        lines.append(f"**Question:** {ex['question']}")
        lines.append(f"**Output:**\n```json\n{json.dumps(ex['expected_output'], indent=2)}\n```\n")
    return "\n".join(lines)
