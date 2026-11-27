"""
Stage 3 — Agentic reflection (model_tools pipeline).

When stage 2 is uncertain, the model selects 1-2 precomputed perception tools,
reads their summarized outputs around the PNR, and re-reasons to a final
prediction.  Model-agnostic; prompts from
``configs/prompts/anticipation/staged/stage3_reflection.yaml``.

Tool I/O (cache resolution + summarization) is delegated to
:mod:`anticipation.tools_io`, so no paths are hardcoded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from anticipation.common import prompts as P
from anticipation.common import tools_io
from anticipation.common.vlm_runner import VLMRunner

logger = logging.getLogger(__name__)


def run_stage3(
    runner: VLMRunner,
    stage2_data: Dict[str, Any],
    tool_dir: Optional[Path],
    target_frames: List[int],
    tool_scope: str = "all",
    tool_data_max_chars: int = 6000,
) -> Dict[str, Any]:
    """Run the tool-selection + reflection loop.

    ``tool_scope`` controls the evidence breadth:

    * ``"all"`` (default) — every tool in :data:`tools_io.ALL_TOOLS` is
      summarized and fed to reflection; the tool-selection VLM call is
      skipped entirely (one query saved, full evidence).
    * ``"selected"`` — legacy behaviour: the model picks 1-2 tools first.

    Missing tools are reported as errors in the tool results so the model can
    reason about unavailable evidence.

    Returns ``{tool_selection, tool_results, final_prediction, tools_used}``.
    """
    reasoning_str = json.dumps(stage2_data.get("reasoning", {}), indent=2)
    guide = P.tool_guide()

    # 1 — determine which tools to read
    if tool_scope == "all":
        requested: List[str] = list(tools_io.ALL_TOOLS)
        sel: Dict[str, Any] = {
            "analysis_of_uncertainty":
                "(tool_scope=all: every available tool is provided)",
            "selected_tools": requested,
        }
    else:
        sel = runner.query_json(P.render(
            P.detection_prompt("stage3_reflection", "tool_selection"),
            reasoning=reasoning_str,
            tool_guide=guide,
        ))
        requested = sel.get("selected_tools", []) or []
        if not requested:
            logger.info("Stage 3: no tools selected.")
            return {"tool_selection": sel, "tool_results": {},
                    "final_prediction": None, "tools_used": []}

    # 2 — read + summarize the tools' precomputed outputs
    if tool_dir is None:
        tool_results: Dict[str, Any] = {t: "Error: tool cache not found." for t in requested}
    else:
        tool_results = tools_io.summarize_tools_for_frames(
            tool_dir, requested, target_frames,
        )

    # 3 — re-reason with the concrete tool evidence, distilled to the
    # decision-relevant facts and size-bounded (oversized evidence degrades
    # JSON-format compliance of small VLMs)
    compact = tools_io.compact_evidence(
        tools_io.distill_evidence(tool_results), tool_data_max_chars,
    )
    final = runner.query_json(P.render(
        P.detection_prompt("stage3_reflection", "reflection_cot"),
        reasoning=reasoning_str,
        tool_data=json.dumps(tools_io.evidence_for_prompt(compact),
                             indent=2, default=str),
        tool_guide=guide,
    ))
    return {
        "tool_selection": sel,
        "tool_results": tool_results,
        "final_prediction": final,
        "tools_used": requested,
    }
