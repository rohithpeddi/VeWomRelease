"""
L1 — Event anticipation at the **scene level**.

Plans over the whole scene: given the anticipated failure (detection essence) and
the perceived scene, what activity-level event unfolds next? Fills
``event_prediction``; cached as slot ``event`` for L2/L3 to condition on.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from anticipation.common.cache import ThinkingCache
from anticipation.forecast.pipeline.loop import LevelSpec


def _context(det_cache: ThinkingCache, cache: ThinkingCache, essence: Dict[str, Any]) -> str:
    """Build L1 planning context.

    Reads ``scene`` from the **detection** cache; L1 has no prior anticipation
    slots to condition on.
    """
    scene = det_cache.read_slot("scene", {}) or {}
    lines = [
        "## SCENE (scene-level planning)",
        json.dumps(scene, ensure_ascii=False) if scene else "(no scene perception)",
        "",
        "## ANTICIPATED FAILURE (from Early Detection)",
        f"will_fail: {essence.get('will_fail')}",
        f"mishap_type: {essence.get('mishap_type')}",
        f"anticipated_outcome: {essence.get('anticipated_outcome')}",
        f"violated_rules: {essence.get('violated_rules')}",
        f"consequence: {essence.get('consequence')}",
    ]
    return "\n".join(lines)


SPEC = LevelSpec(
    name="event",
    subobj_key="event_prediction",
    prompt_file="level1_event",
    label="event prediction",
    context_fn=_context,
)
