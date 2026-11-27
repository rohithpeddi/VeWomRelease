"""
L2 — Interaction anticipation at the **object level**.

Plans over objects: which object is the locus of change, via what verb / tool /
destination, to what final state? Conditions on the L1 event and the object
inventory. Fills ``interaction_anticipation``; cached as slot ``interaction``.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from anticipation.common.cache import ThinkingCache
from anticipation.common.schema.event_taxonomy import STATE_CHANGE_TYPES, VERB_TAXONOMY
from anticipation.forecast.pipeline.loop import LevelSpec


def _object_inventory(scene: Dict[str, Any]) -> Any:
    """Best-effort object list from the cached scene perception."""
    for key in ("objects", "equipment", "items"):
        if scene.get(key):
            return scene[key]
    return scene.get("actor_description", "")


def _context(det_cache: ThinkingCache, cache: ThinkingCache, essence: Dict[str, Any]) -> str:
    """Build L2 planning context.

    Reads ``scene`` from the **detection** cache; reads ``event`` from the
    **anticipation** cache (written by L1).
    """
    scene = det_cache.read_slot("scene", {}) or {}
    event = cache.read_slot("event", {}) or {}
    lines = [
        "## PREDICTED EVENT (from L1, scene-level)",
        json.dumps(event, ensure_ascii=False) if event else "(no event predicted)",
        "",
        "## OBJECT INVENTORY (object-level planning)",
        json.dumps(_object_inventory(scene), ensure_ascii=False),
        "",
        "## ANTICIPATED FAILURE",
        f"mishap_type: {essence.get('mishap_type')}; "
        f"outcome: {essence.get('anticipated_outcome')}",
        "",
        "## CLOSED VOCABULARIES (prefer these)",
        f"verbs: {', '.join(VERB_TAXONOMY[:40])} …",
        f"state_change_type: {', '.join(STATE_CHANGE_TYPES)}",
    ]
    return "\n".join(lines)


SPEC = LevelSpec(
    name="interaction",
    subobj_key="interaction_anticipation",
    prompt_file="level2_interaction",
    label="interaction (action + object state change)",
    context_fn=_context,
)
