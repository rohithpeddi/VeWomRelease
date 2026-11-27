"""
L3 — Scene-graph anticipation at the **relational level**.

Plans over relations: the future grounded graph **and which relations change**
because of the event (edges added / removed / re-predicated). This is where
relational knowledge enters — L3 conditions on the L1 event + L2 interaction and
the current object/node set, predicting the relational delta the event implies.
Fills ``scene_graph_anticipation``; cached as slot ``scene_graph``.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from anticipation.common.cache import ThinkingCache
from anticipation.common.schema.global_schema import compact_interaction_view
from anticipation.forecast.pipeline.loop import LevelSpec

#: Tuple lists a compact interaction view may carry (see
#: ``compact_interaction_view``); the plain ``interactions`` key covers the
#: non-temporal shape.
_VIEW_TUPLE_KEYS = ("interactions", "interactions_at_start",
                    "interactions_at_end", "distinct_interactions")


def _node_hints(scene: Dict[str, Any], interaction_view: Dict[str, Any]) -> list:
    """Seed object labels from the scene + the L2 interaction tuples.

    Reads every tuple the compact L2 view carries (start/end frames + the
    distinct set — primary + concurrent / unintended ones such as a spilling
    substance) so all of their objects become candidate nodes.
    """
    hints = []
    for key in ("objects", "equipment", "items"):
        v = scene.get(key)
        if isinstance(v, list):
            hints.extend(str(x) for x in v)
    for list_key in _VIEW_TUPLE_KEYS:
        tuples = interaction_view.get(list_key)
        for tup in (tuples if isinstance(tuples, list) else []):
            if not isinstance(tup, dict):
                continue
            for key in ("primary_object", "tool_object", "destination"):
                v = tup.get(key)
                if isinstance(v, str) and v.strip():
                    hints.append(v.strip())
    return list(dict.fromkeys(hints))  # dedupe, keep order


def _context(det_cache: ThinkingCache, cache: ThinkingCache, essence: Dict[str, Any]) -> str:
    """Build L3 planning context.

    Reads ``scene`` from the **detection** cache; reads ``event`` and
    ``interaction`` from the **anticipation** cache (written by L1/L2).
    The L2 result is embedded as its COMPACT view — the full temporal result
    carries every rollout frame and alone can overflow the context window.
    """
    scene = det_cache.read_slot("scene", {}) or {}
    event = cache.read_slot("event", {}) or {}
    interaction = compact_interaction_view(cache.read_slot("interaction", {}) or {})
    lines = [
        "## PREDICTED EVENT (L1) + INTERACTION TRAJECTORY (L2, compact)",
        f"event: {json.dumps(event, ensure_ascii=False)}",
        f"interaction: {json.dumps(interaction, ensure_ascii=False)}",
        "",
        "## CANDIDATE NODES (relational planning)",
        json.dumps(_node_hints(scene, interaction), ensure_ascii=False),
        "",
        "## ANTICIPATED FAILURE",
        f"mishap_type: {essence.get('mishap_type')}; "
        f"outcome: {essence.get('anticipated_outcome')}",
    ]
    return "\n".join(lines)


SPEC = LevelSpec(
    name="scene_graph",
    subobj_key="scene_graph_anticipation",
    prompt_file="level3_scenegraph",
    label="scene graph",
    context_fn=_context,
)
