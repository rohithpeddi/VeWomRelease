"""
SceneGraphBuilderTool — per-frame scene graph construction.

Assembles a structured scene graph from cached object detections
(nodes) and spatial/contact relations (edges).

Supports two modes:
1. **Geometric** (default, step 6): edges from RCC-8 spatial
   relations and bbox-based contact detection.
2. **VLM-enriched** (step 10): queries a Vision-Language Model
   for semantic spatial and contacting predicates.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from evaluation.tools.base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# RCC-8 → human-readable predicate mapping
RCC8_TO_READABLE = {
    "DC":    "separated",        # Disconnected — no spatial contact
    "EC":    "touching",         # Externally Connected — adjacent/touching
    "PO":    "overlapping",      # Partially Overlapping
    "EQ":    "coincident",       # Equal — same location/extent
    "TPP":   "inside",           # Tangential Proper Part — A inside B, touching boundary
    "NTPP":  "contained_in",     # Non-Tangential Proper Part — A fully inside B
    "TPPi":  "contains",         # Inverse: B inside A, touching boundary
    "NTPPi": "encloses",         # Inverse: B fully inside A
}

# Spatial and contacting predicate vocabularies for VLM queries
SPATIAL_PREDICATES = [
    "above", "below", "left_of", "right_of", "in_front_of",
    "behind", "inside", "on_top_of", "next_to",
]

CONTACTING_PREDICATES = [
    "holding", "touching", "leaning_on", "sitting_on", "standing_on",
    "pushing", "pulling", "supporting", "not_contacting",
]

# VLM prompt for relation extraction
RELATION_QUERY_PROMPT = (
    "You are analyzing an image with the following detected objects: {object_list}.\n"
    "For each meaningful pair of objects, describe their spatial and contacting relationship.\n"
    "Return ONLY a JSON array of objects with this format:\n"
    '[{{"subject": "object_name", "object": "object_name", '
    '"spatial": "PREDICATE", "contact": "PREDICATE"}}]\n\n'
    "Spatial must be one of: {spatial_list}.\n"
    "Contact must be one of: {contact_list}.\n"
    "Only include pairs that are meaningfully related. "
    "Do NOT include pairs where both predicates would be trivial."
)


class SceneGraphBuilderTool(BaseTool):
    """Build per-frame scene graphs from detections and relations."""

    @property
    def name(self) -> str:
        return "scene_graph_builder"

    @property
    def description(self) -> str:
        return (
            "Assembles a structured scene graph per frame from object "
            "detections (nodes) and spatial/contact relations (edges). "
            "Enables compositional reasoning over the full scene topology."
        )

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "include_relations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Relation types to include as edges. "
                        "Options: spatial, contact, support, containment."
                    ),
                    "default": ["spatial"],
                },
            },
        }

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation"]

    def _execute(self, video_path: str, **kwargs) -> ToolResult:
        """Build scene graphs for *video_path* (geometric mode).

        Returns
        -------
        ToolResult
            ``data`` contains::

                {
                    "num_frames": int,
                    "frame_graphs": {
                        "<frame_idx>": {
                            "nodes": [
                                {"id": str, "label": str,
                                 "bbox": [x1,y1,x2,y2]}
                            ],
                            "edges": [
                                {"source": str, "target": str,
                                 "relation": str, "type": str,
                                 "method": "geometric"}
                            ]
                        }
                    }
                }
        """
        video_id = self._video_id(video_path)
        include_relations = kwargs.get("include_relations", ["spatial"])

        logger.info("SceneGraphBuilder: video=%s", video_path)

        # Load cached tool outputs
        det_data = self._load_cached("object_detector", video_id)
        spatial_data = self._load_cached("spatial_relation", video_id)
        contact_data = self._load_cached("contact_detector", video_id)

        frame_detections = det_data.get("frame_detections", {})
        frame_relations = spatial_data.get("frame_relations", {})
        frame_contacts = contact_data.get("frame_contacts", {})

        frame_graphs: Dict[str, Dict[str, Any]] = {}

        for frame_idx, dets in frame_detections.items():
            # Build nodes from detections
            nodes = []
            node_by_id: Dict[str, Dict[str, Any]] = {}
            label_to_node_ids: Dict[str, List[str]] = {}
            for i, det in enumerate(dets):
                label = str(det.get("label", "unknown"))
                node_id = f"{label}_{i}"
                node = {
                    "id": node_id,
                    "label": label,
                    "bbox": det.get("bbox_2d", [0, 0, 0, 0]),
                    "confidence": det.get("confidence", 0.0),
                }
                nodes.append(node)
                node_by_id[node_id] = node
                label_to_node_ids.setdefault(label.lower(), []).append(node_id)

            def _resolve_node_endpoint(endpoint: str) -> tuple[Optional[str], str]:
                if endpoint in node_by_id:
                    return endpoint, str(node_by_id[endpoint].get("label", endpoint))
                node_ids = label_to_node_ids.get(endpoint.lower())
                if node_ids:
                    return node_ids[0], endpoint
                return None, endpoint

            # Build edges from relations
            edges = []

            # Spatial relation edges (with human-readable labels)
            if "spatial" in include_relations:
                rels = frame_relations.get(frame_idx, {})
                for pair_key, relation in rels.items():
                    parts = pair_key.split("__")
                    if len(parts) == 2:
                        source_id, source_label = _resolve_node_endpoint(parts[0])
                        target_id, target_label = _resolve_node_endpoint(parts[1])
                        if source_id is None or target_id is None:
                            continue
                        readable = RCC8_TO_READABLE.get(relation, relation)
                        edges.append({
                            "source": source_id,
                            "target": target_id,
                            "source_label": source_label,
                            "target_label": target_label,
                            "relation": readable,
                            "type": "spatial",
                            "method": "geometric",
                            "rcc8_code": relation,
                        })

            # Contact edges
            if "contact" in include_relations:
                contacts = frame_contacts.get(frame_idx, {})
                for pair_key, contact_info in contacts.items():
                    if isinstance(contact_info, dict) and contact_info.get("in_contact"):
                        parts = pair_key.split("__")
                        if len(parts) == 2:
                            source_id, source_label = _resolve_node_endpoint(parts[0])
                            target_id, target_label = _resolve_node_endpoint(parts[1])
                            if source_id is None or target_id is None:
                                continue
                            edges.append({
                                "source": source_id,
                                "target": target_id,
                                "source_label": contact_info.get(
                                    "source_label", source_label,
                                ),
                                "target_label": contact_info.get(
                                    "target_label", target_label,
                                ),
                                "relation": contact_info.get("contact_type", "contact"),
                                "type": "contact",
                                "method": "geometric",
                            })

            frame_graphs[frame_idx] = {
                "nodes": nodes,
                "edges": edges,
            }

        data: Dict[str, Any] = {
            "num_frames": len(frame_graphs),
            "frame_graphs": frame_graphs,
        }

        return ToolResult(
            tool_name=self.name,
            video_id=video_id,
            data=data,
            metadata={"method": "detector+relation_assembly"},
        )

    # -- VLM-powered relation extraction ----------------------------------

    @staticmethod
    def build_relation_prompt(object_labels: List[str]) -> str:
        """Build the VLM prompt for relation extraction.

        Parameters
        ----------
        object_labels : list of str
            Object names visible in the frame.

        Returns
        -------
        str
            Formatted prompt ready for VLM query.
        """
        return RELATION_QUERY_PROMPT.format(
            object_list=", ".join(object_labels),
            spatial_list=", ".join(SPATIAL_PREDICATES),
            contact_list=", ".join(CONTACTING_PREDICATES),
        )

    @staticmethod
    def parse_vlm_relations(
        raw_text: str,
    ) -> List[Dict[str, str]]:
        """Parse VLM response into structured relation dicts.

        Parameters
        ----------
        raw_text : str
            Raw VLM output text (expected JSON array).

        Returns
        -------
        list of dict
            Each dict has keys: subject, object, spatial, contact.
        """
        import json
        import re

        text = raw_text.strip()
        parsed: list | None = None

        # Try direct JSON parse
        try:
            result = json.loads(text)
            if isinstance(result, list):
                parsed = result
        except json.JSONDecodeError:
            pass

        # Try fenced JSON
        if parsed is None:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            if match:
                try:
                    result = json.loads(match.group(1).strip())
                    if isinstance(result, list):
                        parsed = result
                except json.JSONDecodeError:
                    pass

        # Try finding balanced array
        if parsed is None:
            start = text.find("[")
            end = text.rfind("]")
            if start != -1 and end != -1 and end > start:
                try:
                    result = json.loads(text[start : end + 1])
                    if isinstance(result, list):
                        parsed = result
                except json.JSONDecodeError:
                    pass

            # Truncated array recovery — max_tokens hit before closing ']'.
            # Find the last complete JSON object '}' and close the array.
            if parsed is None and start != -1:
                fragment = text[start:]
                last_brace = fragment.rfind("}")
                if last_brace > 0:
                    truncated = fragment[: last_brace + 1].rstrip().rstrip(",") + "]"
                    try:
                        result = json.loads(truncated)
                        if isinstance(result, list):
                            logger.info(
                                "Recovered %d relations from truncated VLM output",
                                len(result),
                            )
                            parsed = result
                    except json.JSONDecodeError:
                        pass

        if parsed is None:
            logger.warning(
                "Could not parse VLM relation output: %s", text[:200]
            )
            return []

        # Deduplicate relations — VLMs frequently emit identical entries.
        seen: set[tuple[str, str, str, str]] = set()
        unique: list[dict[str, str]] = []
        for rel in parsed:
            if not isinstance(rel, dict):
                continue
            key = (
                rel.get("subject", "").strip().lower(),
                rel.get("object", "").strip().lower(),
                rel.get("spatial", "").strip().lower(),
                rel.get("contact", "").strip().lower(),
            )
            if key not in seen:
                seen.add(key)
                unique.append(rel)

        if len(unique) < len(parsed):
            logger.info(
                "Deduplicated VLM relations: %d → %d",
                len(parsed), len(unique),
            )
        return unique

    @staticmethod
    def merge_vlm_edges_into_graph(
        frame_graph: Dict[str, Any],
        vlm_relations: List[Dict[str, str]],
        node_labels: List[str],
    ) -> Dict[str, Any]:
        """Merge VLM-sourced edges into an existing frame graph.

        Parameters
        ----------
        frame_graph : dict
            Existing frame graph with ``nodes`` and ``edges``.
        vlm_relations : list of dict
            Parsed VLM relations (subject, object, spatial, contact).
        node_labels : list of str
            Known object labels in this frame.

        Returns
        -------
        dict
            Updated frame graph with VLM edges appended.
        """
        existing_edges = list(frame_graph.get("edges", []))
        label_to_node_id: Dict[str, str] = {}
        for node in frame_graph.get("nodes", []):
            label = str(node.get("label", "")).lower()
            node_id = str(node.get("id", node.get("label", "")))
            if label and label not in label_to_node_id:
                label_to_node_id[label] = node_id

        # Build a set of existing edge signatures to prevent duplicates
        # across geometric→VLM and VLM→VLM edges.
        edge_sigs: set = set()
        for e in existing_edges:
            sig = (
                str(e.get("source", "")),
                str(e.get("target", "")),
                str(e.get("relation", "")),
                str(e.get("type", "")),
            )
            edge_sigs.add(sig)

        added = 0
        for rel in vlm_relations:
            subj = rel.get("subject", "").strip().lower()
            obj = rel.get("object", "").strip().lower()
            spatial = rel.get("spatial", "").strip().lower()
            contact = rel.get("contact", "").strip().lower()

            # Validate that subject/object are known labels
            subj_match = _find_best_label_match(subj, node_labels)
            obj_match = _find_best_label_match(obj, node_labels)

            if subj_match is None or obj_match is None:
                continue

            source_id = label_to_node_id.get(subj_match.lower(), subj_match)
            target_id = label_to_node_id.get(obj_match.lower(), obj_match)

            # Add spatial edge if non-trivial and not already present
            if spatial and spatial in SPATIAL_PREDICATES:
                sig = (source_id, target_id, spatial, "spatial")
                if sig not in edge_sigs:
                    edge_sigs.add(sig)
                    existing_edges.append({
                        "source": source_id,
                        "target": target_id,
                        "source_label": subj_match,
                        "target_label": obj_match,
                        "relation": spatial,
                        "type": "spatial",
                        "method": "vlm",
                    })
                    added += 1

            # Add contact edge if non-trivial and not already present
            if contact and contact in CONTACTING_PREDICATES and contact != "not_contacting":
                sig = (source_id, target_id, contact, "contact")
                if sig not in edge_sigs:
                    edge_sigs.add(sig)
                    existing_edges.append({
                        "source": source_id,
                        "target": target_id,
                        "source_label": subj_match,
                        "target_label": obj_match,
                        "relation": contact,
                        "type": "contact",
                        "method": "vlm",
                    })
                    added += 1

        if added < len(vlm_relations):
            logger.debug(
                "Merged %d/%d VLM edges (rest were duplicates)",
                added, len(vlm_relations),
            )

        frame_graph["edges"] = existing_edges
        return frame_graph

    def _load_cached(self, tool_name: str, video_id: str) -> Dict[str, Any]:
        """Load cached tool results."""
        return self._load_upstream_cache(tool_name, video_id)


def _find_best_label_match(
    query: str, labels: List[str]
) -> Optional[str]:
    """Find the best matching label for a VLM-produced object name.

    Tries exact match first, then substring containment.
    Returns None if no match is found.
    """
    query_lower = query.lower()
    labels_lower = [l.lower() for l in labels]

    # Exact match
    if query_lower in labels_lower:
        idx = labels_lower.index(query_lower)
        return labels[idx]

    # Substring containment (query in label or label in query)
    for i, label in enumerate(labels_lower):
        if query_lower in label or label in query_lower:
            return labels[i]

    return None
