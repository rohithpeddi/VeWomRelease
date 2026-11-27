"""
FrameCaptionerTool — per-frame natural-language descriptions via vLLM.

Produces a caption for each sampled frame (1 FPS) focusing on objects,
their material properties, spatial arrangement, and depth ordering.

Uses context-enriched prompts grounded in cached perception tool outputs
(object detections, materials, depth, scene graph) when available.

Backing model: configurable VLM via ``perception.yaml`` served through vLLM.
"""

from __future__ import annotations

import json
import logging
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── Prompt template ──────────────────────────────────────────────────────

FRAME_CAPTION_PROMPT = (
    "Describe this single video frame in 2-3 natural sentences.\n\n"
    "Objects visible in this frame: {object_list}\n"
    "{material_section}"
    "{depth_section}"
    "{relation_section}"
    "\nDescribe what you actually see in the image. "
    "Mention spatial layout (what is where relative to what), "
    "material appearances (shiny, matte, transparent, wooden, etc.), "
    "and any actions implied by object positions.\n"
    "Be specific and concrete — avoid vague descriptions. "
    "Do NOT mention objects you cannot see in the frame.\n"
    "Return ONLY the description text, no JSON or markdown formatting."
)


# ── Prompt builder ───────────────────────────────────────────────────────


def build_frame_caption_prompt(
    objects: List[str],
    materials: Optional[Dict[str, Any]] = None,
    depth_ordering: Optional[List[str]] = None,
    relations: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Assemble a grounded prompt for a single frame.

    Sections for missing data are omitted entirely so the VLM isn't
    confused by empty placeholders.  Material and relation data is
    filtered to only include objects present in this frame's object list.
    """
    object_list = ", ".join(objects) if objects else "unknown objects"
    object_set = {o.lower() for o in objects} if objects else set()

    # Material section — filter to objects in this frame
    material_section = ""
    if materials:
        mat_lines = []
        for obj, props in materials.items():
            if not isinstance(props, dict):
                continue
            display_obj = str(props.get("label", obj))
            if display_obj.lower() in object_set:
                desc = ", ".join(
                    f"{k}: {v}" for k, v in props.items()
                    if k not in {
                        "label", "detection_index", "track_id",
                        "restitution_estimate",
                    }
                )
                mat_lines.append(f"  {display_obj}: {desc}")
        if mat_lines:
            material_section = "- Material properties:\n" + "\n".join(mat_lines) + "\n"

    # Depth section
    depth_section = ""
    if depth_ordering:
        # Filter to objects in this frame
        filtered = [o for o in depth_ordering if o.lower() in object_set]
        if filtered:
            depth_section = (
                f"- Depth ordering (near to far): {', '.join(filtered)}\n"
            )

    # Relation section — filter to relations involving objects in this frame
    relation_section = ""
    if relations:
        rel_strs = []
        for r in relations[:10]:  # cap to avoid prompt bloat
            src = str(r.get("source_label") or r.get("source", "?"))
            tgt = str(r.get("target_label") or r.get("target", "?"))
            # Only include if both endpoint labels are in the frame
            if src.lower() in object_set and tgt.lower() in object_set:
                rel_strs.append(
                    f"  {src} {r.get('relation', '?')} {tgt}"
                )
        if rel_strs:
            relation_section = (
                "- Spatial relationships:\n" + "\n".join(rel_strs) + "\n"
            )

    return FRAME_CAPTION_PROMPT.format(
        object_list=object_list,
        material_section=material_section,
        depth_section=depth_section,
        relation_section=relation_section,
    )


# ── Response parser ──────────────────────────────────────────────────────


def parse_frame_caption(raw_text: str) -> str:
    """Clean up VLM output into a plain-text caption.

    Handles common VLM output artefacts:
    - Markdown fences (```...```)
    - Bold/italic markers (**text**, *text*)
    - Leading/trailing quotes
    - Numbered list prefixes (1. 2. 3.)
    - Multiple consecutive newlines → single space
    """
    text = raw_text.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Strip bold/italic markdown
    text = re.sub(r'\*{1,2}(.+?)\*{1,2}', r'\1', text)

    # Strip leading quotes
    text = text.strip('"').strip("'")

    # Collapse numbered list prefixes into flowing text
    text = re.sub(r'^\d+\.\s*', '', text, flags=re.MULTILINE)

    # Collapse multiple newlines/whitespace into single space
    text = re.sub(r'\s*\n\s*', ' ', text).strip()

    return text


# ── Visualisation helper ─────────────────────────────────────────────────


def render_caption_overlay(
    frame: np.ndarray,
    caption_text: str,
    bar_height_frac: float = 0.18,
    font_scale: float = 0.45,
) -> np.ndarray:
    """Render caption text on a semi-transparent dark bar at the bottom.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    caption_text : str
        Caption text to overlay.
    bar_height_frac : float
        Fraction of frame height for the caption bar.
    font_scale : float
        OpenCV font scale.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    h, w = img.shape[:2]
    bar_h = max(40, int(h * bar_height_frac))

    # Semi-transparent dark overlay
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    # Word-wrap text
    max_chars_per_line = max(20, int(w / (font_scale * 14)))
    lines = textwrap.wrap(caption_text, width=max_chars_per_line)

    y_start = h - bar_h + 18
    for i, line in enumerate(lines[:4]):  # max 4 lines
        y = y_start + i * int(18 * font_scale / 0.45)
        cv2.putText(
            img, line, (8, y),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1,
            cv2.LINE_AA,
        )

    return img


# ── Cache helpers ────────────────────────────────────────────────────────


def load_grounding_context(
    cache_dir: Path,
    video_id: str,
    frame_idx: str,
) -> Dict[str, Any]:
    """Load cached perception data for grounding a frame caption.

    Returns a dict with keys: objects, materials, depth_ordering, relations.
    Missing caches produce empty values (graceful degradation).

    Object list priority:
    1. Object detector per-frame detections (most frame-specific)
    2. VLM discovery per-frame objects (``frame_objects[frame_idx]``)
    3. VLM discovery global object union (fallback)
    """
    ctx: Dict[str, Any] = {
        "objects": [],
        "materials": None,
        "depth_ordering": None,
        "relations": None,
    }
    vid_dir = cache_dir / video_id

    # ── Object list (priority: detector > VLM per-frame > VLM global) ──

    # VLM discovery — prefer per-frame, fall back to global
    disc_path = vid_dir / "vlm_discovery.json"
    if disc_path.exists():
        with open(disc_path) as f:
            disc_wrapper = json.load(f)
        disc_data = (
            disc_wrapper.get("data", disc_wrapper)
            if isinstance(disc_wrapper, dict) else {}
        )
        # Per-frame objects are more precise than the global union
        frame_objs = disc_data.get("frame_objects", {}).get(frame_idx)
        if frame_objs:
            ctx["objects"] = frame_objs
        else:
            ctx["objects"] = disc_data.get("objects", [])

    # Object detector (more frame-specific — overwrites if available)
    det_path = vid_dir / "object_detector.json"
    if det_path.exists():
        with open(det_path) as f:
            det_data = json.load(f).get("data", {})
        frame_dets = det_data.get("frame_detections", {}).get(frame_idx, [])
        if frame_dets:
            ctx["objects"] = list(dict.fromkeys(
                d.get("label", "") for d in frame_dets if d.get("label")
            ))

    # ── Material classifier ──
    mat_path = vid_dir / "material_classifier.json"
    if mat_path.exists():
        with open(mat_path) as f:
            mat_data = json.load(f).get("data", {})
        ctx["materials"] = mat_data.get("object_materials")
        # Note: materials are video-level. Filtering to frame-specific
        # objects happens in build_frame_caption_prompt() using object_set.

    # Depth ordering
    depth_path = vid_dir / "depth_estimator.json"
    if depth_path.exists():
        with open(depth_path) as f:
            depth_data = json.load(f).get("data", {})
        frame_depths = depth_data.get("frame_depths", {}).get(frame_idx, {})
        obj_depths = frame_depths.get("object_depths", {})
        if obj_depths:
            sorted_objs = sorted(
                obj_depths.items(),
                key=lambda x: x[1].get("median_depth", float("inf")),
            )
            ctx["depth_ordering"] = [
                str(props.get("label", name)) if isinstance(props, dict) else name
                for name, props in sorted_objs
            ]

    # Scene graph relations (prefer VLM-enriched, fall back to geometric)
    for sg_name in ["scene_graph_builder_vlm.json", "scene_graph_builder.json"]:
        sg_path = vid_dir / sg_name
        if sg_path.exists():
            with open(sg_path) as f:
                sg_data = json.load(f).get("data", {})
            frame_graph = sg_data.get("frame_graphs", {}).get(frame_idx, {})
            edges = frame_graph.get("edges", [])
            if edges:
                ctx["relations"] = edges
                break

    return ctx
