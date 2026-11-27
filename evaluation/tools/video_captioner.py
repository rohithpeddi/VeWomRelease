"""
VideoCaptionerTool — holistic video-level descriptions via vLLM.

Produces a single paragraph-length caption for the entire video
focusing on actions, motion, and temporal dynamics.

Uses context-enriched prompts grounded in cached motion analysis
(optical flow, point tracking, motion estimator, poses) when available.

Backing model: configurable VLM via ``perception.yaml`` served through vLLM.
"""

from __future__ import annotations

import json
import logging
import math
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── Prompt template ──────────────────────────────────────────────────────

VIDEO_CAPTION_PROMPT = (
    "You are watching a short video clip shown as {num_frames} frames "
    "sampled at equal intervals from start to end.\n"
    "Frame 1 is the beginning, Frame {num_frames} is the end.\n\n"
    "Context from perception analysis:\n"
    "- Objects in scene: {object_list}\n"
    "{motion_section}"
    "{flow_section}"
    "{occlusion_section}"
    "{pose_section}"
    "\nWrite a 3-5 sentence description of this video focusing on:\n"
    "1. What actions or events are taking place\n"
    "2. How objects are moving (direction, speed, interactions)\n"
    "3. Any notable temporal dynamics (appearances, disappearances, collisions)\n"
    "Describe the temporal progression from beginning to end.\n"
    "Return ONLY the description text, no JSON or markdown formatting."
)


# ── Prompt builder ───────────────────────────────────────────────────────


def build_video_caption_prompt(
    objects: List[str],
    num_frames: int = 8,
    motion_summary: Optional[str] = None,
    flow_summary: Optional[str] = None,
    occlusion_summary: Optional[str] = None,
    pose_summary: Optional[str] = None,
) -> str:
    """Assemble a motion-grounded prompt for a video.

    Sections for missing data are omitted entirely.
    """
    object_list = ", ".join(objects) if objects else "unknown objects"

    motion_section = ""
    if motion_summary:
        motion_section = f"- Object motions: {motion_summary}\n"

    flow_section = ""
    if flow_summary:
        flow_section = f"- Optical flow: {flow_summary}\n"

    occlusion_section = ""
    if occlusion_summary:
        occlusion_section = f"- Occlusion events: {occlusion_summary}\n"

    pose_section = ""
    if pose_summary:
        pose_section = f"- Human poses: {pose_summary}\n"

    return VIDEO_CAPTION_PROMPT.format(
        num_frames=num_frames,
        object_list=object_list,
        motion_section=motion_section,
        flow_section=flow_section,
        occlusion_section=occlusion_section,
        pose_section=pose_section,
    )


# ── Response parser ──────────────────────────────────────────────────────


def parse_video_caption(raw_text: str) -> Dict[str, Any]:
    """Clean up VLM output into a caption + extracted keywords.

    Returns
    -------
    dict
        ``caption`` (str) and ``action_keywords`` (list of str).
    """
    text = raw_text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Strip bold/italic markdown
    text = re.sub(r'\*{1,2}(.+?)\*{1,2}', r'\1', text)

    text = text.strip('"').strip("'")

    # Collapse numbered list prefixes into flowing text
    text = re.sub(r'^\d+\.\s*', '', text, flags=re.MULTILINE)

    # Collapse multiple newlines into single space
    text = re.sub(r'\s*\n\s*', ' ', text).strip()

    # Word-boundary keyword extraction — avoids false substring matches
    action_words = [
        "pick up", "put down", "carry", "walk", "run", "push", "pull",
        "throw", "catch", "drop", "slide", "roll", "pour", "open",
        "close", "turn", "rotate", "move", "fall", "bounce", "collide",
        "break", "bend", "stretch", "compress", "lift", "lower",
        "swing", "shake", "stir", "mix", "cut", "place", "grab",
        "hold", "release", "kick", "hit", "touch", "reach", "stand",
        "sit", "jump", "climb", "enter", "exit", "appear", "disappear",
    ]
    text_lower = text.lower()
    keywords = [
        w for w in action_words
        if re.search(r'\b' + re.escape(w) + r'\b', text_lower)
    ]

    return {
        "caption": text,
        "action_keywords": keywords,
    }


# ── Visualisation helper ─────────────────────────────────────────────────


def render_video_caption_grid(
    frames: List[np.ndarray],
    caption_text: str,
    grid_cols: int = 4,
    thumb_width: int = 320,
) -> np.ndarray:
    """Create a composite image: frame grid + caption text below.

    Parameters
    ----------
    frames : list of np.ndarray
        Sampled frames (H, W, 3) uint8.
    caption_text : str
        Video-level caption.
    grid_cols : int
        Number of columns in the grid.
    thumb_width : int
        Width of each thumbnail in the grid.

    Returns
    -------
    np.ndarray
        Composite image (grid + caption bar) as uint8 RGB.
    """
    if not frames:
        return np.zeros((100, 400, 3), dtype=np.uint8)

    # Resize all frames to same thumbnail size
    h0, w0 = frames[0].shape[:2]
    thumb_h = int(thumb_width * h0 / w0)
    thumbs = [cv2.resize(f, (thumb_width, thumb_h)) for f in frames]

    # Pad to fill grid
    grid_rows = math.ceil(len(thumbs) / grid_cols)
    while len(thumbs) < grid_rows * grid_cols:
        thumbs.append(np.zeros_like(thumbs[0]))

    # Assemble grid
    rows = []
    for r in range(grid_rows):
        row_imgs = thumbs[r * grid_cols : (r + 1) * grid_cols]
        rows.append(np.concatenate(row_imgs, axis=1))
    grid = np.concatenate(rows, axis=0)

    # Add caption bar below
    grid_w = grid.shape[1]
    bar_h = 80
    bar = np.zeros((bar_h, grid_w, 3), dtype=np.uint8)

    max_chars = max(30, grid_w // 8)
    lines = textwrap.wrap(caption_text, width=max_chars)
    for i, line in enumerate(lines[:4]):
        y = 20 + i * 18
        cv2.putText(
            bar, line, (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
            cv2.LINE_AA,
        )

    return np.concatenate([grid, bar], axis=0)


# ── Cache helpers ────────────────────────────────────────────────────────


def load_motion_context(
    cache_dir: Path,
    video_id: str,
) -> Dict[str, Optional[str]]:
    """Load cached motion/tracking data for grounding a video caption.

    Returns a dict with keys: objects, motion_summary, flow_summary,
    occlusion_summary, pose_summary.  Missing caches produce None.
    """
    ctx: Dict[str, Any] = {
        "objects": [],
        "motion_summary": None,
        "flow_summary": None,
        "occlusion_summary": None,
        "pose_summary": None,
    }
    vid_dir = cache_dir / video_id

    def _load_cache_payload(path: Path) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
        return wrapper.get("data", wrapper) if isinstance(wrapper, dict) else {}

    # VLM discovery
    disc_path = vid_dir / "vlm_discovery.json"
    if disc_path.exists():
        ctx["objects"] = _load_cache_payload(disc_path).get("objects", [])

    # Motion estimator (step 6)
    motion_path = vid_dir / "motion_estimator.json"
    if motion_path.exists():
        motion_data = _load_cache_payload(motion_path)
        obj_motions = motion_data.get("object_motion", {})
        if not obj_motions:
            obj_motions = motion_data.get("object_motions", {})
        if obj_motions:
            summaries = []
            for obj, m in list(obj_motions.items())[:5]:
                display_obj = m.get("label", obj) if isinstance(m, dict) else obj
                speed = m.get("mean_speed", m.get("mean_velocity", 0)) if isinstance(m, dict) else 0
                summaries.append(f"{display_obj}: avg speed {speed:.1f} px/sec")
            ctx["motion_summary"] = "; ".join(summaries)

    # Optical flow (step 9)
    flow_path = vid_dir / "optical_flow_estimator.json"
    if flow_path.exists():
        flow_data = _load_cache_payload(flow_path)
        obj_flows = flow_data.get("object_flows", {})
        if not obj_flows:
            obj_flows = flow_data.get("per_object_flow", {})
        if obj_flows:
            summaries = []
            for obj, fl in list(obj_flows.items())[:5]:
                display_obj = fl.get("label", obj) if isinstance(fl, dict) else obj
                mag = fl.get(
                    "overall_mean_magnitude",
                    fl.get("mean_magnitude", 0),
                ) if isinstance(fl, dict) else 0
                summaries.append(f"{display_obj}: flow magnitude {mag:.1f}")
            ctx["flow_summary"] = "; ".join(summaries)

    # Object tracker — occlusion events (step 2)
    tracker_path = vid_dir / "object_tracker.json"
    if tracker_path.exists():
        with open(tracker_path) as f:
            tracker_data = json.load(f).get("data", {})
        events = tracker_data.get("occlusion_events", [])
        if events:
            summaries = []
            for ev in events[:5]:
                tid = ev.get("track_id", "?")
                sf = ev.get("start_frame", 0)
                ef = ev.get("end_frame", 0)
                summaries.append(f"{tid} occluded frames {sf}-{ef}")
            ctx["occlusion_summary"] = "; ".join(summaries)

    # VitPose (step 5)
    pose_path = vid_dir / "vitpose_poses.json"
    if pose_path.exists():
        pose_data = _load_cache_payload(pose_path).get("poses", {})
        if pose_data:
            n_frames_with_poses = sum(
                1 for v in pose_data.values()
                if isinstance(v, list) and len(v) > 0
            )
            ctx["pose_summary"] = (
                f"{n_frames_with_poses} frames with detected human poses"
            )

    return ctx
