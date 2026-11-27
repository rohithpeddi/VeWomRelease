"""
viz_utils — Shared visualisation utilities for the perception pipeline.

Provides drawing helpers and config-aware frame sampling for debug
visualisations.  Each pipeline step calls these helpers to render
annotated frames at the configured FPS (default: 1 FPS).

All visualisation output goes to:
    <cache_dir>/<video_id>/viz/<step_name>/frame_<NNN>.png
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from configs import load_base_config

logger = logging.getLogger(__name__)

# Colour palette for object visualisation (20 distinct colours)
_PALETTE = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
    (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
]


def load_viz_config() -> Dict[str, Any]:
    """Read the ``visualisation`` section from the active config.

    All values **must** be present in the config file — no hardcoded
    defaults.  The required keys are:

    * ``enabled``  (bool)
    * ``fps``      (int)
    * ``output_subdir``  (str)

    Returns
    -------
    dict
        Keys: ``enabled`` (bool), ``fps`` (int), ``output_subdir`` (str).

    Raises
    ------
    KeyError
        If the ``visualisation`` section or any required key is missing.
    """
    cfg = load_base_config()
    viz = cfg["visualisation"]  # KeyError if missing — intentional
    return {
        "enabled": viz["enabled"],
        "fps": viz["fps"],
        "output_subdir": viz["output_subdir"],
    }


def should_visualise(
    frame_idx: int,
    video_fps: float,
    target_fps: int,
) -> bool:
    """Return True if this frame should be visualised at the target FPS.

    Parameters
    ----------
    frame_idx : int
        Zero-based NATIVE frame index (callers iterating a frame-skip
        decimated sequence must convert their position to the native
        index first, e.g. via ``frame_sampling.native_index``).
    video_fps : float
        Source video native frame rate.
    target_fps : int
        Target visualisation FPS (from config ``visualisation.fps``).

    Returns
    -------
    bool
    """
    if video_fps <= 0 or target_fps <= 0:
        return frame_idx == 0
    interval = max(1, int(round(video_fps / target_fps)))
    return frame_idx % interval == 0


def get_viz_dir(
    cache_dir: Path,
    video_id: str,
    step_name: str,
    output_subdir: str = "viz",
) -> Path:
    """Return the visualisation output directory, creating it if needed."""
    viz_dir = cache_dir / video_id / output_subdir / step_name
    viz_dir.mkdir(parents=True, exist_ok=True)
    return viz_dir


def save_viz_frame(
    cache_dir: Path,
    video_id: str,
    step_name: str,
    frame_idx: int,
    image: np.ndarray,
    output_subdir: str = "viz",
) -> Path:
    """Save an annotated frame to the viz directory.

    Parameters
    ----------
    cache_dir : Path
        Root cache directory.
    video_id : str
        Video identifier.
    step_name : str
        Pipeline step name (e.g. ``"object_detector"``).
    frame_idx : int
        Frame index.
    image : np.ndarray
        Annotated image (H, W, 3) uint8 RGB.
    output_subdir : str
        Viz subfolder name.

    Returns
    -------
    Path
        Path to the saved PNG.
    """
    viz_dir = get_viz_dir(cache_dir, video_id, step_name, output_subdir)
    filename = f"frame_{frame_idx:04d}.png"
    out_path = viz_dir / filename

    # Convert RGB to BGR for cv2
    if image.ndim == 3 and image.shape[2] == 3:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        bgr = image
    cv2.imwrite(str(out_path), bgr)
    return out_path


def _colour_for_idx(idx: int) -> Tuple[int, int, int]:
    """Return a colour from the palette for the given index."""
    return _PALETTE[idx % len(_PALETTE)]


# =========================================================================
# Drawing helpers
# =========================================================================


def draw_bboxes(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    show_labels: bool = True,
    show_confidence: bool = False,
) -> np.ndarray:
    """Draw 2D bounding boxes with labels on a frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    detections : list of dict
        Each dict must have ``bbox_2d`` and optionally ``label``, ``confidence``.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    label_colours: Dict[str, Tuple[int, int, int]] = {}

    for i, det in enumerate(detections):
        bbox = det.get("bbox_2d", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        label = det.get("label", f"obj_{i}")
        conf = det.get("confidence", 0.0)

        if label not in label_colours:
            label_colours[label] = _colour_for_idx(len(label_colours))
        colour = label_colours[label]

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)

        if show_labels:
            text = label
            if show_confidence:
                text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), colour, -1)
            cv2.putText(
                img, text, (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

    return img


def draw_bboxes_and_masks(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    mask_alpha: float = 0.4,
    show_labels: bool = True,
    show_confidence: bool = False,
) -> np.ndarray:
    """Draw 2D bounding boxes with semi-transparent segmentation mask overlays.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    detections : list of dict
        Each dict must have ``bbox_2d`` and optionally ``label``,
        ``confidence``, ``mask_rle``.
    mask_alpha : float
        Transparency for mask overlay (0 = transparent, 1 = opaque).
    show_labels : bool
        Whether to show text labels on bboxes.
    show_confidence : bool
        Whether to show confidence scores.

    Returns
    -------
    np.ndarray
        Annotated image with mask overlays and bboxes.
    """
    img = frame.copy()
    overlay = img.copy()
    label_colours: Dict[str, Tuple[int, int, int]] = {}

    for i, det in enumerate(detections):
        label = det.get("label", f"obj_{i}")
        if label not in label_colours:
            label_colours[label] = _colour_for_idx(len(label_colours))
        colour = label_colours[label]

        # Draw mask overlay if available
        mask_rle = det.get("mask_rle")
        if mask_rle is not None:
            try:
                mask = _rle_to_mask_viz(mask_rle)
                h, w = img.shape[:2]
                mh, mw = mask.shape
                # Resize mask if dimensions don't match frame
                if (mh, mw) != (h, w):
                    mask_resized = np.array(
                        Image.fromarray(mask.astype(np.uint8) * 255).resize(
                            (w, h), Image.NEAREST
                        )
                    ) > 127
                else:
                    mask_resized = mask
                overlay[mask_resized] = colour
            except Exception:
                pass  # skip mask if decoding fails

        # Draw bbox
        bbox = det.get("bbox_2d", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, 2)

        if show_labels:
            text = label
            conf = det.get("confidence", 0.0)
            if show_confidence:
                text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(overlay, (x1, y1 - th - 4), (x1 + tw, y1), colour, -1)
            cv2.putText(
                overlay, text, (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

    # Blend overlay with original
    img = cv2.addWeighted(overlay, mask_alpha, img, 1.0 - mask_alpha, 0)
    return img


def _rle_to_mask_viz(rle: Dict) -> np.ndarray:
    """Decode RLE mask for visualization (inline, avoids circular import)."""
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for run_len in rle["counts"]:
        flat[pos : pos + run_len] = val
        pos += run_len
        val = not val
    return flat.reshape((h, w), order="F")


def draw_text_labels(
    frame: np.ndarray,
    labels: List[str],
    position: str = "top_left",
) -> np.ndarray:
    """Overlay a list of text labels on a frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    labels : list of str
        Text labels to display.
    position : str
        One of ``"top_left"``, ``"bottom_left"``.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    y_offset = 20 if position == "top_left" else img.shape[0] - 20 * len(labels)

    for i, text in enumerate(labels):
        colour = _colour_for_idx(i)
        cv2.putText(
            img, text, (10, y_offset + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
        )

    return img


def overlay_depth_colormap(
    frame: np.ndarray,
    depth_map: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create a side-by-side visualisation of frame + colourised depth map.

    Parameters
    ----------
    frame : np.ndarray
        Original frame (H, W, 3) uint8.
    depth_map : np.ndarray
        Depth map (H, W) float.
    alpha : float
        Blending factor (unused — creates side-by-side instead).

    Returns
    -------
    np.ndarray
        Side-by-side image (H, W*2, 3) uint8.
    """
    # Normalise depth to 0-255
    d_min, d_max = float(np.min(depth_map)), float(np.max(depth_map))
    if d_max - d_min > 1e-6:
        d_norm = ((depth_map - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        d_norm = np.zeros_like(depth_map, dtype=np.uint8)

    # Apply turbo colourmap
    d_colour = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
    d_colour = cv2.cvtColor(d_colour, cv2.COLOR_BGR2RGB)

    # Resize depth to match frame if needed
    h, w = frame.shape[:2]
    if d_colour.shape[:2] != (h, w):
        d_colour = cv2.resize(d_colour, (w, h))

    # Side-by-side
    return np.concatenate([frame, d_colour], axis=1)


def draw_skeleton(
    frame: np.ndarray,
    keypoints: List[Dict[str, Any]],
) -> np.ndarray:
    """Draw COCO-17 skeletons on a frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    keypoints : list of dict
        Each dict has ``keypoints`` (list of [x, y, conf]).

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    # COCO-17 skeleton connections
    CONNECTIONS = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
        (5, 11), (6, 12), (11, 12),  # torso
        (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    ]

    img = frame.copy()
    for person_idx, person in enumerate(keypoints):
        kps = person.get("keypoints", [])
        colour = _colour_for_idx(person_idx)

        # Draw keypoints
        for kp in kps:
            if len(kp) >= 2:
                x, y = int(kp[0]), int(kp[1])
                conf = kp[2] if len(kp) > 2 else 1.0
                if conf > 0.3:
                    cv2.circle(img, (x, y), 3, colour, -1)

        # Draw connections
        for i, j in CONNECTIONS:
            if i < len(kps) and j < len(kps):
                kp_i, kp_j = kps[i], kps[j]
                if len(kp_i) >= 2 and len(kp_j) >= 2:
                    conf_i = kp_i[2] if len(kp_i) > 2 else 1.0
                    conf_j = kp_j[2] if len(kp_j) > 2 else 1.0
                    if conf_i > 0.3 and conf_j > 0.3:
                        pt1 = (int(kp_i[0]), int(kp_i[1]))
                        pt2 = (int(kp_j[0]), int(kp_j[1]))
                        cv2.line(img, pt1, pt2, colour, 2)

    return img


def draw_scene_graph(
    frame: np.ndarray,
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> np.ndarray:
    """Draw scene graph overlay: bboxes + labelled arrows between nodes.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    nodes : list of dict
        Each node has ``id``, ``label``, ``bbox``.
    edges : list of dict
        Each edge has ``source``, ``target``, ``relation``, ``type``, ``method``.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()

    # Build node lookup (id -> bbox center)
    node_centers: Dict[str, Tuple[int, int]] = {}
    label_colours: Dict[str, Tuple[int, int, int]] = {}

    for i, node in enumerate(nodes):
        bbox = node.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        label = node.get("label", "")
        node_id = node.get("id", f"node_{i}")

        if label not in label_colours:
            label_colours[label] = _colour_for_idx(len(label_colours))
        colour = label_colours[label]

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            img, label, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1,
        )
        node_centers[node_id] = ((x1 + x2) // 2, (y1 + y2) // 2)

        # Also store by label for fuzzy matching
        node_centers[label] = ((x1 + x2) // 2, (y1 + y2) // 2)

    # Draw edges as arrows with relation text
    for edge in edges:
        src = edge.get("source", "")
        tgt = edge.get("target", "")
        relation = edge.get("relation", "")
        method = edge.get("method", "geometric")

        src_pt = node_centers.get(src)
        tgt_pt = node_centers.get(tgt)
        if src_pt is None or tgt_pt is None:
            continue

        # Colour by method: green for VLM, blue for geometric
        edge_colour = (0, 200, 0) if method == "vlm" else (200, 200, 0)

        cv2.arrowedLine(img, src_pt, tgt_pt, edge_colour, 1, tipLength=0.03)

        # Label at midpoint
        mid_x = (src_pt[0] + tgt_pt[0]) // 2
        mid_y = (src_pt[1] + tgt_pt[1]) // 2
        cv2.putText(
            img, relation, (mid_x, mid_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, edge_colour, 1,
        )

    return img


def draw_flow_arrows(
    frame: np.ndarray,
    flow_data: Dict[str, Any],
    detections: List[Dict[str, Any]],
) -> np.ndarray:
    """Draw optical flow arrows per object on a frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    flow_data : dict
        Per-object flow data with ``mean_magnitude``, ``mean_angle``.
    detections : list of dict
        Object detections for bbox reference.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()

    for det in detections:
        label = det.get("label", "")
        bbox = det.get("bbox_2d", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        obj_flow = flow_data.get(label, {})
        if not obj_flow:
            continue

        mag = obj_flow.get("mean_magnitude", 0.0)
        angle = obj_flow.get("mean_angle", 0.0)

        # Draw flow arrow from bbox center
        arrow_len = min(50, max(10, mag * 5))
        dx = int(arrow_len * np.cos(np.radians(angle)))
        dy = int(arrow_len * np.sin(np.radians(angle)))

        cv2.arrowedLine(
            img, (cx, cy), (cx + dx, cy + dy),
            (0, 255, 255), 2, tipLength=0.3,
        )
        cv2.putText(
            img, f"{label}: {mag:.1f}px",
            (cx + 5, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1,
        )

    return img


def draw_cotracker_tracks(
    frame: np.ndarray,
    track_data: Dict[str, Any],
    current_frame: int,
    trail_length: int = 15,
) -> np.ndarray:
    """Draw CoTracker point-tracking results on a frame.

    Renders per-object coloured point clouds with fading motion trails,
    seed bounding boxes, and a compact legend.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    track_data : dict
        CoTracker cache ``data`` dict with ``object_tracks``::

            {
              "object_tracks": {
                "<label>": {
                  "tracks": list[T][N][2],     # per-frame point coords
                  "visibility": list[T][N],    # per-frame visibility
                  "seed_bbox": [x1,y1,x2,y2],
                  "num_points": int,
                  "mean_displacement_per_frame": list[float],
                }
              }
            }

    current_frame : int
        Zero-based frame index to render.
    trail_length : int
        Number of previous frames shown as a fading trail.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    overlay = img.copy()  # for semi-transparent elements

    object_tracks = track_data.get("object_tracks", {})
    if not object_tracks:
        return img

    legend_lines: List[Tuple[str, Tuple[int, int, int]]] = []

    for obj_idx, (track_key, obj_data) in enumerate(sorted(object_tracks.items())):
        label = str(obj_data.get("label", track_key))
        colour = _colour_for_idx(obj_idx)
        # Slightly brighter version for the current-frame dot
        bright = tuple(min(255, c + 60) for c in colour)

        tracks = obj_data.get("tracks", [])       # [T][N][2]
        visibility = obj_data.get("visibility", [])  # [T][N]
        seed_bbox = obj_data.get("seed_bbox", [])
        n_pts = obj_data.get("num_points", 0)
        mean_disp = obj_data.get("mean_displacement_per_frame", [])

        T = len(tracks)
        if T == 0 or current_frame >= T:
            continue

        # Draw seed bbox (dashed-style: thin rectangle)
        if seed_bbox and len(seed_bbox) >= 4:
            bx1, by1, bx2, by2 = [int(v) for v in seed_bbox[:4]]
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), colour, 1)
            cv2.putText(
                overlay, label, (bx1, by1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1,
            )

        # Determine trail window
        t_start = max(0, current_frame - trail_length)

        cur_points = tracks[current_frame]   # [N][2]
        cur_vis = visibility[current_frame] if current_frame < len(visibility) else [True] * len(cur_points)

        # Draw trails: iterate over each tracked point
        N = len(cur_points)
        for pi in range(N):
            # Collect trail coordinates for this point
            trail_pts: List[Tuple[int, int]] = []
            for t in range(t_start, current_frame + 1):
                if t >= T:
                    break
                pt = tracks[t][pi] if pi < len(tracks[t]) else None
                vis = visibility[t][pi] if (t < len(visibility) and pi < len(visibility[t])) else False
                if pt is not None and vis:
                    trail_pts.append((int(pt[0]), int(pt[1])))
                else:
                    trail_pts.append(None)

            # Draw connecting lines with fading alpha
            valid_segments = []
            for i in range(1, len(trail_pts)):
                if trail_pts[i - 1] is not None and trail_pts[i] is not None:
                    valid_segments.append((trail_pts[i - 1], trail_pts[i], i))

            for pt_a, pt_b, seg_idx in valid_segments:
                alpha = seg_idx / len(trail_pts)
                thickness = max(1, int(alpha * 2))
                # Fade colour toward dark
                fade = (
                    int(colour[0] * alpha),
                    int(colour[1] * alpha),
                    int(colour[2] * alpha),
                )
                cv2.line(overlay, pt_a, pt_b, fade, thickness)

            # Draw current point as a filled circle (if visible)
            is_vis = cur_vis[pi] if pi < len(cur_vis) else False
            if is_vis and pi < len(cur_points):
                cx, cy = int(cur_points[pi][0]), int(cur_points[pi][1])
                cv2.circle(overlay, (cx, cy), 3, bright, -1)
                cv2.circle(overlay, (cx, cy), 3, (255, 255, 255), 1)

        # Legend entry
        avg_disp = (
            f"{mean_disp[current_frame - 1]:.1f}px"
            if mean_disp and 0 < current_frame <= len(mean_disp)
            else "—"
        )
        vis_count = sum(
            1 for v in (cur_vis if cur_vis else [])
            if (isinstance(v, bool) and v) or (not isinstance(v, bool) and v)
        )
        legend_lines.append((
            f"{label}: {vis_count}/{n_pts}pts  Δ{avg_disp}",
            colour,
        ))

    # Blend overlay (trails / seed boxes)
    img = cv2.addWeighted(overlay, 0.8, img, 0.2, 0)

    # Draw legend in top-left
    y_off = 18
    for text, colour in legend_lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (6, y_off - th - 2), (12 + tw, y_off + 4), (0, 0, 0), -1)
        cv2.putText(
            img, text, (8, y_off),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1,
        )
        y_off += th + 10

    # Frame counter in bottom-right
    h, w = img.shape[:2]
    frame_text = f"frame {current_frame}"
    cv2.putText(
        img, frame_text, (w - 120, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
    )

    return img


def draw_scene_flow(
    frame: np.ndarray,
    scene_flow_map: np.ndarray,
    detections: Optional[List[Dict[str, Any]]] = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """Visualise a 3D scene-flow map beside the frame, with per-object arrows.

    The scene-flow magnitude (‖Δx, Δy, Δz‖) is colourised and shown
    side-by-side with the source frame; in-plane (Δx, Δy) arrows are drawn
    per detected object on the colourised panel.

    Parameters
    ----------
    frame : np.ndarray
        Source frame (H, W, 3) uint8.
    scene_flow_map : np.ndarray
        Scene flow (Hm, Wm, 3) — per-pixel 3D motion.
    detections : list of dict, optional
        Object detections (source-pixel ``bbox_2d``) for arrow overlay.
    alpha : float
        Unused (kept for signature symmetry with ``overlay_depth_colormap``).

    Returns
    -------
    np.ndarray
        Side-by-side image (H, W*2, 3) uint8 RGB.
    """
    h, w = frame.shape[:2]

    # Colourise 3D magnitude
    mag = np.linalg.norm(scene_flow_map, axis=2)
    m_min, m_max = float(np.min(mag)), float(np.max(mag))
    if m_max - m_min > 1e-6:
        m_norm = ((mag - m_min) / (m_max - m_min) * 255).astype(np.uint8)
    else:
        m_norm = np.zeros_like(mag, dtype=np.uint8)
    colour = cv2.applyColorMap(m_norm, cv2.COLORMAP_TURBO)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    if colour.shape[:2] != (h, w):
        colour = cv2.resize(colour, (w, h))

    # Per-object in-plane flow arrows on the colour panel
    mH, mW = scene_flow_map.shape[:2]
    for det in detections or []:
        bbox = det.get("bbox_2d", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        # Sample mean in-plane flow inside bbox (map coords)
        mx1 = max(0, int(x1 * mW / w)); mx2 = min(mW, int(x2 * mW / w))
        my1 = max(0, int(y1 * mH / h)); my2 = min(mH, int(y2 * mH / h))
        if mx2 <= mx1 or my2 <= my1:
            continue
        region = scene_flow_map[my1:my2, mx1:mx2, :2]
        dx, dy = region.mean(axis=(0, 1))
        scale = 3.0
        cv2.arrowedLine(
            colour, (cx, cy),
            (int(cx + dx * scale), int(cy + dy * scale)),
            (255, 255, 255), 2, tipLength=0.3,
        )

    return np.concatenate([frame, colour], axis=1)


def draw_clip_overlay(
    frame: np.ndarray,
    embedding: np.ndarray,
    frame_idx: int,
    adjacent_cosine: Optional[float] = None,
) -> np.ndarray:
    """Overlay CLIP feature diagnostics on a frame.

    Draws a compact bar strip of the first embedding dimensions plus a
    text line with the embedding dimensionality and (optionally) the
    cosine similarity to the previous frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    embedding : np.ndarray
        This frame's CLIP embedding (D,).
    frame_idx : int
        Frame index.
    adjacent_cosine : float, optional
        Cosine similarity to the previous frame's embedding.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    h, w = img.shape[:2]

    text = f"CLIP ViT-L/14  dim={len(embedding)}  frame={frame_idx}"
    if adjacent_cosine is not None:
        text += f"  cos(prev)={adjacent_cosine:.3f}"
    cv2.rectangle(img, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(
        img, text, (8, 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
    )

    # Bar strip of the first K dims along the bottom
    k = min(64, len(embedding))
    if k > 0:
        strip_h = 30
        bar_w = max(1, w // k)
        vals = embedding[:k]
        vmax = float(np.max(np.abs(vals))) or 1.0
        y0 = h - 2
        for i in range(k):
            bar_len = int(abs(vals[i]) / vmax * strip_h)
            colour = _colour_for_idx(i)
            cv2.rectangle(
                img, (i * bar_w, y0 - bar_len), ((i + 1) * bar_w - 1, y0),
                colour, -1,
            )

    return img


def draw_obb_wireframe(
    frame: np.ndarray,
    obbs: List[Dict[str, Any]],
    intrinsics: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw projected 3D OBB wireframes on a frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    obbs : list of dict
        OBB dicts with ``center``, ``extents``, ``rotation``, ``label``.
    intrinsics : np.ndarray or None
        3x3 camera intrinsic matrix. If None, uses a default projection.

    Returns
    -------
    np.ndarray
        Annotated image with wireframes.
    """
    img = frame.copy()
    h, w = img.shape[:2]

    if intrinsics is None:
        # Default intrinsics (approximate)
        fx = fy = w
        cx, cy = w / 2, h / 2
        intrinsics = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ])

    for i, obb in enumerate(obbs):
        center = np.array(obb.get("center", [0, 0, 1]))
        extents = np.array(obb.get("extents", [0.1, 0.1, 0.1]))
        label = obb.get("label", "")
        colour = _colour_for_idx(i)

        # 8 corners of the OBB
        dx, dy, dz = extents / 2.0
        corners_local = np.array([
            [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
            [-dx, -dy, dz], [dx, -dy, dz], [dx, dy, dz], [-dx, dy, dz],
        ])
        corners_cam = corners_local + center  # simplified (identity rotation)

        # Project to 2D
        pts_2d = []
        for c in corners_cam:
            if c[2] <= 0:
                pts_2d.append(None)
                continue
            p = intrinsics @ c
            pts_2d.append((int(p[0] / p[2]), int(p[1] / p[2])))

        # Draw edges of the box
        edges_3d = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # front face
            (4, 5), (5, 6), (6, 7), (7, 4),  # back face
            (0, 4), (1, 5), (2, 6), (3, 7),  # connecting edges
        ]
        for a, b in edges_3d:
            if pts_2d[a] is not None and pts_2d[b] is not None:
                cv2.line(img, pts_2d[a], pts_2d[b], colour, 1)

        # Label at projected center
        if center[2] > 0:
            p = intrinsics @ center
            cx_2d, cy_2d = int(p[0] / p[2]), int(p[1] / p[2])
            cv2.putText(
                img, label, (cx_2d, cy_2d - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1,
            )

    return img


def draw_gravity_arrow(
    frame: np.ndarray,
    gravity: List[float],
    position: Tuple[int, int] = (50, 50),
    arrow_length: int = 60,
) -> np.ndarray:
    """Draw a gravity direction arrow indicator on the frame.

    Parameters
    ----------
    frame : np.ndarray
        Input image (H, W, 3) uint8.
    gravity : list of float
        3D gravity vector [gx, gy, gz].
    position : tuple of int
        Start position for the arrow.
    arrow_length : int
        Arrow length in pixels.

    Returns
    -------
    np.ndarray
        Annotated image.
    """
    img = frame.copy()
    gx, gy, gz = gravity[:3]

    # Project to 2D (ignore z for visualisation)
    norm_2d = np.sqrt(gx**2 + gy**2)
    if norm_2d < 1e-6:
        return img

    dx = int(gx / norm_2d * arrow_length)
    dy = int(gy / norm_2d * arrow_length)

    cv2.arrowedLine(
        img, position, (position[0] + dx, position[1] + dy),
        (255, 0, 0), 2, tipLength=0.3,
    )
    cv2.putText(
        img, "gravity", (position[0] + dx + 5, position[1] + dy),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1,
    )
    return img


def get_video_fps(video_path: str) -> float:
    """Get the FPS of a video file.

    Parameters
    ----------
    video_path : str
        Path to the video file.

    Returns
    -------
    float
        Frames per second. Falls back to 30.0 on failure.
    """
    try:
        import decord
        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(video_path)
        return float(vr.get_avg_fps())
    except Exception:
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            return fps if fps > 0 else 30.0
        except Exception:
            return 30.0
