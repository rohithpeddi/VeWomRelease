"""
Module scores — per-tool pairwise matching scores for a video pair.

Regroups the paired metrics computed by the axis modules (A–E) by the
perception *module* that produced the underlying data, so each tool yields
one compact matching score in [0, 1]:

- ``optical_flow``      : flow consistency + global motion ratio (MEMFOF)
- ``scene_flow``        : 3D scene-flow agreement
- ``point_tracks``      : CoTracker track similarity + visibility agreement
- ``motion``            : motion-profile correlation (motion_estimator)
- ``camera``            : camera trajectory agreement (DA3 poses)
- ``pose``              : human pose fidelity (VitPose)
- ``objects``           : presence F1 + geometric agreement (SAM3 detections)
- ``materials``         : material property agreement
- ``size_3d``           : fused OBB volume agreement (BoxerNet)
- ``scene_graph``       : scene-graph triple F1
- ``spatial_relations`` : RCC-8 per-frame agreement
- ``contact_events``    : contact event recall + onset timing
- ``clip_semantic``     : CLIP trajectory similarity + divergence horizon
- ``captions``          : video/frame caption + action keyword agreement
- ``vbench``            : per-dimension quality retention (gen vs orig)

The point is storage: once these scores are computed for a pair, the heavy
raw tool outputs (per-frame depth ``.npy``, CLIP feature matrices, mask
RLEs, viz PNGs) are no longer needed and can be pruned with
:func:`prune_heavy_artifacts`.

CAUTION before pruning:
- ``depth_maps/*.npy`` are consumed by pipeline steps 4 (BoxerNet) and 13
  (scene flow) — prune only after the tool pipeline has fully finished.
- ``clip_features/`` and the full caches are consumed by
  ``evaluation.run_scoring`` (axes A–I) — prune only when you no longer
  need to (re)run full axis scoring for that cache dir. Originals in
  particular are reused against every generation setting/iteration.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evaluation.scoring import (
    axis_a_quality,
    axis_b_semantic,
    axis_c_entity,
    axis_d_dynamics,
    axis_e_relational,
    axis_j_pixel,
    axis_k_vjepa,
)
from evaluation.scoring.common import safe_mean
from evaluation.scoring.context import VideoPairContext

logger = logging.getLogger(__name__)

# Module → [(axis, metric_name), ...]. Axis letters name the compute
# function that produces the metric; regrouping is by source tool.
MODULE_METRICS: Dict[str, List[Tuple[str, str]]] = {
    "optical_flow": [
        ("D", "flow_consistency"),
        ("D", "global_motion_ratio"),
        ("D", "flow_angular_error"),
        ("D", "flow_magnitude_ratio"),
    ],
    "scene_flow": [
        ("D", "scene_flow_agreement"),
        ("D", "scene_flow_epe"),
        ("D", "scene_flow_angular"),
    ],
    "point_tracks": [
        ("D", "track_similarity"),
        ("C", "visibility_agreement"),
        ("D", "ade_2d"),
        ("D", "fde_2d"),
    ],
    "motion": [
        ("D", "motion_profile_correlation"),
        ("D", "speed_mae"),
        ("D", "accel_mae"),
        ("D", "jerk_ratio"),
        ("D", "path_length_ratio"),
    ],
    "camera": [("D", "camera_agreement"), ("D", "camera_rotation_geodesic")],
    "pose": [("D", "pose_fidelity"), ("D", "pose_pck"), ("D", "pose_oks")],
    "objects": [
        ("C", "object_presence_f1"),
        ("C", "geometric_agreement"),
        ("C", "instance_iou"),
        ("C", "count_mae"),
    ],
    "materials": [("C", "material_agreement")],
    "size_3d": [("C", "size_3d_agreement")],
    "scene_graph": [("E", "scene_graph_triple_f1"), ("E", "scene_graph_vlm_f1")],
    "spatial_relations": [
        ("E", "rcc8_frame_agreement"),
        ("E", "event_order_score"),
    ],
    "contact_events": [
        ("E", "contact_event_score"),
        ("E", "contact_f1"),
        ("E", "contact_duration_iou"),
    ],
    "clip_semantic": [
        ("B", "clip_trajectory_similarity"),
        ("B", "divergence_horizon"),
        ("B", "clip_horizon_auc"),
    ],
    "captions": [
        ("B", "video_caption_agreement"),
        ("B", "frame_caption_agreement"),
        ("B", "action_keyword_overlap"),
    ],
    "vbench": [("A", "quality_retention")],
    "pixel_metrics": [
        ("J", "lpips_future"),
        ("J", "ssim_future"),
        ("J", "tlp_ratio"),
        ("J", "boundary_lpips"),
    ],
    "vjepa2": [
        ("K", "vjepa2_similarity"),
        ("K", "vjepa2_global_distance"),
        ("K", "vjepa2_horizon_auc"),
    ],
}

_AXIS_COMPUTE = {
    "A": axis_a_quality.compute,
    "B": axis_b_semantic.compute,
    "C": axis_c_entity.compute,
    "D": axis_d_dynamics.compute,
    "E": axis_e_relational.compute,
    "J": axis_j_pixel.compute,
    "K": axis_k_vjepa.compute,
}


def compute_module_scores(
    ctx: VideoPairContext, include_details: bool = True
) -> Dict[str, Any]:
    """Per-module matching scores for one (original, generated) pair.

    Returns ``{module: {"score": float|None, "metrics": {...}}}`` where the
    module score is the unweighted mean of its available metric scores and
    ``metrics`` carries the full metric entries for diagnostics (omitted
    when *include_details* is False).
    """
    needed_axes = {axis for pairs in MODULE_METRICS.values() for axis, _ in pairs}
    axes: Dict[str, Dict[str, Any]] = {}
    for axis in sorted(needed_axes):
        try:
            axes[axis] = _AXIS_COMPUTE[axis](ctx)
        except Exception:
            logger.exception("Axis %s failed for %s — its metrics are skipped.",
                             axis, ctx.stem)
            axes[axis] = {}

    modules: Dict[str, Any] = {}
    for module, metric_refs in MODULE_METRICS.items():
        entries: Dict[str, Any] = {}
        scores: List[float] = []
        for axis, mname in metric_refs:
            entry = axes.get(axis, {}).get(mname)
            if not isinstance(entry, dict):
                continue
            entries[mname] = entry
            if entry.get("score") is not None:
                scores.append(float(entry["score"]))
        result: Dict[str, Any] = {
            "score": safe_mean(scores),
            "num_metrics": len(scores),
        }
        if include_details:
            result["metrics"] = entries
        modules[module] = result
    return modules


# ---------------------------------------------------------------------------
# Heavy-artifact pruning
# ---------------------------------------------------------------------------

# Subdirectories of a per-video cache dir that dominate its size and are
# not needed once (module) scores have been computed.
HEAVY_DIRS = ("depth_maps", "clip_features", "vjepa2_features", "viz")


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _strip_mask_rle(video_dir: Path) -> int:
    """Remove per-detection ``mask_rle`` payloads from object_detector.json.

    Returns the number of bytes saved (0 when nothing changed).
    """
    det_path = video_dir / "object_detector.json"
    if not det_path.exists():
        return 0
    try:
        before = det_path.stat().st_size
        with open(det_path, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
    except (json.JSONDecodeError, OSError):
        return 0
    frame_dets = (wrapper.get("data", {}) or {}).get("frame_detections", {}) or {}
    stripped = False
    for dets in frame_dets.values():
        for det in dets or []:
            if isinstance(det, dict) and det.pop("mask_rle", None) is not None:
                stripped = True
    if not stripped:
        return 0
    with open(det_path, "w", encoding="utf-8") as f:
        json.dump(wrapper, f, indent=2, default=str)
    return max(0, before - det_path.stat().st_size)


def prune_heavy_artifacts(video_dir: Path) -> int:
    """Delete heavy raw artifacts from one per-video cache directory.

    Removes ``depth_maps/``, ``clip_features/`` and ``viz/`` and strips
    ``mask_rle`` payloads from ``object_detector.json``. The compact tool
    JSONs (tracks, flow time series, graphs, captions, vbench, ...) are
    kept, so full axis scoring remains mostly possible — only CLIP-based
    metrics and re-runs of depth-dependent pipeline steps are lost.

    Returns the number of bytes freed.
    """
    freed = 0
    for name in HEAVY_DIRS:
        sub = video_dir / name
        if sub.is_dir():
            freed += _dir_size(sub)
            shutil.rmtree(str(sub), ignore_errors=True)
    freed += _strip_mask_rle(video_dir)
    return freed
