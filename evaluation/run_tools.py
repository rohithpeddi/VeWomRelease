"""
run_tools — Sequential batch runner for the perception tool pipeline.

Loads each model one at a time, processes ALL videos, saves outputs to
the cache directory, then unloads the model before moving to the next.

Usage:
    python -m evaluation.run_tools --video-dir /path/to/videos --dataset assembly
    python -m evaluation.run_tools --video-dir /path/to/videos --dataset assembly --cache-dir ~/.cache/video_eval
    python -m evaluation.run_tools --video-dir /path/to/videos --dataset oops --steps 1,2,3
    python -m evaluation.run_tools --video-dir /path/to/videos --dataset assembly --suffix original
    python -m evaluation.run_tools --video-dir /path/to/videos --dataset assembly --suffix gen --iteration 3
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import os
import random
import re
import json
import logging
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from tqdm import tqdm

import numpy as np
import torch
from PIL import Image

from configs import get_parallel_config, load_base_config, set_config_path
from evaluation.tools.backends.boxer_backend import BoxerNetBackend
from evaluation.tools.backends.cotracker_backend import CoTrackerBackend
from evaluation.tools.backends.clip_backend import CLIPBackend
from evaluation.tools.backends.sceneflow_backend import SceneFlowBackend
from evaluation.tools.backends.depth_backend import DepthAnythingV3Backend
from evaluation.tools.backends.gpu_dispatcher import GPUDispatcher, _step_parallel_enabled
from evaluation.tools.backends.memfof_backend import MEMFOFBackend
from evaluation.tools.backends.sam3_backend import SAM3Backend, _load_video_frames, track_videos_parallel
from evaluation.tools.frame_sampling import (
    get_frame_interval, get_frame_skip, set_frame_skip,
)
from evaluation.tools.backends.vitpose_backend import VitPoseBackend
from evaluation.tools.backends.vlm_backend import VLMBackend
from evaluation.tools.parallel_workers import (
    VideoLogger, depth_worker, vitpose_worker,
    cotracker_worker, memfof_worker, sam3_worker,
    scene_flow_worker, clip_worker, vjepa2_worker,
)
from evaluation.tools.contact_detector import ContactDetectorTool
from evaluation.tools.frame_captioner import (
    build_frame_caption_prompt, parse_frame_caption,
    render_caption_overlay, load_grounding_context,
)
from evaluation.tools.material_classifier import MaterialClassifierTool
from evaluation.tools.motion_estimator import MotionEstimatorTool
from evaluation.tools.point_tracker import PointTrackerTool
from evaluation.tools.optical_flow_estimator import OpticalFlowEstimatorTool
from evaluation.tools.scene_flow_estimator import SceneFlowEstimatorTool
from evaluation.tools.clip_extractor import CLIPExtractorTool
from evaluation.tools.vbench_consistency import VBenchConsistencyTool
from evaluation.tools.vbench_motion import VBenchMotionTool
from evaluation.tools.vbench_quality import VBenchQualityTool
from evaluation.tools.vbench_alignment import VBenchAlignmentTool
from evaluation.tools.vbench_semantic import VBenchSemanticTool
from evaluation.tools.vbench_prompts import VBenchPromptResolver
from evaluation.tools.discovery_union import ALWAYS_PROMPTS_ENV, DISCOVERY_UNION_ENV, augment_prompts
from evaluation.tools.scene_graph_builder import SceneGraphBuilderTool
from evaluation.tools.spatial_relation import SpatialRelationTool
from evaluation.tools.video_captioner import (
    build_video_caption_prompt, parse_video_caption,
    render_video_caption_grid, load_motion_context,
)
from evaluation.tools.viz_utils import (
    load_viz_config, should_visualise, save_viz_frame, get_video_fps,
    draw_bboxes, draw_bboxes_and_masks, draw_text_labels,
    overlay_depth_colormap, draw_skeleton,
    draw_scene_graph, draw_flow_arrows, draw_cotracker_tracks, draw_obb_wireframe,
    draw_gravity_arrow, draw_scene_flow, draw_clip_overlay,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global log file path — set by setup_pipeline_logging(), propagated to GPU workers
_GLOBAL_LOG_FILE: Optional[Path] = None


def setup_pipeline_logging(cache_dir: Path) -> Path:
    """Configure a persistent pipeline log file alongside console output.

    Creates ``<cache_dir>/logs/pipeline_<timestamp>.log``.
    Per-video logs are handled by ``VideoLogger`` in each worker.

    Returns
    -------
    Path
        Path to the global log file.
    """
    global _GLOBAL_LOG_FILE

    log_dir = cache_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"

    file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s (pid=%(process)d): %(message)s"
    ))
    logging.getLogger().addHandler(file_handler)

    _GLOBAL_LOG_FILE = log_file
    logger.info("Pipeline log file: %s", log_file)
    return log_file


def _discover_videos(video_dir: Path) -> List[Path]:
    """Find all video files in a directory."""
    extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv"}
    videos = []
    for ext in extensions:
        videos.extend(video_dir.glob(f"*{ext}"))
        videos.extend(video_dir.glob(f"**/*{ext}"))
    # Deduplicate and sort
    return sorted(set(videos))


# Global suffix state — set from CLI args before pipeline runs
_VIDEO_SUFFIX: str = ""


def set_video_suffix(suffix: str, iteration: int = 0) -> None:
    """Set the global video ID suffix for this pipeline run."""
    global _VIDEO_SUFFIX
    if suffix == "original":
        _VIDEO_SUFFIX = "_original"
    elif suffix == "gen":
        _VIDEO_SUFFIX = f"_gen_{iteration}"
    else:
        _VIDEO_SUFFIX = ""
    if _VIDEO_SUFFIX:
        os.environ["VIDEO_EVAL_ID_SUFFIX"] = _VIDEO_SUFFIX
    else:
        os.environ.pop("VIDEO_EVAL_ID_SUFFIX", None)


def _video_id(video_path: Path) -> str:
    """Derive a cache-safe video ID with optional suffix."""
    h = hashlib.md5(str(video_path.resolve()).encode()).hexdigest()[:8]
    return f"{video_path.stem}_{h}{_VIDEO_SUFFIX}"


def _is_cached(cache_dir: Path, video_path: Path, cache_name: str) -> bool:
    """Check if a valid (non-empty, parseable) cache file exists for a video.

    Returns *False* for missing, 0-byte, unparseable, or empty-data files,
    which causes the pipeline step to re-run for this video.
    """
    vid = _video_id(video_path)
    cache_file = cache_dir / vid / f"{cache_name}.json"
    if not cache_file.exists():
        return False
    try:
        if cache_file.stat().st_size == 0:
            logger.warning(
                "Empty cache file detected (0 bytes), treating as uncached: %s",
                cache_file,
            )
            return False
        with open(cache_file, "r", encoding="utf-8") as f:
            content = json.load(f)
        if not isinstance(content, dict):
            logger.warning(
                "Cache file is not a JSON dict, treating as uncached: %s",
                cache_file,
            )
            return False
        # ToolResult-wrapped format: check "data" is non-empty
        if "data" in content:
            data = content["data"]
            if not isinstance(data, dict) or len(data) == 0:
                logger.warning(
                    "Cache file has empty 'data' dict, treating as uncached: %s",
                    cache_file,
                )
                return False
        else:
            # Raw format (vlm_discovery, boxer_3d_obbs): must have content
            if len(content) == 0:
                logger.warning(
                    "Cache file is an empty JSON dict, treating as uncached: %s",
                    cache_file,
                )
                return False
        return True
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
        logger.warning(
            "Corrupt/unreadable cache file, treating as uncached: %s (%s)",
            cache_file, e,
        )
        return False


def _has_viz(cache_dir: Path, video_path: Path, viz_name: str) -> bool:
    """Check if visualisation PNGs already exist for a video/step."""
    vid = _video_id(video_path)
    viz_dir = cache_dir / vid / "viz" / viz_name
    if not viz_dir.is_dir():
        return False
    return any(viz_dir.glob("*.png"))


def _save_cache(
    cache_dir: Path, video_path: Path, cache_name: str, data: dict
) -> None:
    """Save structured data to the cache and log to per-video log file.

    Refuses to write if *data* is an empty dict — this prevents silent
    failures from persisting empty cache files that block re-processing.
    """
    if not isinstance(data, dict) or len(data) == 0:
        logger.warning(
            "Refusing to save empty cache for %s / %s — "
            "data is empty or not a dict. The step will retry on next run.",
            cache_name, video_path,
        )
        return

    vid = _video_id(video_path)
    cache_file = cache_dir / vid / f"{cache_name}.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Cached %s → %s", cache_name, cache_file)

    # Append to per-video log file
    _log_to_video(cache_dir, vid, f"Cached {cache_name}")


def _log_to_video(cache_dir: Path, video_id: str, message: str) -> None:
    """Append a timestamped log line to the per-video log file.

    Creates ``<cache_dir>/<video_id>/pipeline.log`` if it doesn't exist.
    """
    log_path = cache_dir / video_id / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(str(log_path), "a", encoding="utf-8") as f:
        f.write(f"{timestamp} [INFO] {message}\n")


# =========================================================================
# Force-clear caches
# =========================================================================

# Step → cache file basenames (without .json extension)
STEP_CACHE_NAMES: Dict[int, List[str]] = {
    1: ["vlm_discovery"],
    2: ["object_detector", "object_tracker"],
    3: ["depth_estimator"],
    4: ["boxer_3d_obbs"],
    5: ["vitpose_poses"],
    6: ["motion_estimator", "spatial_relation", "contact_detector", "scene_graph_builder"],
    7: ["material_classifier"],
    8: ["point_tracker"],
    9: ["optical_flow_estimator"],
    10: ["scene_graph_builder_vlm"],
    11: ["frame_captioner"],
    12: ["video_captioner"],
    13: ["scene_flow_estimator"],
    14: ["clip_extractor"],
    15: ["vbench_consistency"],
    16: ["vbench_quality"],
    17: ["vbench_alignment"],
    18: ["vbench_motion"],
    19: ["vbench_semantic", "vbench"],
    20: ["pixel_metrics"],
    21: ["vjepa2_extractor"],
    22: ["instance_appearance"],
}

# Step → viz subfolder names used by save_viz_frame
STEP_VIZ_NAMES: Dict[int, List[str]] = {
    1: ["vlm_discovery"],
    2: ["object_detector"],
    3: ["depth_estimator"],
    4: ["boxer_3d"],
    5: ["vitpose_poses"],
    6: ["scene_graph"],
    7: ["material_classifier"],
    8: ["point_tracker"],
    9: ["optical_flow"],
    10: ["scene_graph_vlm"],
    11: ["frame_captioner"],
    12: ["video_captioner"],
    13: ["scene_flow"],
    14: ["clip_extractor"],
}


def _force_clear_caches(
    step_nums: List[int],
    videos: List[Path],
    cache_dir: Path,
) -> None:
    """Delete cache files for the given steps so they re-run from scratch."""
    import shutil

    cache_names: List[str] = []
    viz_names: List[str] = []
    for s in step_nums:
        cache_names.extend(STEP_CACHE_NAMES.get(s, []))
        viz_names.extend(STEP_VIZ_NAMES.get(s, []))

    deleted = 0
    for video_path in videos:
        vid = _video_id(video_path)
        vid_dir = cache_dir / vid
        if not vid_dir.exists():
            continue
        # Delete JSON caches
        for cn in cache_names:
            cache_file = vid_dir / f"{cn}.json"
            if cache_file.exists():
                cache_file.unlink()
                deleted += 1
        # Delete viz subfolders
        for vn in viz_names:
            viz_dir = vid_dir / "viz" / vn
            if viz_dir.exists():
                shutil.rmtree(str(viz_dir), ignore_errors=True)
                deleted += 1

    logger.info(
        "Force-cleared %d cache/viz entries for steps %s across %d videos.",
        deleted, step_nums, len(videos),
    )


# =========================================================================
# Picklable helpers for multi-GPU dispatch (lambdas cannot be pickled by
# the ``spawn`` start method, so we define them at module level).
# =========================================================================


def _str_key(v: Any) -> str:
    """Convert a work item to its string key (replaces ``lambda v: str(v)``)."""
    return str(v)


def _make_depth_backend(gpu_id: int) -> "DepthAnythingV3Backend":
    return DepthAnythingV3Backend(device=f"cuda:{gpu_id}")


def _make_vitpose_backend(gpu_id: int) -> "VitPoseBackend":
    return VitPoseBackend(device=f"cuda:{gpu_id}")


def _make_cotracker_backend(gpu_id: int) -> "CoTrackerBackend":
    return CoTrackerBackend(device=f"cuda:{gpu_id}")


def _make_memfof_backend(gpu_id: int) -> "MEMFOFBackend":
    return MEMFOFBackend(device=f"cuda:{gpu_id}")


def _make_sceneflow_backend(gpu_id: int) -> "SceneFlowBackend":
    return SceneFlowBackend(device=f"cuda:{gpu_id}")


def _make_clip_backend(gpu_id: int) -> "CLIPBackend":
    return CLIPBackend(device=f"cuda:{gpu_id}")


def _make_vjepa2_backend(gpu_id: int):
    from evaluation.tools.backends.vjepa2_backend import VJEPA2Backend
    return VJEPA2Backend(device=f"cuda:{gpu_id}")


# =========================================================================
# Pipeline Steps
# =========================================================================



def step1_vlm_discovery(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
    vlm: Optional["VLMBackend"] = None,
) -> None:
    """Step 1: Object discovery via VLM (config-driven model selection).

    Processes every sampled frame (all frames unless ``--frame-skip`` is
    set) by chunking them into groups of
    ``pipeline.vlm_discovery_num_frames`` and querying the VLM per chunk.
    Saves per-frame object lists and a global unique objects list.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vlm_discovery")]
    if not todo:
        logger.info("Step 1: All %d videos already cached \u2014 skipping.", len(videos))
        return

    logger.info("Step 1: VLM Discovery \u2014 %d/%d videos to process", len(todo), len(videos))

    owns_vlm = vlm is None
    if owns_vlm:
        vlm = VLMBackend.from_config()
        vlm.load()

    viz_cfg = load_viz_config()
    target_fps = viz_cfg["fps"]

    # Read VLM discovery chunk size from config
    cfg = load_base_config()
    pipeline_cfg = cfg.get("pipeline") or {}
    chunk_size = pipeline_cfg["vlm_discovery_num_frames"]
    logger.info("  VLM discovery chunk size: %d frames per query", chunk_size)

    try:
        for video_path in tqdm(todo, desc="  Step 1 \u00b7 VLM Discovery", unit="video"):
            vid = _video_id(video_path)
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = get_video_fps(str(video_path))

            if total_frames == 0:
                logger.warning("No frames in %s", video_path)
                cap.release()
                continue

            # Process every sampled frame (global frame skip) in chunks of
            # chunk_size. Cache keys are NATIVE frame indices (so decimated
            # keys exist only at multiples of the frame interval).
            interval = get_frame_interval()
            all_unique_objects: set = set()
            frame_objects: Dict[str, List[str]] = {}
            chunk_frames: List[Image.Image] = []
            chunk_indices: List[int] = []
            num_sampled = 0

            def _flush_discovery_chunk() -> None:
                objects = vlm.discover_objects_from_frames(chunk_frames)
                all_unique_objects.update(objects)
                # Assign discovered objects to each frame in the chunk
                for ci in chunk_indices:
                    frame_objects[str(ci)] = objects
                chunk_frames.clear()
                chunk_indices.clear()

            for fi in range(total_frames):
                ret, bgr = cap.read()
                if not ret:
                    break
                if fi % interval:
                    continue  # skipped by --frame-skip
                frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                chunk_frames.append(Image.fromarray(frame_rgb))
                chunk_indices.append(fi)  # native frame index
                num_sampled += 1

                if len(chunk_frames) >= chunk_size:
                    _flush_discovery_chunk()

            if chunk_frames:
                _flush_discovery_chunk()

            cap.release()

            unique_objects = sorted(all_unique_objects)
            logger.info(
                "  %s: %d unique objects across %d/%d frames",
                video_path.name, len(unique_objects), num_sampled, total_frames,
            )

            _save_cache(cache_dir, video_path, "vlm_discovery", {
                "objects": unique_objects,
                "frame_objects": frame_objects,
                "num_frames": total_frames,
                "num_frames_sampled": num_sampled,
                "frame_interval": interval,
            })

            # Visualisation: overlay object names on sampled frames (at target FPS)
            if viz_enabled and unique_objects:
                _wanted = [fi for fi in range(0, total_frames, interval)
                           if should_visualise(fi, video_fps, target_fps)]
                _frames = _read_native_frames(video_path, _wanted)
                for fi in sorted(_frames):
                    # Show per-frame objects for this frame
                    labels = frame_objects.get(str(fi), unique_objects)
                    viz_img = draw_text_labels(_frames[fi], labels)
                    save_viz_frame(cache_dir, vid, "vlm_discovery", fi, viz_img)
    finally:
        if owns_vlm:
            vlm.unload()


_VIDEO_GEOMETRY_CACHE: Dict[str, Dict] = {}


def _video_geometry(video_path: Path) -> Dict:
    """Probe (once per video per run) width/height/fps of a video file.

    Recorded in every tool cache's metadata so scoring can normalise
    pixel distances by the true image diagonal and locate the source
    video (pixel-metrics step) without re-probing.
    """
    key = str(video_path)
    if key in _VIDEO_GEOMETRY_CACHE:
        return _VIDEO_GEOMETRY_CACHE[key]
    geom: Dict = {}
    try:
        cap = cv2.VideoCapture(key)
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap.release()
        if w > 0 and h > 0:
            geom = {"width": w, "height": h}
            if fps > 0:
                geom["fps"] = round(fps, 3)
    except Exception as e:  # pragma: no cover - probe is best-effort
        logger.warning("Video geometry probe failed for %s: %s", key, e)
    geom["video_path"] = key
    _VIDEO_GEOMETRY_CACHE[key] = geom
    return geom


def _mirror_align_sidecar(cache_dir: Path, video_path: Path) -> None:
    """Copy a generation ``{stem}.align.json`` sidecar into the cache dir.

    Written once as ``<cache_dir>/<video_id>/alignment.json`` so scoring
    can recover the comparison mode / context offset without access to the
    generation outputs.
    """
    sidecar = video_path.parent / (video_path.stem + ".align.json")
    if not sidecar.exists():
        return
    target = cache_dir / _video_id(video_path) / "alignment.json"
    if target.exists():
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            sidecar.read_text(encoding="utf-8"), encoding="utf-8"
        )
        logger.info("Mirrored alignment sidecar → %s", target)
    except OSError as e:
        logger.warning("Failed to mirror alignment sidecar %s: %s", sidecar, e)


def _save_tool_cache(
    cache_dir: Path, video_path: Path, tool_name: str, data: dict,
    metadata: Optional[Dict] = None,
) -> None:
    """Save data in the ToolResult wrapper format the tool layer expects.

    Writes ``<cache_dir>/<video_id>/<tool_name>.json`` with the structure::

        {"tool_name": ..., "video_id": ..., "data": {...}, "metadata": {...}}

    Refuses to write if *data* is empty — prevents silent failures from
    persisting hollow cache files.
    """
    if not isinstance(data, dict) or len(data) == 0:
        logger.warning(
            "Refusing to save empty tool cache for %s / %s — "
            "data payload is empty. The step will retry on next run.",
            tool_name, video_path,
        )
        return

    vid = _video_id(video_path)
    meta = dict(metadata or {})
    # Record the temporal sampling used so consumers (scoring, sync, etc.)
    # can map sampled positions back to native frame indices/time.
    meta.setdefault("frame_skip", get_frame_skip())
    meta.setdefault("frame_interval", get_frame_interval())
    # Record source-video geometry (width/height/fps/path) for pixel
    # normalisation and the pixel-metrics step.
    for k, v in _video_geometry(video_path).items():
        meta.setdefault(k, v)
    wrapper = {
        "tool_name": tool_name,
        "video_id": vid,
        "data": data,
        "metadata": meta,
    }
    _save_cache(cache_dir, video_path, tool_name, wrapper)


def step2_sam3_detect_track(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 2: SAM3 detection + segmentation + tracking.

    Saves two tool-layer caches per video:
    - ``object_detector.json`` — per-frame detections
    - ``object_tracker.json`` — per-object tracks with occlusion info

    Processes and saves each video immediately (no batching) to avoid
    holding all results in memory and to produce output incrementally.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "object_detector")]
    if not todo:
        logger.info("Step 2: All %d videos already cached — skipping.", len(videos))
        return

    logger.info(
        "Step 2: SAM3 Detect+Track — %d/%d videos",
        len(todo), len(videos),
    )

    # Resolve model path once
    from evaluation.tools.backends.sam3_backend import SAM3Backend, get_model_dir
    model_path = str(get_model_dir() / SAM3Backend.LOCAL_DIR)
    backend = SAM3Backend(model_path=model_path, device="cuda:0")
    backend.load()

    try:
        for idx, video_path in enumerate(tqdm(todo, desc="  Step 2 · SAM3", unit="video")):
            vid = _video_id(video_path)

            # Resolve prompts from VLM discovery
            disc_path = cache_dir / vid / "vlm_discovery.json"
            if disc_path.exists():
                with open(disc_path) as f:
                    disc_wrapper = json.load(f)
                disc_data = (
                    disc_wrapper.get("data", disc_wrapper)
                    if isinstance(disc_wrapper, dict) else {}
                )
                prompts = disc_data.get("objects", ["object"])
            else:
                prompts = ["object"]
            prompts = augment_prompts(video_path, prompts)     # review 11: + the original's and the run's vocabulary

            logger.info(
                "  [%d/%d] Tracking '%s' with %d prompt(s): %s",
                idx + 1, len(todo), video_path.name, len(prompts), prompts,
            )

            # Track video
            try:
                track_result = backend.track_video(str(video_path), prompts)
            except Exception:
                logger.exception("  FAILED on '%s'", video_path)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue

            if track_result is None:
                logger.warning("  No result for %s — skipping.", video_path.name)
                continue

            logger.info(
                "  Got result for %s — num_frames=%d, num_tracks=%d",
                video_path.name,
                track_result.get("num_frames", 0),
                len(track_result.get("tracks", {})),
            )

            # -- Rescale frame indices to NATIVE frame numbers --
            # The SAM3 backend numbers frames by its (frame-skip decimated)
            # loading order; multiply by the interval so cache keys are
            # native frame indices.
            interval = get_frame_interval()
            tracks = track_result.get("tracks", {})
            num_sampled = track_result.get("num_frames", 0)
            if interval > 1:
                for track in tracks.values():
                    for traj_pt in track.get("trajectory", []):
                        traj_pt["frame"] = int(traj_pt.get("frame", 0)) * interval
            _cap = cv2.VideoCapture(str(video_path))
            num_frames = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or num_sampled * interval
            _cap.release()

            # -- Pivot tracking output into object_detector format --
            frame_detections: Dict[str, list] = {}
            unique_objects: set = set()

            for tid, track in tracks.items():
                label = track.get("label", f"object_{tid}")
                unique_objects.add(label)
                for traj_pt in track.get("trajectory", []):
                    fi = str(traj_pt.get("frame", 0))
                    if fi not in frame_detections:
                        frame_detections[fi] = []
                    if traj_pt.get("visible", True):
                        det_entry = {
                            "label": label,
                            "bbox_2d": traj_pt.get("bbox", [0, 0, 0, 0]),
                            "confidence": 1.0,
                            "mask_area_px": traj_pt.get("mask_area_px", 0),
                            "centroid": traj_pt.get("center", [0, 0]),
                        }
                        # Include mask RLE if available from tracker
                        if "mask_rle" in traj_pt:
                            det_entry["mask_rle"] = traj_pt["mask_rle"]
                        frame_detections[fi].append(det_entry)

            _save_tool_cache(cache_dir, video_path, "object_detector", {
                "num_frames": num_frames,
                "num_frames_sampled": num_sampled,
                "frame_detections": frame_detections,
                "unique_objects": sorted(unique_objects),
            }, metadata={"model": "SAM3-ViT-L", "source": "run_tools_step2"})

            logger.info(
                "  Saved object_detector.json: %d frames, %d objects",
                len(frame_detections), len(unique_objects),
            )

            # -- Build object_tracker format --
            enriched_tracks: Dict[str, dict] = {}
            occlusion_events: list = []
            for tid, track in tracks.items():
                label = track.get("label", f"object_{tid}")
                trajectory = track.get("trajectory", [])
                frames_visible = [
                    t["frame"] for t in trajectory if t.get("visible", True)
                ]
                frames_occluded = [
                    t["frame"] for t in trajectory if not t.get("visible", True)
                ]
                # Strip mask_rle from tracker cache to keep it compact
                compact_trajectory = []
                for t in trajectory:
                    entry = {k: v for k, v in t.items() if k != "mask_rle"}
                    compact_trajectory.append(entry)
                enriched_tracks[tid] = {
                    "label": label,
                    "frames_visible": sorted(frames_visible),
                    "frames_occluded": sorted(frames_occluded),
                    "trajectory": compact_trajectory,
                    "first_seen": min(frames_visible) if frames_visible else 0,
                    "last_seen": max(frames_visible) if frames_visible else 0,
                }
                # Derive occlusion events (contiguous occluded runs).
                # Native indices are spaced `interval` apart, so a run is
                # contiguous when consecutive entries differ by exactly it.
                if frames_occluded:
                    occ_sorted = sorted(frames_occluded)
                    start = occ_sorted[0]
                    for i in range(1, len(occ_sorted)):
                        if occ_sorted[i] != occ_sorted[i - 1] + interval:
                            occlusion_events.append({
                                "track_id": tid,
                                "start_frame": start,
                                "end_frame": occ_sorted[i - 1],
                            })
                            start = occ_sorted[i]
                    occlusion_events.append({
                        "track_id": tid,
                        "start_frame": start,
                        "end_frame": occ_sorted[-1],
                    })

            _save_tool_cache(cache_dir, video_path, "object_tracker", {
                "num_frames": num_frames,
                "num_frames_sampled": num_sampled,
                "tracks": enriched_tracks,
                "occlusion_events": occlusion_events,
            }, metadata={"model": "SAM3-ViT-L", "source": "run_tools_step2"})

            # Viz: draw bounding boxes + mask overlays on sampled frames.
            # frame_detections keys are stretched by `interval` (see the
            # rescale block above) — divide back to native indices for viz.
            if viz_enabled and frame_detections:
                viz_cfg = load_viz_config()
                target_fps = viz_cfg["fps"]
                video_fps = get_video_fps(str(video_path))
                _fd = _unstretch_frame_keys(frame_detections, interval)
                _wanted = [int(k) for k in _fd
                           if should_visualise(int(k), video_fps, target_fps)]
                _frames = _read_native_frames(video_path, _wanted)
                for fi in sorted(_frames):
                    dets = _fd.get(str(fi), [])
                    if dets:
                        viz_img = draw_bboxes_and_masks(_frames[fi], dets)
                        save_viz_frame(cache_dir, vid, "object_detector", fi, viz_img)

            # Free memory for this video before processing next
            del track_result, tracks, frame_detections, enriched_tracks
    finally:
        backend.unload()


def step3_depth_estimation(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 3: DA3 metric depth + camera pose estimation.

    Saves ``depth_estimator.json`` plus per-frame ``.npy`` depth maps
    in a ``depth_maps/`` subfolder.  Also saves normalised PNG
    visualisations at 1 FPS for quick inspection.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "depth_estimator")]
    if not todo:
        logger.info("Step 3: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 3: DA3 Depth — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step3"):
        # Multi-GPU data-parallel path
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_depth_backend,
            worker_fn=depth_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 3 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "depth_estimator",
                    result["data"], metadata=result["metadata"],
                )
    else:
        # Sequential single-GPU path (original logic)
        da3 = DepthAnythingV3Backend()
        da3.load()

        viz_cfg = load_viz_config()
        target_fps = viz_cfg["fps"]

        try:
            for video_path in tqdm(todo, desc="  Step 3 · DA3 Depth", unit="video"):
                frames = _load_video_frames(str(video_path))
                if not frames:
                    logger.warning("No frames from %s", video_path)
                    continue

                result = da3.estimate_joint(frames)
                video_fps = get_video_fps(str(video_path))

                vid = _video_id(video_path)
                det_path = cache_dir / vid / "object_detector.json"
                frame_detections: Dict[str, list] = {}
                if det_path.exists():
                    with open(det_path) as f:
                        det_wrapper = json.load(f)
                    frame_detections = det_wrapper.get("data", {}).get(
                        "frame_detections", {}
                    )

                depth_maps_dir = cache_dir / vid / "depth_maps"
                depth_maps_dir.mkdir(parents=True, exist_ok=True)

                frame_depths: Dict[str, dict] = {}
                camera_poses: Dict[str, list] = {}
                interval = get_frame_interval()

                for i, depth_map in enumerate(result.depth_maps):
                    fi_native = i * interval  # native frame index (cache key)
                    frame_idx = str(fi_native)
                    depth_range = [float(np.min(depth_map)), float(np.max(depth_map))]

                    npy_path = depth_maps_dir / f"frame_{fi_native:04d}.npy"
                    np.save(str(npy_path), depth_map.astype(np.float32))

                    if should_visualise(fi_native, video_fps, target_fps):
                        d_min, d_max = depth_range
                        if d_max - d_min > 1e-6:
                            d_norm = ((depth_map - d_min) / (d_max - d_min) * 255).astype(np.uint8)
                        else:
                            d_norm = np.zeros_like(depth_map, dtype=np.uint8)
                        d_colour = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
                        png_path = depth_maps_dir / f"frame_{fi_native:04d}.png"
                        cv2.imwrite(str(png_path), d_colour)

                    object_depths: Dict[str, dict] = {}
                    label_counts: Dict[str, int] = {}
                    dets = frame_detections.get(frame_idx, [])
                    for det in dets:
                        label = det.get("label", "unknown")
                        count = label_counts.get(label, 0) + 1
                        label_counts[label] = count
                        object_key = label if count == 1 else f"{label}#{count}"
                        bbox = det.get("bbox_2d", [0, 0, 0, 0])
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        h, w = depth_map.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 > x1 and y2 > y1:
                            region = depth_map[y1:y2, x1:x2]
                            cx = min((x1 + x2) // 2, w - 1)
                            cy = min((y1 + y2) // 2, h - 1)
                            object_depths[object_key] = {
                                "label": label,
                                "detection_index": count - 1,
                                "mean_depth": float(np.mean(region)),
                                "median_depth": float(np.median(region)),
                                "bbox_center_depth": float(depth_map[cy, cx]),
                            }

                    frame_depths[frame_idx] = {
                        "depth_range": depth_range,
                        "object_depths": object_depths,
                    }

                    if i < len(result.camera_poses):
                        camera_poses[frame_idx] = result.camera_poses[i].tolist()
                    else:
                        camera_poses[frame_idx] = np.eye(4).tolist()

                if viz_enabled:
                    for i, depth_map in enumerate(result.depth_maps):
                        fi_native = i * interval
                        if i < len(frames) and should_visualise(fi_native, video_fps, target_fps):
                            viz_img = overlay_depth_colormap(frames[i], depth_map)
                            save_viz_frame(cache_dir, vid, "depth_estimator", fi_native, viz_img)

                _save_tool_cache(cache_dir, video_path, "depth_estimator", {
                    "num_frames": len(frames),
                    "frame_depths": frame_depths,
                    "camera_poses": camera_poses,
                    "depth_maps_dir": str(depth_maps_dir),
                }, metadata={
                    "model": "DepthAnythingV3-Metric-Large",
                    "source": "run_tools_step3",
                })
        finally:
            da3.unload()


def step4_boxer_3d_lifting(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 4: BoxerNet 2D→3D OBB lifting + world-frame transform.

    Uses depth maps from step 3's ``depth_maps/`` subfolder and gravity
    estimation from the horizon line.  Saves ``boxer_3d_obbs.json`` with
    per-frame OBB arrays and fused global OBBs.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "boxer_3d_obbs")]
    if not todo:
        logger.info("Step 4: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 4: BoxerNet 3D Lifting — %d/%d videos", len(todo), len(videos))

    boxer = BoxerNetBackend()
    boxer.load()

    viz_cfg = load_viz_config()
    target_fps = viz_cfg["fps"]

    try:
        for video_path in tqdm(todo, desc="  Step 4 · BoxerNet 3D", unit="video"):
            vid = _video_id(video_path)

            # Load object_detector cache (step 2 output)
            det_path = cache_dir / vid / "object_detector.json"
            if not det_path.exists():
                logger.warning("No object_detector cache for %s — skipping BoxerNet", video_path)
                continue

            # Load depth_estimator cache (step 3 output)
            depth_path = cache_dir / vid / "depth_estimator.json"
            if not depth_path.exists():
                logger.warning("No depth_estimator cache for %s — skipping BoxerNet", video_path)
                continue

            with open(depth_path) as f:
                depth_wrapper = json.load(f)
            depth_data = depth_wrapper.get("data", {})

            with open(det_path) as f:
                det_wrapper = json.load(f)
            frame_detections = det_wrapper.get("data", {}).get("frame_detections", {})

            # Load video frames
            frames = _load_video_frames(str(video_path))
            if not frames:
                logger.warning("No frames from %s", video_path)
                continue

            # Load depth maps from .npy subfolder (named by NATIVE index)
            interval = get_frame_interval()
            depth_maps_dir = cache_dir / vid / "depth_maps"
            depth_maps: List[np.ndarray] = []
            for i in range(len(frames)):
                npy_path = depth_maps_dir / f"frame_{i * interval:04d}.npy"
                if npy_path.exists():
                    depth_maps.append(np.load(str(npy_path)))
                else:
                    # Fallback: create a flat depth map
                    depth_maps.append(np.ones(frames[0].shape[:2], dtype=np.float32))

            # Build default intrinsics from frame dimensions
            h, w = frames[0].shape[:2]
            fx = fy = float(w)
            intrinsics = np.array([
                [fx, 0, w / 2.0],
                [0, fy, h / 2.0],
                [0, 0, 1],
            ])

            # Build per-frame 2D detection lists (cache keys are native)
            boxes_2d: List[List[Dict]] = []
            for i in range(len(frames)):
                boxes_2d.append(frame_detections.get(str(i * interval), []))

            # Estimate gravity from horizon line
            gravity = boxer.estimate_gravity_from_horizon(
                frames[0], intrinsics
            ).tolist()

            # Lift to 3D
            camera_obbs = boxer.lift_to_3d(
                frames, boxes_2d, depth_maps, intrinsics, gravity
            )

            # Transform to world frame
            camera_poses_data = depth_data.get("camera_poses", {})
            cam_poses = []
            for i in range(len(frames)):
                pose = camera_poses_data.get(str(i * interval))
                if pose is not None:
                    cam_poses.append(np.array(pose))
                else:
                    cam_poses.append(np.eye(4))

            world_obbs = boxer.to_world_frame(camera_obbs, cam_poses)

            # Fuse across frames
            fused = boxer.fuse_across_frames(world_obbs)

            # Build per-frame OBB data for cache (keys are NATIVE indices)
            obb_data: Dict[str, list] = {}
            for i, frame_obbs in enumerate(camera_obbs):
                obb_data[str(i * interval)] = [obb.to_dict() for obb in frame_obbs]

            _save_cache(cache_dir, video_path, "boxer_3d_obbs", {
                "per_frame_obbs": obb_data,
                "fused_obbs": fused,
                "gravity_direction": gravity,
            })

            # Viz: OBB wireframes + gravity arrow
            if viz_enabled:
                video_fps = get_video_fps(str(video_path))
                for i, frame in enumerate(frames):
                    fi_native = i * interval
                    if should_visualise(fi_native, video_fps, target_fps) and str(fi_native) in obb_data:
                        viz_img = draw_obb_wireframe(frame, obb_data[str(fi_native)], intrinsics)
                        viz_img = draw_gravity_arrow(viz_img, gravity)
                        save_viz_frame(cache_dir, vid, "boxer_3d", fi_native, viz_img)
    finally:
        boxer.unload()


def step5_vitpose(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 5: Human pose estimation via VitPose-Plus-Huge."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vitpose_poses")]
    if not todo:
        logger.info("Step 5: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 5: VitPose — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step5"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_vitpose_backend,
            worker_fn=vitpose_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 5 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "vitpose_poses",
                    result["data"], metadata=result["metadata"],
                )
                # Viz: draw skeletons on sampled frames
                if viz_enabled:
                    viz_cfg_v = load_viz_config()
                    target_fps = viz_cfg_v["fps"]
                    vid = _video_id(video_path)
                    video_fps = get_video_fps(str(video_path))
                    interval = get_frame_interval()
                    poses = result["data"].get("poses", {})
                    _wanted = [int(k) for k in poses
                               if should_visualise(int(k), video_fps, target_fps)]
                    _frames = _read_native_frames(video_path, _wanted)
                    for fi in sorted(_frames):
                        frame_poses = poses.get(str(fi), [])
                        if frame_poses:
                            viz_img = draw_skeleton(_frames[fi], frame_poses)
                            save_viz_frame(cache_dir, vid, "vitpose_poses", fi, viz_img)
    else:
        vitpose = VitPoseBackend()
        vitpose.load()

        try:
            for video_path in tqdm(todo, desc="  Step 5 · VitPose", unit="video"):
                vid = _video_id(video_path)

                # Load object_tracker cache (step 2 output) to find person
                # boxes. Trajectory "frame" fields are NATIVE indices; the
                # loaded frame list is decimated, so index boxes by the
                # native index of each sampled frame.
                interval = get_frame_interval()
                tracker_path = cache_dir / vid / "object_tracker.json"
                person_boxes_by_native: Dict[int, List[List[float]]] = {}

                if tracker_path.exists():
                    with open(tracker_path) as f:
                        tracker_wrapper = json.load(f)
                    tracker_data = tracker_wrapper.get("data", {})
                    tracks = tracker_data.get("tracks", {})

                    for tid, track in tracks.items():
                        if track.get("label", "").lower() in ("person", "human", "man", "woman"):
                            for traj in track.get("trajectory", []):
                                if traj.get("visible"):
                                    fi_nat = int(traj.get("frame", 0))
                                    person_boxes_by_native.setdefault(fi_nat, []).append(traj["bbox"])

                frames = _load_video_frames(str(video_path))
                if not frames or not person_boxes_by_native:
                    _save_tool_cache(cache_dir, video_path, "vitpose_poses",
                                     {"poses": {}}, metadata={"model": "VitPose-Plus-Huge"})
                    continue

                person_boxes_per_frame = [
                    person_boxes_by_native.get(si * interval, [])
                    for si in range(len(frames))
                ]
                result = vitpose.estimate_video_poses(frames, person_boxes_per_frame)
                # Re-key from loaded-frame positions to NATIVE indices
                result = {
                    str(int(k) * interval): v for k, v in result.items()
                }
                _save_tool_cache(cache_dir, video_path, "vitpose_poses",
                                 {"poses": result},
                                 metadata={"model": "VitPose-Plus-Huge", "source": "run_tools_step5"})

                # Viz: draw skeletons on sampled frames
                if viz_enabled and result:
                    viz_cfg_s = load_viz_config()
                    target_fps_s = viz_cfg_s["fps"]
                    video_fps = get_video_fps(str(video_path))
                    _wanted = [int(k) for k in result
                               if should_visualise(int(k), video_fps, target_fps_s)]
                    _frames = _read_native_frames(video_path, _wanted)
                    for fi in sorted(_frames):
                        frame_poses = result.get(str(fi), [])
                        if frame_poses:
                            viz_img = draw_skeleton(_frames[fi], frame_poses)
                            save_viz_frame(cache_dir, vid, "vitpose_poses", fi, viz_img)
        finally:
            vitpose.unload()


def step6_computed_tools(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 6: Run computed tools (motion, contact, spatial, scene_graph)."""
    TOOL_NAMES = ["motion_estimator", "spatial_relation", "contact_detector", "scene_graph_builder"]

    def _all_cached(v: Path) -> bool:
        return all(_is_cached(cache_dir, v, tn) for tn in TOOL_NAMES)

    todo = [v for v in videos if not _all_cached(v)]
    if not todo:
        logger.info("Step 6: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 6: Computed tools — %d/%d videos to process", len(todo), len(videos))

    tools = [
        MotionEstimatorTool(cache_dir=cache_dir),
        SpatialRelationTool(cache_dir=cache_dir),
        ContactDetectorTool(cache_dir=cache_dir),
        SceneGraphBuilderTool(cache_dir=cache_dir),
    ]

    skipped = 0
    for video_path in tqdm(todo, desc="  Step 6 · Computed Tools", unit="video"):
        # NOTE: no kwargs here — extra kwargs change the param-hashed cache
        # filename. MotionEstimatorTool resolves the effective (frame-skip
        # adjusted) FPS internally when no fps kwarg is given.
        for tool in tools:
            try:
                tool.run(str(video_path), use_cache=True)
            except FileNotFoundError as e:
                logger.warning(
                    "Skipping %s for %s — missing upstream cache: %s",
                    tool.name, video_path.name, e,
                )
                skipped += 1
                break  # skip remaining tools for this video
    if skipped:
        logger.info("Step 6: skipped %d video(s) due to missing upstream caches.", skipped)

    # Viz: draw geometric scene graphs for successfully processed videos
    if viz_enabled:
        viz_cfg = load_viz_config()
        target_fps = viz_cfg["fps"]
        for video_path in videos:
            vid = _video_id(video_path)
            sg_path = cache_dir / vid / "scene_graph_builder.json"
            if not sg_path.exists():
                continue
            with open(sg_path) as f:
                sg_wrapper = json.load(f)
            frame_graphs = sg_wrapper.get("data", {}).get("frame_graphs", {})
            if not frame_graphs:
                continue
            video_fps = get_video_fps(str(video_path))
            _interval = _sam3_stretch_interval(cache_dir, video_path)
            _fg = _unstretch_frame_keys(frame_graphs, _interval)
            _wanted = [int(k) for k in _fg
                       if should_visualise(int(k), video_fps, target_fps)]
            _frames = _read_native_frames(video_path, _wanted)
            for fi in sorted(_frames):
                graph = _fg.get(str(fi))
                if graph and graph.get("edges"):
                    viz_img = draw_scene_graph(
                        _frames[fi], graph.get("nodes", []), graph.get("edges", []),
                    )
                    save_viz_frame(cache_dir, vid, "scene_graph", fi, viz_img)


def step7_material_classification(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
    vlm: Optional["VLMBackend"] = None,
) -> None:
    """Step 7: Material classification via VLM (Qwen2.5-VL-7B through vLLM)."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "material_classifier")]
    if not todo:
        logger.info("Step 7: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 7: Material Classification — %d/%d videos", len(todo), len(videos))

    tool = MaterialClassifierTool(cache_dir=cache_dir, vlm=vlm)
    skipped = 0
    for video_path in tqdm(todo, desc="  Step 7 · Material Classifier", unit="video"):
        try:
            tool.run(str(video_path), use_cache=True)
        except (FileNotFoundError, RuntimeError) as e:
            logger.warning(
                "Skipping %s for %s \u2014 %s: %s",
                tool.name, video_path.name, type(e).__name__, e,
            )
            skipped += 1
    if skipped:
        logger.info("Step 7: skipped %d video(s) due to missing upstream caches.", skipped)

    # Viz: overlay material labels on first detection frame
    if viz_enabled:
        viz_cfg = load_viz_config()
        target_fps = viz_cfg["fps"]
        for video_path in videos:
            vid = _video_id(video_path)
            mat_path = cache_dir / vid / "material_classifier.json"
            if not mat_path.exists():
                continue
            with open(mat_path) as f:
                mat_wrapper = json.load(f)
            obj_materials = mat_wrapper.get("data", {}).get("object_materials", {})
            if not obj_materials:
                continue
            # Build label list: "object: material (hardness)"
            labels = []
            for obj_name, props in obj_materials.items():
                if isinstance(props, dict):
                    mat = props.get("material_type", props.get("material", "unknown"))
                    rigidity = props.get("rigidity", props.get("hardness", ""))
                    surface = props.get("surface", "")
                    details = ", ".join(v for v in [mat, rigidity, surface] if v)
                    labels.append(f"{obj_name}: {details}" if details else f"{obj_name}: unknown")
            if labels:
                cap = cv2.VideoCapture(str(video_path))
                ret, bgr = cap.read()
                cap.release()
                if ret:
                    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    viz_img = draw_text_labels(frame, labels, position="bottom_left")
                    save_viz_frame(cache_dir, vid, "material_classifier", 0, viz_img)


def step8_point_tracking(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 8: Object-centric point tracking via CoTracker3.

    Seeds query points within each detected object's bbox (from step 2)
    and tracks them across all frames.  Saves ``point_tracker.json``
    per video.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "point_tracker")]
    if not todo:
        logger.info("Step 8: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 8: CoTracker3 Point Tracking — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step8"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_cotracker_backend,
            worker_fn=cotracker_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 8 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "point_tracker",
                    result["data"], metadata=result["metadata"],
                )
                # Viz: draw point tracking trails on sampled frames
                if viz_enabled:
                    viz_cfg_v = load_viz_config()
                    target_fps = viz_cfg_v["fps"]
                    vid = _video_id(video_path)
                    video_fps = get_video_fps(str(video_path))
                    track_data = result["data"]
                    # Step 8 runs at FULL frame rate (exempt from frame skip)
                    _total = _frame_count(video_path)
                    _wanted = [fi for fi in range(_total)
                               if should_visualise(fi, video_fps, target_fps)]
                    _frames = _read_native_frames(video_path, _wanted)
                    for fi in sorted(_frames):
                        viz_img = draw_cotracker_tracks(_frames[fi], track_data, fi)
                        save_viz_frame(cache_dir, vid, "point_tracker", fi, viz_img)
    else:
        tool = PointTrackerTool(cache_dir=cache_dir)
        skipped = 0
        for video_path in tqdm(todo, desc="  Step 8 · CoTracker3", unit="video"):
            try:
                tool.run(str(video_path), use_cache=True)
            except FileNotFoundError as e:
                logger.warning(
                    "Skipping %s for %s \u2014 missing upstream cache: %s",
                    tool.name, video_path.name, e,
                )
                skipped += 1
        if skipped:
            logger.info("Step 8: skipped %d video(s) due to missing upstream caches.", skipped)

        # Viz: draw point tracking trails on sampled frames
        if viz_enabled:
            viz_cfg = load_viz_config()
            target_fps = viz_cfg["fps"]
            for video_path in todo:
                vid = _video_id(video_path)
                pt_path = cache_dir / vid / "point_tracker.json"
                if not pt_path.exists():
                    continue
                with open(pt_path) as f:
                    pt_wrapper = json.load(f)
                track_data = pt_wrapper.get("data", {})
                video_fps = get_video_fps(str(video_path))
                _total = _frame_count(video_path)
                _wanted = [fi for fi in range(_total)
                           if should_visualise(fi, video_fps, target_fps)]
                _frames = _read_native_frames(video_path, _wanted)
                for fi in sorted(_frames):
                    viz_img = draw_cotracker_tracks(_frames[fi], track_data, fi)
                    save_viz_frame(cache_dir, vid, "point_tracker", fi, viz_img)


def step9_optical_flow(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 9: Object-centric optical flow via MEMFOF.

    Estimates dense optical flow and samples per-object flow statistics
    from cached object_detector bboxes (step 2).  Saves
    ``optical_flow_estimator.json`` per video.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "optical_flow_estimator")]
    if not todo:
        logger.info("Step 9: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 9: MEMFOF Optical Flow — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step9"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_memfof_backend,
            worker_fn=memfof_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 9 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "optical_flow_estimator",
                    result["data"], metadata=result["metadata"],
                )
                # Viz: draw flow arrows on sampled frames
                if viz_enabled:
                    viz_cfg_v = load_viz_config()
                    target_fps = viz_cfg_v["fps"]
                    vid = _video_id(video_path)
                    video_fps = get_video_fps(str(video_path))
                    flow_data = result["data"].get("object_flows", {})
                    # Load detector cache for bbox references
                    det_path = cache_dir / vid / "object_detector.json"
                    frame_dets: Dict[str, list] = {}
                    if det_path.exists():
                        with open(det_path) as f:
                            det_wrapper = json.load(f)
                        frame_dets = det_wrapper.get("data", {}).get("frame_detections", {})
                    # Detector keys are SAM3-stretched; divide back to native.
                    # Step 9 is full-rate, so after un-stretching there is a
                    # detection at every native frame — index it directly.
                    _interval = _sam3_stretch_interval(cache_dir, video_path)
                    _fd = _unstretch_frame_keys(frame_dets, _interval)
                    _total = _frame_count(video_path)
                    _wanted = [fi for fi in range(_total)
                               if should_visualise(fi, video_fps, target_fps)
                               and _fd.get(str(fi))]
                    _frames = _read_native_frames(video_path, _wanted)
                    for fi in sorted(_frames):
                        dets = _fd.get(str(fi), [])
                        if dets:
                            viz_img = draw_flow_arrows(_frames[fi], flow_data, dets)
                            save_viz_frame(cache_dir, vid, "optical_flow", fi, viz_img)
    else:
        tool = OpticalFlowEstimatorTool(cache_dir=cache_dir)
        skipped = 0
        for video_path in tqdm(todo, desc="  Step 9 · MEMFOF Flow", unit="video"):
            try:
                tool.run(str(video_path), use_cache=True)
            except FileNotFoundError as e:
                logger.warning(
                    "Skipping %s for %s \u2014 missing upstream cache: %s",
                    tool.name, video_path.name, e,
                )
                skipped += 1
        if skipped:
            logger.info("Step 9: skipped %d video(s) due to missing upstream caches.", skipped)

        # Viz: draw flow arrows on sampled frames
        if viz_enabled:
            viz_cfg = load_viz_config()
            target_fps = viz_cfg["fps"]
            for video_path in todo:
                vid = _video_id(video_path)
                flow_path = cache_dir / vid / "optical_flow_estimator.json"
                det_path = cache_dir / vid / "object_detector.json"
                if not flow_path.exists() or not det_path.exists():
                    continue
                with open(flow_path) as f:
                    flow_wrapper = json.load(f)
                flow_data = flow_wrapper.get("data", {}).get("object_flows", {})
                with open(det_path) as f:
                    det_wrapper = json.load(f)
                frame_dets = det_wrapper.get("data", {}).get("frame_detections", {})
                video_fps = get_video_fps(str(video_path))
                # Detector keys are SAM3-stretched; divide back to native.
                # Step 9 is full-rate, so after un-stretching there is a
                # detection at every native frame — index it directly.
                _interval = _sam3_stretch_interval(cache_dir, video_path)
                _fd = _unstretch_frame_keys(frame_dets, _interval)
                _total = _frame_count(video_path)
                _wanted = [fi for fi in range(_total)
                           if should_visualise(fi, video_fps, target_fps)
                           and _fd.get(str(fi))]
                _frames = _read_native_frames(video_path, _wanted)
                for fi in sorted(_frames):
                    dets = _fd.get(str(fi), [])
                    if dets:
                        viz_img = draw_flow_arrows(_frames[fi], flow_data, dets)
                        save_viz_frame(cache_dir, vid, "optical_flow", fi, viz_img)

# =========================================================================
# Step 10: VLM Scene Graph Relations
# =========================================================================


def step10_vlm_scene_graph_relations(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
    vlm: Optional["VLMBackend"] = None,
) -> None:
    """Step 10: Enrich scene graphs with VLM-sourced semantic relations.

    Loads the geometric scene graph from step 6, queries the VLM for
    spatial and contacting predicates per frame, and saves the enriched
    graph as ``scene_graph_builder_vlm.json``.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "scene_graph_builder_vlm")]
    if not todo:
        logger.info("Step 10: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 10: VLM Scene Graph Relations — %d/%d videos", len(todo), len(videos))

    owns_vlm = vlm is None
    if owns_vlm:
        vlm = VLMBackend.from_config()
        vlm.load()

    viz_cfg = load_viz_config()
    target_fps = viz_cfg["fps"]

    try:
        for video_path in tqdm(todo, desc="  Step 10 · VLM Relations", unit="video"):
            vid = _video_id(video_path)

            # Load geometric scene graph from step 6
            sg_path = cache_dir / vid / "scene_graph_builder.json"
            if not sg_path.exists():
                logger.warning("No scene_graph_builder cache for %s — skipping", video_path)
                continue

            with open(sg_path) as f:
                sg_wrapper = json.load(f)
            sg_data = sg_wrapper.get("data", {})
            frame_graphs = sg_data.get("frame_graphs", {})

            # Load frames for VLM queries
            frames = _load_video_frames(str(video_path))
            if not frames:
                logger.warning("No frames from %s", video_path)
                continue

            video_fps = get_video_fps(str(video_path))

            # Batched VLM queries — accumulate prompts and flush in batches
            # for efficient vLLM continuous batching (~10-20× faster than
            # the previous per-frame sequential approach).
            RELATION_BATCH_SIZE = 16

            enriched_graphs: Dict[str, dict] = {}
            num_enriched = 0

            # Pre-populate with copies of the original graphs
            for frame_idx, graph in frame_graphs.items():
                enriched_graphs[frame_idx] = dict(graph)

            # Collect frames that need VLM queries
            batch_prompts: List[str] = []
            batch_images: List[List[Image.Image]] = []
            batch_frame_indices: List[str] = []
            batch_node_labels: List[List[str]] = []
            batch_graphs: List[dict] = []

            def _flush_relation_batch() -> None:
                """Send accumulated prompts to the VLM and merge results."""
                nonlocal num_enriched
                if not batch_prompts:
                    return
                logger.info(
                    "  Querying VLM for relations on %d frames (batch)",
                    len(batch_prompts),
                )
                raw_outputs = vlm.query_batch(batch_prompts, batch_images)
                for idx, raw_text in enumerate(raw_outputs):
                    fidx = batch_frame_indices[idx]
                    vlm_rels = SceneGraphBuilderTool.parse_vlm_relations(raw_text)
                    logger.info(
                        "  Frame %s: parsed %d VLM relations", fidx, len(vlm_rels),
                    )
                    enriched_graphs[fidx] = SceneGraphBuilderTool.merge_vlm_edges_into_graph(
                        batch_graphs[idx], vlm_rels, batch_node_labels[idx],
                    )
                    num_enriched += 1
                batch_prompts.clear()
                batch_images.clear()
                batch_frame_indices.clear()
                batch_node_labels.clear()
                batch_graphs.clear()

            # Cache keys are NATIVE frame indices; the loaded frame list is
            # decimated, so map key -> loaded position via the interval.
            interval = get_frame_interval()
            for frame_idx, graph in frame_graphs.items():
                row = int(frame_idx) // interval
                if row < len(frames):
                    node_labels = [n.get("label", "") for n in graph.get("nodes", [])]
                    if len(node_labels) >= 2:
                        batch_prompts.append(
                            SceneGraphBuilderTool.build_relation_prompt(node_labels),
                        )
                        batch_images.append([Image.fromarray(frames[row])])
                        batch_frame_indices.append(frame_idx)
                        batch_node_labels.append(node_labels)
                        batch_graphs.append(graph)

                        if len(batch_prompts) >= RELATION_BATCH_SIZE:
                            _flush_relation_batch()

            # Flush remaining partial batch
            _flush_relation_batch()

            logger.info("  Enriched %d/%d frames with VLM relations", num_enriched, len(frame_graphs))

            # Save enriched scene graph
            _save_tool_cache(cache_dir, video_path, "scene_graph_builder_vlm", {
                "num_frames": len(enriched_graphs),
                "frame_graphs": enriched_graphs,
            }, metadata={
                "method": "geometric+vlm",
                "source": "run_tools_step10",
            })

            # Viz: scene graph overlay
            if viz_enabled:
                for frame_idx, graph in enriched_graphs.items():
                    fi = int(frame_idx)  # native index
                    row = fi // interval
                    if row < len(frames) and should_visualise(fi, video_fps, target_fps):
                        viz_img = draw_scene_graph(
                            frames[row],
                            graph.get("nodes", []),
                            graph.get("edges", []),
                        )
                        save_viz_frame(cache_dir, vid, "scene_graph_vlm", fi, viz_img)
    finally:
        if owns_vlm:
            vlm.unload()

# =========================================================================
# Step 11: Frame Captioning (VLM)
# =========================================================================


def step11_frame_captioning(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
    vlm: Optional["VLMBackend"] = None,
) -> None:
    """Step 11: Per-frame captions focusing on objects and their nature.

    Uses vLLM via ``VLMBackend.query_batch()`` with context-enriched
    prompts.  Captions every sampled frame (all frames unless
    ``--frame-skip`` is set).  Saves ``frame_captioner.json`` per video.

    Uses lazy frame decoding (one at a time via cv2) to avoid holding
    all frames in memory, and batches VLM queries for throughput.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "frame_captioner")]
    if not todo:
        logger.info("Step 11: All %d videos already cached \u2014 skipping.", len(videos))
        return

    logger.info("Step 11: Frame Captioning \u2014 %d/%d videos", len(todo), len(videos))

    owns_vlm = vlm is None
    if owns_vlm:
        vlm = VLMBackend.from_config()
        vlm.load()

    viz_cfg = load_viz_config()
    target_fps = viz_cfg["fps"]

    # Caption-specific sampling (higher temp, lower max_tokens, repetition penalty)
    caption_sp = vlm.caption_sampling

    # Batch size for VLM queries — vLLM continuous batching handles the rest
    CAPTION_BATCH_SIZE = 8

    try:
        for video_path in tqdm(todo, desc="  Step 11 \u00b7 Frame Captions", unit="video"):
            vid = _video_id(video_path)

            # Lazy frame decoding — read one frame at a time via cv2
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = get_video_fps(str(video_path))

            if total_frames == 0:
                logger.warning("No frames in %s", video_path)
                cap.release()
                continue

            # Build prompts and collect frames in batches. Only sampled
            # frames (global frame skip) are captioned; cache keys are
            # NATIVE frame indices matching the upstream caches.
            interval = get_frame_interval()
            frame_captions: Dict[str, dict] = {}
            batch_prompts: List[str] = []
            batch_images: List[List[Image.Image]] = []
            batch_frame_indices: List[int] = []
            batch_sources: List[List[str]] = []
            batch_objects: List[List[str]] = []

            for fi in range(total_frames):
                ret, bgr = cap.read()
                if not ret:
                    break
                if fi % interval:
                    continue  # skipped by --frame-skip

                ctx = load_grounding_context(cache_dir, vid, str(fi))
                prompt = build_frame_caption_prompt(
                    objects=ctx["objects"],
                    materials=ctx["materials"],
                    depth_ordering=ctx["depth_ordering"],
                    relations=ctx["relations"],
                )

                # Track which sources were available
                sources = ["vlm_discovery"]
                if ctx["materials"]:
                    sources.append("material_classifier")
                if ctx["depth_ordering"]:
                    sources.append("depth_estimator")
                if ctx["relations"]:
                    sources.append("scene_graph")

                frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                batch_prompts.append(prompt)
                batch_images.append([Image.fromarray(frame_rgb)])
                batch_frame_indices.append(fi)  # native frame index
                batch_sources.append(sources)
                batch_objects.append(ctx["objects"])

                # Flush batch when full
                if len(batch_prompts) >= CAPTION_BATCH_SIZE:
                    logger.info(
                        "  Captioning frames %d-%d/%d (batch of %d)",
                        batch_frame_indices[0] + 1, batch_frame_indices[-1] + 1,
                        total_frames, len(batch_prompts),
                    )
                    raw_outputs = vlm.query_batch(
                        batch_prompts, batch_images,
                        sampling_kwargs=caption_sp,
                    )
                    for idx, raw_text in enumerate(raw_outputs):
                        frame_captions[str(batch_frame_indices[idx])] = {
                            "caption": parse_frame_caption(raw_text),
                            "objects_referenced": batch_objects[idx],
                            "grounding_sources": batch_sources[idx],
                        }
                    batch_prompts.clear()
                    batch_images.clear()
                    batch_frame_indices.clear()
                    batch_sources.clear()
                    batch_objects.clear()

            # Flush remaining partial batch
            if batch_prompts:
                logger.info(
                    "  Captioning frames %d-%d/%d (final batch of %d)",
                    batch_frame_indices[0] + 1, batch_frame_indices[-1] + 1,
                    total_frames, len(batch_prompts),
                )
                raw_outputs = vlm.query_batch(
                    batch_prompts, batch_images,
                    sampling_kwargs=caption_sp,
                )
                for idx, raw_text in enumerate(raw_outputs):
                    frame_captions[str(batch_frame_indices[idx])] = {
                        "caption": parse_frame_caption(raw_text),
                        "objects_referenced": batch_objects[idx],
                        "grounding_sources": batch_sources[idx],
                    }

            cap.release()

            _save_tool_cache(cache_dir, video_path, "frame_captioner", {
                "num_frames_captioned": len(frame_captions),
                "frame_captions": frame_captions,
            }, metadata={
                "model": "VLM (vLLM)",
                "source": "run_tools_step11",
                "caption_sampling": caption_sp,
            })

            # Viz: overlay caption text on sampled frames
            if viz_enabled:
                cap = cv2.VideoCapture(str(video_path))
                for fi in range(total_frames):
                    ret, bgr = cap.read()
                    if not ret:
                        break
                    if fi % interval:
                        continue  # skipped by --frame-skip
                    cap_data = frame_captions.get(str(fi))
                    if cap_data and should_visualise(fi, video_fps, target_fps):
                        frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        viz_img = render_caption_overlay(
                            frame_rgb, cap_data["caption"],
                        )
                        save_viz_frame(
                            cache_dir, vid, "frame_captioner", fi, viz_img,
                        )
                cap.release()
    finally:
        if owns_vlm:
            vlm.unload()



# =========================================================================
# Step 12: Video Captioning (VLM)
# =========================================================================


def step12_video_captioning(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
    vlm: Optional["VLMBackend"] = None,
) -> None:
    """Step 12: Holistic video-level caption focusing on actions and motion.

    Uses vLLM via ``VLMBackend.query_batch()`` with motion-grounded
    prompts.  Subsamples N frames per video (from config).  Saves
    ``video_captioner.json``.
    """
    cfg = load_base_config()
    pipeline_cfg = cfg.get("pipeline") or {}
    num_sample_frames = pipeline_cfg["video_caption_num_frames"]

    todo = [v for v in videos if not _is_cached(cache_dir, v, "video_captioner")]
    if not todo:
        logger.info("Step 12: All %d videos already cached \u2014 skipping.", len(videos))
        return

    logger.info("Step 12: Video Captioning \u2014 %d/%d videos", len(todo), len(videos))

    owns_vlm = vlm is None
    if owns_vlm:
        vlm = VLMBackend.from_config()
        vlm.load()

    # Caption-specific sampling (higher temp, lower max_tokens, repetition penalty)
    caption_sp = vlm.caption_sampling

    try:
        for video_path in tqdm(todo, desc="  Step 12 \u00b7 Video Captions", unit="video"):
            vid = _video_id(video_path)
            frames = _load_video_frames(str(video_path))
            if not frames:
                logger.warning("No frames from %s", video_path)
                continue

            # Subsample N evenly-spaced frames for video-level caption
            n = min(num_sample_frames, len(frames))
            indices = np.linspace(0, len(frames) - 1, n, dtype=int).tolist()
            sampled = [frames[i] for i in indices]

            # Load motion context
            ctx = load_motion_context(cache_dir, vid)

            prompt = build_video_caption_prompt(
                objects=ctx["objects"],
                num_frames=n,
                motion_summary=ctx["motion_summary"],
                flow_summary=ctx["flow_summary"],
                occlusion_summary=ctx["occlusion_summary"],
                pose_summary=ctx["pose_summary"],
            )

            # VLM query with caption-specific sampling
            logger.info("Querying VLM for video caption: %s", video_path.name)
            raw_outputs = vlm.query_batch(
                [prompt], [[Image.fromarray(f) for f in sampled]],
                sampling_kwargs=caption_sp,
            )
            raw_text = raw_outputs[0]

            parsed = parse_video_caption(raw_text)

            # Track grounding sources
            sources = ["vlm_discovery"]
            if ctx["motion_summary"]:
                sources.append("motion_estimator")
            if ctx["flow_summary"]:
                sources.append("optical_flow_estimator")
            if ctx["occlusion_summary"]:
                sources.append("object_tracker")
            if ctx["pose_summary"]:
                sources.append("vitpose")

            _save_tool_cache(cache_dir, video_path, "video_captioner", {
                "caption": parsed["caption"],
                "num_frames_sampled": len(sampled),
                "grounding_sources": sources,
                "action_keywords": parsed["action_keywords"],
            }, metadata={
                "model": "VLM (vLLM)",
                "source": "run_tools_step12",
                "caption_sampling": caption_sp,
            })

            # Viz: grid of sampled frames + caption
            if viz_enabled:
                grid_img = render_video_caption_grid(sampled, parsed["caption"])
                save_viz_frame(
                    cache_dir, vid, "video_captioner", 0, grid_img,
                )
    finally:
        if owns_vlm:
            vlm.unload()


# =========================================================================
# Step 13: Scene Flow (ZeroMSF)
# =========================================================================


def step13_scene_flow(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 13: Object-centric 3D scene flow via ZeroMSF.

    Estimates dense per-pair scene flow, samples per-object 3D-flow
    statistics from cached object_detector bboxes (step 2), and stores
    dense maps in a ``scene_flow/`` subfolder.  Saves
    ``scene_flow_estimator.json`` per video.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "scene_flow_estimator")]
    if not todo:
        logger.info("Step 13: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 13: ZeroMSF Scene Flow — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step13"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_sceneflow_backend,
            worker_fn=scene_flow_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 13 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "scene_flow_estimator",
                    result["data"], metadata=result["metadata"],
                )
                if viz_enabled:
                    _viz_scene_flow(cache_dir, video_path, load_viz_config()["fps"])
    else:
        tool = SceneFlowEstimatorTool(cache_dir=cache_dir)
        skipped = 0
        for video_path in tqdm(todo, desc="  Step 13 · ZeroMSF", unit="video"):
            try:
                tool.run(str(video_path), use_cache=True)
            except FileNotFoundError as e:
                logger.warning(
                    "Skipping %s for %s — missing upstream cache: %s",
                    tool.name, video_path.name, e,
                )
                skipped += 1
        if skipped:
            logger.info("Step 13: skipped %d video(s) due to missing upstream caches.", skipped)

        if viz_enabled:
            target_fps = load_viz_config()["fps"]
            for video_path in todo:
                _viz_scene_flow(cache_dir, video_path, target_fps)


def _viz_scene_flow(cache_dir: Path, video_path: Path, target_fps: int) -> None:
    """Render scene-flow visualisations at target FPS.

    Produces two outputs (mirroring depth_estimator's dense-map handling):
    - ``scene_flow/pair_NNNN.png`` — colourised 3D-magnitude map next to the
      raw ``.npy`` (so the dense maps are human-viewable).
    - ``viz/scene_flow/frame_NNNN.png`` — side-by-side frame + magnitude panel
      with per-object in-plane flow arrows.

    Scene-flow map for pair ``i`` describes motion from frame ``i`` to
    ``i+1``; it is overlaid on frame ``i``.
    """
    vid = _video_id(video_path)
    sf_dir = cache_dir / vid / "scene_flow"
    if not sf_dir.exists():
        return
    # Load detector bboxes for per-object arrows (SAM3-stretched keys →
    # divide back to native so the arrows sit on the right frame).
    det_path = cache_dir / vid / "object_detector.json"
    frame_dets: Dict[str, list] = {}
    if det_path.exists():
        with open(det_path) as f:
            frame_dets = json.load(f).get("data", {}).get("frame_detections", {})
    frame_dets = _unstretch_frame_keys(
        frame_dets, _sam3_stretch_interval(cache_dir, video_path))
    video_fps = get_video_fps(str(video_path))
    # Step 13 runs at FULL frame rate; after un-stretching there is a detection
    # at every native frame, so index it directly by the pair's native index.
    avail = []
    for p in sf_dir.glob("pair_*.npy"):
        m = re.match(r"pair_(\d+)\.npy$", p.name)
        if m:
            avail.append(int(m.group(1)))
    wanted = [fi for fi in sorted(set(avail))
              if should_visualise(fi, video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in wanted:
        npy_path = sf_dir / f"pair_{fi:04d}.npy"
        if not npy_path.exists():
            continue
        sf_map = np.load(str(npy_path))

        # (a) Colourised dense-magnitude PNG next to the .npy (like depth_maps)
        mag = np.linalg.norm(sf_map, axis=2)
        m_min, m_max = float(np.min(mag)), float(np.max(mag))
        if m_max - m_min > 1e-6:
            m_norm = ((mag - m_min) / (m_max - m_min) * 255).astype(np.uint8)
        else:
            m_norm = np.zeros_like(mag, dtype=np.uint8)
        m_colour = cv2.applyColorMap(m_norm, cv2.COLORMAP_TURBO)
        cv2.imwrite(str(sf_dir / f"pair_{fi:04d}.png"), m_colour)

        # (b) Side-by-side overlay in viz/scene_flow/ (like every other tool)
        if fi in frames:
            viz_img = draw_scene_flow(
                frames[fi], sf_map, frame_dets.get(str(fi), []),
            )
            save_viz_frame(cache_dir, vid, "scene_flow", fi, viz_img)


# =========================================================================
# Step 14: CLIP Feature Extraction
# =========================================================================


def step14_clip_features(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 14: Per-frame CLIP image features via CLIP ViT-L/14.

    Extracts an L2-normalised embedding for every frame, stores the dense
    (T, D) matrix in a ``clip_features/`` subfolder, and saves
    ``clip_extractor.json`` per video.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "clip_extractor")]
    if not todo:
        logger.info("Step 14: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 14: CLIP Feature Extraction — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step14"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_clip_backend,
            worker_fn=clip_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 14 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "clip_extractor",
                    result["data"], metadata=result["metadata"],
                )
                if viz_enabled:
                    _viz_clip(cache_dir, video_path, result["data"], load_viz_config()["fps"])
    else:
        tool = CLIPExtractorTool(cache_dir=cache_dir)
        for video_path in tqdm(todo, desc="  Step 14 · CLIP", unit="video"):
            tool.run(str(video_path), use_cache=True)

        if viz_enabled:
            target_fps = load_viz_config()["fps"]
            for video_path in todo:
                vid = _video_id(video_path)
                clip_path = cache_dir / vid / "clip_extractor.json"
                if not clip_path.exists():
                    continue
                with open(clip_path) as f:
                    data = json.load(f).get("data", {})
                _viz_clip(cache_dir, video_path, data, target_fps)


def step22_instance_appearance(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 22: per-track colour / mask statistics on native frames (CPU only).

    Reads the step-2 caches and the video; writes ``instance_appearance.json``
    (setup/AGENTIC_EVALUATION.md §5.7). Skips videos whose detector keys cannot
    be mapped onto native frames rather than guessing.
    """
    from evaluation.tools.instance_appearance import build_one

    todo = [v for v in videos if not _is_cached(cache_dir, v, "instance_appearance")]
    if not todo:
        logger.info("Step 22: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 22: Instance appearance — %d/%d videos", len(todo), len(videos))
    tally: Dict[str, int] = {}
    for video_path in tqdm(todo, desc="  Step 22 · Appearance", unit="video"):
        vid = _video_id(video_path)
        video_dir = cache_dir / vid
        if not (video_dir / "object_tracker.json").exists():
            status = "missing_inputs"
        else:
            try:
                status = build_one(video_dir, video_path)
            except Exception as e:  # noqa: BLE001
                status = f"error:{type(e).__name__}"
                logger.warning("  %s: instance_appearance failed: %s", vid, e)
        tally[status] = tally.get(status, 0) + 1
        if status not in ("written", "cached"):
            _log_to_video(cache_dir, vid, f"step22 instance_appearance: {status}")
    logger.info("  Step 22 summary: %s", tally)


def step21_vjepa2_features(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 21: Windowed V-JEPA 2 video embeddings (phase 6).

    Embeds sliding temporal windows with the V-JEPA 2 video encoder,
    stores the dense (num_windows, D) matrix in a ``vjepa2_features/``
    subfolder, and saves ``vjepa2_extractor.json`` per video. Runs on
    originals and generated sets alike; scoring axis K compares the two
    sides' embeddings.
    """
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vjepa2_extractor")]
    if not todo:
        logger.info("Step 21: All %d videos already cached — skipping.", len(videos))
        return

    logger.info("Step 21: V-JEPA 2 Embeddings — %d/%d videos", len(todo), len(videos))

    parallel_cfg = get_parallel_config()
    if parallel_cfg["enabled"] and _step_parallel_enabled(parallel_cfg, "step21"):
        dispatcher = GPUDispatcher(num_gpus=parallel_cfg["num_gpus"])
        results = dispatcher.dispatch(
            work_items=todo,
            backend_factory=_make_vjepa2_backend,
            worker_fn=vjepa2_worker,
            item_key_fn=_str_key,
            cache_dir=cache_dir,
            global_log_file=_GLOBAL_LOG_FILE,
        )
        for video_path in tqdm(todo, desc="  Step 21 · Writing caches", unit="video"):
            result = results.get(str(video_path))
            if result is not None:
                _save_tool_cache(
                    cache_dir, video_path, "vjepa2_extractor",
                    result["data"], metadata=result["metadata"],
                )
    else:
        from evaluation.tools.vjepa2_extractor import VJEPA2ExtractorTool
        tool = VJEPA2ExtractorTool(cache_dir=cache_dir)
        for video_path in tqdm(todo, desc="  Step 21 · V-JEPA 2", unit="video"):
            tool.run(str(video_path), use_cache=True)


def _viz_clip(
    cache_dir: Path, video_path: Path, data: dict, target_fps: int,
) -> None:
    """Overlay CLIP feature diagnostics on sampled frames at target FPS."""
    vid = _video_id(video_path)
    feat_path = cache_dir / vid / "clip_features" / "features.npy"
    if not feat_path.exists():
        return
    embeddings = np.load(str(feat_path))  # (T, D) — one row per SAMPLED frame
    cosines = data.get("adjacent_frame_cosine", [])
    interval = get_frame_interval()
    video_fps = get_video_fps(str(video_path))
    total_f = _frame_count(video_path)
    wanted = [
        fi for fi in range(0, total_f, interval)
        if should_visualise(fi, video_fps, target_fps)
        and (fi // interval) < len(embeddings)
    ]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        row = fi // interval  # feature row for this native frame
        cos = cosines[row - 1] if 0 < row <= len(cosines) else None
        viz_img = draw_clip_overlay(frames[fi], embeddings[row], fi, cos)
        save_viz_frame(cache_dir, vid, "clip_extractor", fi, viz_img)


# =========================================================================
# VBench-style metric steps (15–19)
# =========================================================================
#
# Proxy reproductions of the VBench evaluation dimensions on top of the caches
# produced by steps 1–14. See setup/VBENCH_PLAN.md. These run in pipeline phase
# 4 (after detection/flow/CLIP/caption caches exist). All scores are floats in
# [0, 1]; a dimension whose backbone/input is missing is recorded as null with a
# reason — the steps never crash the pipeline.


def _vbench_device() -> str:
    """Single device for the VBench backends."""
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _run_vbench_tool(
    tool, video_path: Path, cache_dir: Path,
    prompt: Optional[str] = None,
    reference_frame_index: int = 0,
) -> Optional[dict]:
    """Run a VBench tool for one video with suffix-aware cache IDs.

    Overrides the tool's ``_video_id`` so both upstream-cache reads and the
    tool's own cache write land in the suffixed ``<cache_dir>/<video_id>/``
    directory used by the rest of run_tools.

    Returns ``None`` (and logs a warning) when an upstream cache is missing
    or the tool encounters a runtime error, so the phase can continue with
    the remaining videos.
    """
    vid = _video_id(video_path)
    tool._video_id = (lambda _p, _vid=vid: _vid)  # type: ignore[assignment]
    # Always (re)set per-video state so values never leak between videos when
    # the tool instance is reused across the loop.
    if hasattr(tool, "prompt"):
        tool.prompt = prompt
    if hasattr(tool, "reference_frame_index"):
        tool.reference_frame_index = reference_frame_index
    try:
        result = tool.run(str(video_path), use_cache=True)
        return result.data
    except (FileNotFoundError, RuntimeError) as e:
        logger.warning(
            "Skipping %s for %s — %s: %s",
            tool.name, video_path.name, type(e).__name__, e,
        )
        return None


def step15_vbench_consistency(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 15: VBench subject (DINOv2) / background (CLIP) / I2V consistency."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vbench_consistency")]
    if not todo:
        logger.info("Step 15: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 15: VBench Consistency — %d/%d videos", len(todo), len(videos))

    from evaluation.tools.backends.dino_backend import DINOBackend

    device = _vbench_device()
    dino = DINOBackend(device=device)
    dino.load()

    tool = VBenchConsistencyTool(cache_dir=cache_dir, dino_backend=dino)
    try:
        for video_path in tqdm(todo, desc="  Step 15 · VBench consistency", unit="video"):
            _run_vbench_tool(tool, video_path, cache_dir)
    finally:
        dino.unload()


def step16_vbench_quality(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 16: VBench imaging quality (MUSIQ) + aesthetic quality (LAION)."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vbench_quality")]
    if not todo:
        logger.info("Step 16: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 16: VBench Quality — %d/%d videos", len(todo), len(videos))

    from evaluation.tools.backends.musiq_backend import MUSIQBackend
    from evaluation.tools.backends.aesthetic_backend import LAIONAestheticBackend

    device = _vbench_device()
    musiq = MUSIQBackend(device=device)
    musiq.load()
    aesthetic = LAIONAestheticBackend(device=device)

    # Prefer head-only mode when all videos have cached CLIP features
    # (from Step 14) — avoids loading the full ~1.7 GB CLIP model.
    all_have_clip = all(
        (cache_dir / _video_id(v) / "clip_features" / "features.npy").exists()
        for v in todo
    )
    if all_have_clip:
        aesthetic.load_head_only()
    else:
        aesthetic.load()

    tool = VBenchQualityTool(
        cache_dir=cache_dir, musiq_backend=musiq, aesthetic_backend=aesthetic,
    )
    try:
        for video_path in tqdm(todo, desc="  Step 16 · VBench quality", unit="video"):
            _run_vbench_tool(tool, video_path, cache_dir)
    finally:
        musiq.unload()
        aesthetic.unload()


def step17_vbench_alignment(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 17: VBench prompt alignment — scene/color/style/overall + temporal style."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vbench_alignment")]
    if not todo:
        logger.info("Step 17: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 17: VBench Alignment — %d/%d videos", len(todo), len(videos))

    from evaluation.tools.backends.viclip_backend import ViCLIPBackend

    device = _vbench_device()
    clip = CLIPBackend(device=device)
    clip.load()
    viclip = ViCLIPBackend(device=device)
    viclip.load()

    resolver = VBenchPromptResolver()
    tool = VBenchAlignmentTool(cache_dir=cache_dir, clip_backend=clip, viclip_backend=viclip)
    try:
        for video_path in tqdm(todo, desc="  Step 17 · VBench alignment", unit="video"):
            prompt = resolver.resolve(str(video_path))
            if prompt is None:
                logger.info("  Skipping %s — no prompt resolved (original video?)", video_path.name)
                continue
            _run_vbench_tool(tool, video_path, cache_dir, prompt=prompt)
    finally:
        clip.unload()
        viclip.unload()


def step18_vbench_motion(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 18: VBench temporal flickering / motion smoothness / dynamic degree (CPU)."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vbench_motion")]
    if not todo:
        logger.info("Step 18: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 18: VBench Motion — %d/%d videos", len(todo), len(videos))

    tool = VBenchMotionTool(cache_dir=cache_dir)
    for video_path in tqdm(todo, desc="  Step 18 · VBench motion", unit="video"):
        _run_vbench_tool(tool, video_path, cache_dir)


def step19_vbench_semantic(
    videos: List[Path], cache_dir: Path, viz_enabled: bool,
) -> None:
    """Step 19: VBench semantic proxies (CPU) + aggregate ``vbench.json``."""
    todo = [v for v in videos if not _is_cached(cache_dir, v, "vbench")]
    if not todo:
        logger.info("Step 19: All %d videos already cached — skipping.", len(videos))
        return
    logger.info("Step 19: VBench Semantic + aggregation — %d/%d videos",
                len(todo), len(videos))

    resolver = VBenchPromptResolver()
    tool = VBenchSemanticTool(cache_dir=cache_dir)
    for video_path in tqdm(todo, desc="  Step 19 · VBench semantic", unit="video"):
        prompt = resolver.resolve(str(video_path))
        if prompt is None:
            logger.info("  Skipping %s — no prompt resolved (original video?)", video_path.name)
            continue
        res = _run_vbench_tool(tool, video_path, cache_dir, prompt=prompt)
        if res is not None:
            try:
                _aggregate_vbench(cache_dir, video_path)
            except (FileNotFoundError, ValueError) as e:
                logger.warning(
                    "Skipping VBench aggregation for %s — %s: %s",
                    video_path.name, type(e).__name__, e,
                )
        else:
            logger.warning(
                "Skipping VBench aggregation for %s — VBench semantic tool failed or was skipped",
                video_path.name,
            )


# Map each VBench sub-cache to the dimensions it contributes to the summary.
_VBENCH_SOURCES = {
    "vbench_consistency": ["subject_consistency", "background_consistency",
                           "i2v_consistency"],
    "vbench_motion": ["temporal_flickering", "motion_smoothness", "dynamic_degree"],
    "vbench_quality": ["imaging_quality", "aesthetic_quality"],
    "vbench_alignment": ["scene", "color", "appearance_style", "temporal_style",
                         "overall_consistency"],
    "vbench_semantic": ["object_class", "multiple_objects", "human_action",
                        "spatial_relationship"],
}


def _aggregate_vbench(cache_dir: Path, video_path: Path) -> None:
    """Merge the five ``vbench_*`` caches into a single flat ``vbench.json``.

    Every dimension becomes a top-level float. All five sub-caches must exist
    and every dimension must have a numeric score — a missing cache or a
    non-numeric score raises (fail loud).
    """
    vid = _video_id(video_path)
    vid_dir = cache_dir / vid

    scores: Dict[str, Any] = {}
    backbones: Dict[str, Any] = {}
    prompt_used = None

    for source, dims in _VBENCH_SOURCES.items():
        path = vid_dir / f"{source}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"VBench aggregation: required cache {path} is missing. Run the "
                f"step that produces '{source}' before aggregation."
            )
        with open(path, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
        data = wrapper.get("data", {})
        meta = wrapper.get("metadata", {})
        backbones.update(meta.get("backbones", {}))
        if meta.get("prompt_used"):
            prompt_used = meta["prompt_used"]
        for d in dims:
            entry = data.get(d)
            score = entry.get("score") if isinstance(entry, dict) else entry
            if not isinstance(score, (int, float)):
                raise ValueError(
                    f"VBench aggregation: dimension '{d}' in {path.name} has a "
                    f"non-numeric score ({score!r})."
                )
            scores[d] = float(score)

    summary = {
        "scores": scores,
        "mean_score": float(np.mean(list(scores.values()))),
        "num_dimensions": len(scores),
        "num_scored": len(scores),
    }
    _save_tool_cache(
        cache_dir, video_path, "vbench", summary,
        metadata={
            "exact_vbench": False,
            "scored_segment": "full_concatenated_video",
            "prompt_used": prompt_used,
            "backbones": backbones,
        },
    )


# =========================================================================
# Phase-based Pipeline Execution
# =========================================================================

# Phase → step mapping (dependency-ordered)
# Phase 1: VLM discovery — no upstream dependencies
# Phase 2: Non-VLM steps — detection, depth, pose, computed, tracking, flow,
#          scene flow (needs detection), CLIP (no deps)
# Phase 3: VLM post-detection — material, relations, captions (all need detection)
PHASE_STEPS = {
    1: [1],
    2: [2, 3, 4, 5, 6, 8, 9, 13, 14, 22],
    3: [7, 10, 11, 12],
    4: [15, 16, 17, 18, 19],
    5: [20],  # paired pixel metrics — generated sets only, needs
              # --original-videos-root (skipped otherwise)
    6: [21],  # V-JEPA 2 windowed video embeddings (originals + generated)
}

# Steps that share a single VLM load within their phase
VLM_SESSION_STEPS = {1, 7, 10, 11, 12}


def _run_vlm_session(
    step_nums: List[int],
    videos: List[Path],
    cache_dir: Path,
    viz_enabled: bool,
) -> None:
    """Run all VLM-dependent steps in a single load/unload session."""
    vlm = VLMBackend.from_config()
    vlm.load()
    logger.info("VLM session started — sharing model across steps %s",
                sorted(step_nums))

    try:
        for step_num in sorted(step_nums):
            name, func = ALL_STEPS[step_num]
            logger.info("=" * 60)
            logger.info("STEP %d: %s (VLM session)", step_num, name)
            logger.info("=" * 60)

            step_start = time.time()
            func(videos, cache_dir, viz_enabled=viz_enabled, vlm=vlm)
            elapsed = time.time() - step_start
            logger.info("Step %d completed in %.1f seconds.", step_num, elapsed)
    finally:
        vlm.unload()
        logger.info("VLM session ended — model unloaded.")


def _build_forwarded_argv(args) -> List[str]:
    """Rebuild CLI arguments to forward to a phase subprocess.

    Excludes ``--phase`` (set by the orchestrator) and re-serialises
    all other flags so the child process sees the same configuration.

    .. note::
        We forward the **resolved** ``--video-dir`` and ``--cache-dir``
        directly and omit ``--dataset`` because the orchestrator has
        already appended the dataset name to ``cache_dir``.  Including
        ``--dataset`` again would cause the child to double-append it.
    """
    argv: List[str] = []
    # Forward resolved paths (dataset already baked into cache_dir)
    if args.video_dir is not None:
        argv.extend(["--video-dir", str(args.video_dir)])
    if args.cache_dir is not None:
        argv.extend(["--cache-dir", str(args.cache_dir)])
    # NOTE: --dataset is deliberately omitted — cache_dir already includes it
    if args.config:
        argv.extend(["--config", str(args.config)])
    if args.steps:
        argv.extend(["--steps", args.steps])
    if args.limit is not None:
        argv.extend(["--limit", str(args.limit)])
    if getattr(args, "smoke_test", False):
        argv.append("--smoke-test")
    if args.shard:
        argv.extend(["--shard", args.shard])
    if getattr(args, "frame_skip", None) is not None:
        argv.extend(["--frame-skip", str(args.frame_skip)])
    if args.suffix:
        argv.extend(["--suffix", args.suffix])
    if getattr(args, "iteration", None) is not None:
        argv.extend(["--iteration", str(args.iteration)])
    if args.no_viz:
        argv.append("--no-viz")
    if getattr(args, "force_steps", None):
        argv.extend(["--force-steps", args.force_steps])
    if getattr(args, "video_id", None):
        argv.extend(["--video-id"] + args.video_id)
    if getattr(args, "generation_model", None):
        argv.extend(["--generation-model", args.generation_model])
    if getattr(args, "generation_setting", None):
        argv.extend(["--generation-setting", args.generation_setting])
    if getattr(args, "original_videos_root", None) is not None:
        argv.extend(["--original-videos-root", str(args.original_videos_root)])
    if getattr(args, "segments_root", None) is not None:
        argv.extend(["--segments-root", str(args.segments_root)])
    if getattr(args, "discovery_union_root", None) is not None:
        argv.extend(["--discovery-union-root", str(args.discovery_union_root)])
    if getattr(args, "always_prompts", None):
        argv.extend(["--always-prompts", args.always_prompts])
    return argv


def _run_phase_subprocess(phase: int, argv: List[str]) -> None:
    """Spawn a child process for one pipeline phase and wait for completion.

    Uses ``start_new_session=True`` to place the child and all its
    descendants (including vLLM EngineCore workers) in a new process
    group.  On completion or failure the entire group is killed with
    ``SIGTERM`` so no orphaned GPU processes remain.
    """
    cmd = [
        sys.executable, "-m", "evaluation.run_tools",
        "--phase", str(phase),
    ] + argv

    logger.info("=" * 60)
    logger.info("PHASE %d: Launching subprocess", phase)
    logger.info("  Command: %s", " ".join(cmd))
    logger.info("=" * 60)

    # start_new_session is POSIX-only (creates a new process group for
    # clean killpg cleanup). On Windows fall back to default behaviour.
    use_new_session = hasattr(os, "killpg")
    proc = subprocess.Popen(cmd, start_new_session=use_new_session)
    try:
        returncode = proc.wait()
    except BaseException:
        # On interrupt / exception, kill the entire process group
        if hasattr(os, "killpg"):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
        else:
            proc.terminate()
        raise
    finally:
        # Safety: kill any straggler processes (EngineCore, NCCL workers)
        if hasattr(os, "killpg"):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass  # already dead — good
        else:
            proc.terminate()

    if returncode != 0:
        raise RuntimeError(
            f"Phase {phase} subprocess failed with return code {returncode}. "
            f"Check logs above for details."
        )
    logger.info(
        "PHASE %d: Subprocess completed successfully. "
        "All GPU memory and vLLM instances freed.", phase,
    )


# =========================================================================
# Viz-only: retroactive visualisation from existing caches
# =========================================================================


def _generate_viz_for_step(
    step_num: int,
    videos: List[Path],
    cache_dir: Path,
) -> None:
    """Generate visualisations for already-cached videos (no GPU needed).

    Reads cache JSON / .npy files and renders annotated PNGs into each
    video's ``viz/<step_name>/`` directory.  Skips videos that already
    have viz PNGs or lack the required cache.
    """
    viz_cfg = load_viz_config()
    target_fps = viz_cfg["fps"]

    dispatch = {
        1: _viz_only_step1,
        2: _viz_only_step2,
        3: _viz_only_step3,
        4: _viz_only_step4,
        5: _viz_only_step5,
        6: _viz_only_step6,
        7: _viz_only_step7,
        8: _viz_only_step8,
        9: _viz_only_step9,
        10: _viz_only_step10,
        11: _viz_only_step11,
        12: _viz_only_step12,
        13: _viz_only_step13,
        14: _viz_only_step14,
    }

    fn = dispatch.get(step_num)
    if fn is None:
        logger.info(
            "Step %d has no visualisation support — skipping viz-only.", step_num
        )
        return

    viz_name = STEP_VIZ_NAMES.get(step_num, [None])[0]
    cache_names = STEP_CACHE_NAMES.get(step_num, [])
    primary_cache = cache_names[0] if cache_names else None

    # Filter: cache must exist AND viz must be missing
    todo = []
    for v in videos:
        if primary_cache and _is_cached(cache_dir, v, primary_cache):
            if viz_name and not _has_viz(cache_dir, v, viz_name):
                todo.append(v)

    if not todo:
        logger.info(
            "Step %d viz: all %d videos already visualised or uncached — skipping.",
            step_num, len(videos),
        )
        return

    step_label = ALL_STEPS.get(step_num, ("?",))[0]
    logger.info(
        "Step %d viz-only: generating %s visualisations for %d/%d videos",
        step_num, step_label, len(todo), len(videos),
    )

    for video_path in tqdm(todo, desc=f"  Step {step_num} · Viz", unit="video"):
        try:
            fn(video_path, cache_dir, target_fps)
        except Exception:
            logger.exception(
                "  Viz generation failed for step %d on '%s'", step_num, video_path
            )


def _load_cache_data(cache_dir: Path, video_path: Path, cache_name: str) -> Optional[dict]:
    """Load the ``data`` dict from a tool cache JSON, or None."""
    vid = _video_id(video_path)
    path = cache_dir / vid / f"{cache_name}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        wrapper = json.load(f)
    # ToolResult format has "data" key; vlm_discovery / boxer_3d_obbs are raw
    if "data" in wrapper:
        return wrapper["data"]
    return wrapper


def _read_native_frames(
    video_path: Path, wanted_indices,
) -> Dict[int, np.ndarray]:
    """Decode the requested NATIVE frame indices SEQUENTIALLY as RGB.

    Caches are keyed by native frame index defined by *decode order* — the
    perception pipeline builds them via
    :func:`evaluation.tools.video_loading.load_video_frames`, which walks the
    stream with ``cap.grab()`` / ``cap.retrieve()`` and counts every grabbed
    frame.  To overlay a prediction on the exact frame the tool ran on, viz
    must resolve a native index the SAME way.

    ``cap.set(CAP_PROP_POS_FRAMES, i)`` is a *timestamp* seek: on
    variable-frame-rate video (the dataset originals) it lands on a different
    frame than sequential decode, so overlays end up on the wrong frame.  This
    helper never seeks — it grabs frames in order and retrieves only the ones
    requested.

    Parameters
    ----------
    video_path : Path
        Video to decode.
    wanted_indices : iterable of int
        Native frame indices to return.

    Returns
    -------
    dict
        ``{native_index: HxWx3 uint8 RGB}``.  Indices past the end of the
        stream (or that fail to decode) are simply omitted.
    """
    wanted = {int(i) for i in wanted_indices}
    out: Dict[int, np.ndarray] = {}
    if not wanted:
        return out
    max_idx = max(wanted)
    cap = cv2.VideoCapture(str(video_path))
    try:
        idx = 0
        while idx <= max_idx:
            if not cap.grab():
                break
            if idx in wanted:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return out


def _frame_count(video_path: Path) -> int:
    """Best-effort native frame count (property read, no seek)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def _sam3_stretch_interval(cache_dir: Path, video_path: Path) -> int:
    """Interval by which SAM3 detection/graph keys were stretched.

    ``track_video`` runs at ``frame_interval=1`` (run_tools does not pass one),
    so the tracker's trajectory frame numbers are already NATIVE indices — but
    run_tools then multiplies them by ``get_frame_interval()`` (``run_tools``
    "rescale frame indices" block), leaving ``object_detector`` /
    ``object_tracker`` / ``scene_graph_builder`` keyed by ``native * interval``.

    The genuine build-time interval is recorded in ``object_detector.json``'s
    metadata (``_save_tool_cache`` sets it), so read it from there rather than
    the live config — the caches may have been built with a different
    ``--frame-skip`` than the current viz run.
    """
    vid = _video_id(video_path)
    path = cache_dir / vid / "object_detector.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f).get("metadata", {})
        fi = int(meta.get("frame_interval", 0) or 0)
        if fi > 0:
            return fi
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return get_frame_interval()


def _unstretch_frame_keys(frame_dict: dict, interval: int) -> dict:
    """Divide SAM3-stretched frame keys back to true native indices.

    ``{ "0":…, "4":…, "8":… }`` with interval 4 → ``{ "0":…, "1":…, "2":… }``.
    A no-op when ``interval <= 1``.  Keys are strings on both ends to match the
    ``frame_dict.get(str(fi))`` lookups the viz uses.
    """
    if interval <= 1:
        return {str(k): v for k, v in frame_dict.items()}
    return {str(int(k) // interval): v for k, v in frame_dict.items()}


# -- Per-step viz-only implementations ------------------------------------


def _viz_only_step1(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 1: VLM discovery — overlay object names."""
    data = _load_cache_data(cache_dir, video_path, "vlm_discovery")
    if not data:
        return
    vid = _video_id(video_path)
    objects = data.get("objects", [])
    frame_objects = data.get("frame_objects", {})
    if not objects:
        return
    video_fps = get_video_fps(str(video_path))
    total_f = _frame_count(video_path)
    wanted = [fi for fi in range(total_f)
              if should_visualise(fi, video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        labels = frame_objects.get(str(fi), objects)
        viz_img = draw_text_labels(frames[fi], labels)
        save_viz_frame(cache_dir, vid, "vlm_discovery", fi, viz_img)


def _viz_only_step2(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 2: Object detector — bboxes + mask overlays."""
    data = _load_cache_data(cache_dir, video_path, "object_detector")
    if not data:
        return
    vid = _video_id(video_path)
    frame_detections = data.get("frame_detections", {})
    if not frame_detections:
        return
    # SAM3 detection keys are stretched by the build interval — divide back
    # to true native frame indices so overlays land on the right frame.
    interval = _sam3_stretch_interval(cache_dir, video_path)
    frame_detections = _unstretch_frame_keys(frame_detections, interval)
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in frame_detections
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        dets = frame_detections.get(str(fi), [])
        if dets:
            viz_img = draw_bboxes_and_masks(frames[fi], dets)
            save_viz_frame(cache_dir, vid, "object_detector", fi, viz_img)


def _viz_only_step3(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 3: Depth — side-by-side frame + colourised depth map."""
    vid = _video_id(video_path)
    depth_maps_dir = cache_dir / vid / "depth_maps"
    if not depth_maps_dir.is_dir():
        return
    video_fps = get_video_fps(str(video_path))
    avail = []
    for p in depth_maps_dir.glob("frame_*.npy"):
        m = re.match(r"frame_(\d+)\.npy$", p.name)
        if m:
            avail.append(int(m.group(1)))
    wanted = [fi for fi in sorted(set(avail))
              if should_visualise(fi, video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        npy_path = depth_maps_dir / f"frame_{fi:04d}.npy"
        if not npy_path.exists():
            continue
        depth_map = np.load(str(npy_path))
        viz_img = overlay_depth_colormap(frames[fi], depth_map)
        save_viz_frame(cache_dir, vid, "depth_estimator", fi, viz_img)


def _viz_only_step4(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 4: BoxerNet 3D OBBs — wireframes + gravity arrow."""
    data = _load_cache_data(cache_dir, video_path, "boxer_3d_obbs")
    if not data:
        return
    vid = _video_id(video_path)
    obb_data = data.get("per_frame_obbs", {})
    gravity = data.get("gravity_direction", [0, -1, 0])
    if not obb_data:
        return
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in obb_data
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    if not frames:
        return
    # Build intrinsics from the (native-resolution) decoded frame.
    h, w = next(iter(frames.values())).shape[:2]
    fx = fy = float(w)
    intrinsics = np.array([[fx, 0, w / 2.0], [0, fy, h / 2.0], [0, 0, 1]])
    for fi in sorted(frames):
        obbs = obb_data.get(str(fi))
        if not obbs:
            continue
        viz_img = draw_obb_wireframe(frames[fi], obbs, intrinsics)
        viz_img = draw_gravity_arrow(viz_img, gravity)
        save_viz_frame(cache_dir, vid, "boxer_3d", fi, viz_img)


def _viz_only_step5(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 5: VitPose — skeleton overlays."""
    data = _load_cache_data(cache_dir, video_path, "vitpose_poses")
    if not data:
        return
    vid = _video_id(video_path)
    poses = data.get("poses", {})
    if not poses:
        return
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in poses
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        frame_poses = poses.get(str(fi), [])
        if frame_poses:
            viz_img = draw_skeleton(frames[fi], frame_poses)
            save_viz_frame(cache_dir, vid, "vitpose_poses", fi, viz_img)


def _viz_only_step6(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 6: Scene graph — node bboxes + relation arrows."""
    data = _load_cache_data(cache_dir, video_path, "scene_graph_builder")
    if not data:
        return
    vid = _video_id(video_path)
    frame_graphs = data.get("frame_graphs", {})
    if not frame_graphs:
        return
    # scene_graph_builder is built from the SAM3 detections, so its keys carry
    # the same interval stretch — divide back to native frame indices.
    interval = _sam3_stretch_interval(cache_dir, video_path)
    frame_graphs = _unstretch_frame_keys(frame_graphs, interval)
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in frame_graphs
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        graph = frame_graphs.get(str(fi))
        if graph and graph.get("edges"):
            viz_img = draw_scene_graph(
                frames[fi], graph.get("nodes", []), graph.get("edges", []),
            )
            save_viz_frame(cache_dir, vid, "scene_graph", fi, viz_img)


def _viz_only_step7(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 7: Material classification — text labels on frame 0."""
    data = _load_cache_data(cache_dir, video_path, "material_classifier")
    if not data:
        return
    vid = _video_id(video_path)
    obj_materials = data.get("object_materials", {})
    if not obj_materials:
        return
    labels = []
    for obj_name, props in obj_materials.items():
        if isinstance(props, dict):
            mat = props.get("material_type", props.get("material", "unknown"))
            rigidity = props.get("rigidity", props.get("hardness", ""))
            surface = props.get("surface", "")
            details = ", ".join(v for v in [mat, rigidity, surface] if v)
            labels.append(f"{obj_name}: {details}" if details else f"{obj_name}: unknown")
    if labels:
        cap = cv2.VideoCapture(str(video_path))
        ret, bgr = cap.read()
        cap.release()
        if ret:
            frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            viz_img = draw_text_labels(frame, labels, position="bottom_left")
            save_viz_frame(cache_dir, vid, "material_classifier", 0, viz_img)


def _viz_only_step8(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 8: CoTracker — per-object point trails."""
    data = _load_cache_data(cache_dir, video_path, "point_tracker")
    if not data:
        return
    vid = _video_id(video_path)
    if not data.get("object_tracks"):
        return
    video_fps = get_video_fps(str(video_path))
    total_f = _frame_count(video_path)
    wanted = [fi for fi in range(total_f)
              if should_visualise(fi, video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        viz_img = draw_cotracker_tracks(frames[fi], data, fi)
        save_viz_frame(cache_dir, vid, "point_tracker", fi, viz_img)


def _viz_only_step9(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 9: Optical flow — per-object flow arrows."""
    data = _load_cache_data(cache_dir, video_path, "optical_flow_estimator")
    if not data:
        return
    vid = _video_id(video_path)
    flow_data = data.get("object_flows", {})
    # Need detector bboxes for reference (SAM3-stretched → divide to native).
    det_data = _load_cache_data(cache_dir, video_path, "object_detector")
    frame_dets = det_data.get("frame_detections", {}) if det_data else {}
    interval = _sam3_stretch_interval(cache_dir, video_path)
    frame_dets = _unstretch_frame_keys(frame_dets, interval)
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in frame_dets
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        dets = frame_dets.get(str(fi), [])
        if dets:
            viz_img = draw_flow_arrows(frames[fi], flow_data, dets)
            save_viz_frame(cache_dir, vid, "optical_flow", fi, viz_img)


def _viz_only_step10(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 10: VLM scene graph — enriched relation overlay."""
    data = _load_cache_data(cache_dir, video_path, "scene_graph_builder_vlm")
    if not data:
        return
    vid = _video_id(video_path)
    frame_graphs = data.get("frame_graphs", {})
    if not frame_graphs:
        return
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in frame_graphs
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        graph = frame_graphs.get(str(fi))
        if graph and graph.get("edges"):
            viz_img = draw_scene_graph(
                frames[fi], graph.get("nodes", []), graph.get("edges", []),
            )
            save_viz_frame(cache_dir, vid, "scene_graph_vlm", fi, viz_img)


def _viz_only_step11(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 11: Frame captioning — caption text overlay."""
    data = _load_cache_data(cache_dir, video_path, "frame_captioner")
    if not data:
        return
    vid = _video_id(video_path)
    frame_captions = data.get("frame_captions", {})
    if not frame_captions:
        return
    video_fps = get_video_fps(str(video_path))
    wanted = [int(k) for k in frame_captions
              if should_visualise(int(k), video_fps, target_fps)]
    frames = _read_native_frames(video_path, wanted)
    for fi in sorted(frames):
        cap_data = frame_captions.get(str(fi))
        if cap_data:
            viz_img = render_caption_overlay(frames[fi], cap_data["caption"])
            save_viz_frame(cache_dir, vid, "frame_captioner", fi, viz_img)


def _viz_only_step12(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 12: Video captioning — grid of sampled frames + caption."""
    data = _load_cache_data(cache_dir, video_path, "video_captioner")
    if not data:
        return
    vid = _video_id(video_path)
    caption = data.get("caption", "")
    num_sample = data.get("num_frames_sampled", 8)
    if not caption:
        return
    # Load sampled frames (sequential decode; order preserved for the grid).
    total_f = _frame_count(video_path)
    n = min(num_sample, total_f)
    indices = np.linspace(0, total_f - 1, n, dtype=int).tolist() if n > 0 else []
    frames = _read_native_frames(video_path, indices)
    sampled = [frames[fi] for fi in indices if fi in frames]
    if sampled:
        grid_img = render_video_caption_grid(sampled, caption)
        save_viz_frame(cache_dir, vid, "video_captioner", 0, grid_img)


def _viz_only_step13(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 13: Scene flow — colourised 3D magnitude + per-object arrows."""
    _viz_scene_flow(cache_dir, video_path, target_fps)


def _viz_only_step14(video_path: Path, cache_dir: Path, target_fps: int) -> None:
    """Step 14: CLIP — embedding diagnostics overlay."""
    data = _load_cache_data(cache_dir, video_path, "clip_extractor")
    if not data:
        return
    _viz_clip(cache_dir, video_path, data, target_fps)


# =========================================================================
# Main
# =========================================================================

# =========================================================================
# Step 20: Paired pixel metrics (phase 5)
# =========================================================================

# Set from CLI in main(); step 20 is a no-op without an originals root.
_PIXEL_ORIGINALS_ROOT: Optional[Path] = None
_PIXEL_SEGMENTS_ROOT: Optional[Path] = None

_EXT_SUFFIX_RE = re.compile(r"__ext\d+p?\d*s$")
_SEG_BASE_RE = re.compile(r"^(.+_seg\d+)")


def _find_original_video(root: Path, stem: str) -> Optional[Path]:
    """Locate the original segment mp4 for a generated video's stem.

    Falls back to the ``{video_id}_seg{N}`` base when the time-window
    suffix differs between naming schemes (closed-model clips are named
    after the CONTEXT window while segment files carry the full-segment
    window, e.g. ``..._seg0_0p040_2p433`` vs ``..._seg0_0p040_3p445``).
    """
    direct = root / f"{stem}.mp4"
    if direct.exists():
        return direct
    matches = sorted(root.rglob(f"{stem}.mp4"))
    if matches:
        return matches[0]
    m = _SEG_BASE_RE.match(stem)
    if m:
        base = m.group(1)
        matches = sorted(root.glob(f"{base}_*.mp4")) or \
            sorted(root.rglob(f"{base}_*.mp4"))
        if matches:
            return matches[0]
        exact_base = root / f"{base}.mp4"
        if exact_base.exists():
            return exact_base
    return None


def step20_pixel_metrics(
    videos: List[Path], cache_dir: Path, viz_enabled: bool = False,
) -> None:
    """Step 20: paired LPIPS/SSIM/tLP + boundary panel (phase 5).

    Runs only on GENERATED videos: for each one it locates the paired
    original mp4 under ``--original-videos-root``, builds the temporal
    alignment from the cache-side ``alignment.json`` (mirrored generation
    sidecar) + segment metadata, decodes aligned frames from both videos
    and writes ``pixel_metrics.json`` — a normal step cache consumed by
    scoring axis J.
    """
    if _PIXEL_ORIGINALS_ROOT is None:
        logger.info(
            "Step 20: no --original-videos-root provided — skipping "
            "(pixel metrics need the paired original videos)."
        )
        return
    todo = [v for v in videos if not _is_cached(cache_dir, v, "pixel_metrics")]
    if not todo:
        logger.info(
            "Step 20: All %d videos already cached — skipping.", len(videos)
        )
        return

    from evaluation.scoring.alignment import build_alignment
    from evaluation.scoring.cache_io import load_segment_metadata
    from evaluation.tools.pixel_metrics import (
        LpipsModel,
        compute_pixel_metrics_pair,
        probe_video,
    )

    logger.info("Step 20: Pixel metrics — %d/%d videos", len(todo), len(videos))
    lpips_model = LpipsModel()
    for video in tqdm(todo, desc="pixel_metrics"):
        vid_dir = cache_dir / _video_id(video)
        align_meta: Dict[str, Any] = {}
        align_file = vid_dir / "alignment.json"
        if align_file.exists():
            try:
                align_meta = json.loads(align_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                align_meta = {}

        stem = _EXT_SUFFIX_RE.sub("", video.stem)
        orig_video = _find_original_video(_PIXEL_ORIGINALS_ROOT, stem)
        if orig_video is None:
            logger.warning(
                "Step 20: no original video for %s under %s — skipping.",
                stem, _PIXEL_ORIGINALS_ROOT,
            )
            continue

        gen_n, gen_fps_probe = probe_video(video)
        orig_n, orig_fps_probe = probe_video(orig_video)
        if gen_n == 0 or orig_n == 0:
            logger.warning("Step 20: unreadable video pair for %s.", stem)
            continue
        seg_meta = load_segment_metadata(_PIXEL_SEGMENTS_ROOT, stem)
        if not seg_meta.get("fps") and orig_fps_probe > 0:
            seg_meta = {**seg_meta, "fps": orig_fps_probe}
        gen_fps = float(
            align_meta.get("gen_fps") or gen_fps_probe or 16.0
        )
        spec = build_alignment(
            seg_meta, orig_n, gen_n, gen_fps, align_meta or None,
        )
        try:
            data = compute_pixel_metrics_pair(
                orig_video, video, spec, lpips_model,
            )
        except Exception:
            logger.exception("Step 20: failed for %s — skipping.", stem)
            continue
        if not data:
            logger.warning("Step 20: no comparable frames for %s.", stem)
            continue
        _save_tool_cache(
            cache_dir, video, "pixel_metrics", data,
            metadata={
                "orig_video": str(orig_video),
                "comparison_mode": spec.mode,
                "alignment_exact": spec.exact,
                "gen_start": spec.gen_start,
                "pnr_frame": spec.pnr_frame,
            },
        )


ALL_STEPS = {
    1: ("VLM Object Discovery", step1_vlm_discovery),
    2: ("SAM3 Detect+Segment+Track", step2_sam3_detect_track),
    3: ("DA3 Depth+Pose", step3_depth_estimation),
    4: ("BoxerNet 3D OBB Lifting", step4_boxer_3d_lifting),
    5: ("VitPose Human Pose", step5_vitpose),
    6: ("Computed Tools", step6_computed_tools),
    7: ("VLM Material Classification", step7_material_classification),
    8: ("CoTracker3 Point Tracking", step8_point_tracking),
    9: ("MEMFOF Optical Flow", step9_optical_flow),
    10: ("VLM Scene Graph Relations", step10_vlm_scene_graph_relations),
    11: ("Frame Captioning", step11_frame_captioning),
    12: ("Video Captioning", step12_video_captioning),
    13: ("ZeroMSF Scene Flow", step13_scene_flow),
    14: ("CLIP Feature Extraction", step14_clip_features),
    15: ("VBench Consistency", step15_vbench_consistency),
    16: ("VBench Quality", step16_vbench_quality),
    17: ("VBench Alignment", step17_vbench_alignment),
    18: ("VBench Motion", step18_vbench_motion),
    19: ("VBench Semantic + Aggregate", step19_vbench_semantic),
    20: ("Paired Pixel Metrics", step20_pixel_metrics),
    21: ("V-JEPA 2 Embeddings", step21_vjepa2_features),
    22: ("Instance Appearance", step22_instance_appearance),
}


def main():
    parser = argparse.ArgumentParser(
        description="Run perception tool pipeline on videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing video files. "
            "If omitted, resolved from config datasets.<dataset>.video_dir."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Cache directory for tool outputs. "
            "If omitted, uses cache_dir from config (default: ~/.cache/video_eval)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name (e.g. 'assembly', 'oops'). Creates cache under <cache-dir>/<dataset>/.",
    )
    parser.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated step numbers to run (default: all). E.g. '1,2,3'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to the first N videos (useful for testing). E.g. --limit 1.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Smoke-test mode: validate the pipeline (especially new model "
            "steps) on a single video. Forces --limit 1 (unless --limit is "
            "set higher), forces visualisations ON, and prints a per-step "
            "PASS/FAIL summary at the end so you can confirm each tool's "
            "cache + viz were produced before launching the full run."
        ),
    )
    parser.add_argument(
        "--suffix",
        type=str,
        choices=["original", "gen", "none"],
        default="none",
        help="Video ID suffix: 'original', 'gen' (use with --iteration), or 'none'.",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        default=0,
        help="Generation iteration number (used with --suffix gen). E.g. --iteration 3.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable all debug visualisations (overrides config).",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help=(
            "Generate missing visualisations from existing caches without "
            "running any computation or loading GPU backends. Use with "
            "--steps to target specific steps. E.g. --viz-only --steps 2,5,8"
        ),
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help=(
            "Video sharding for multi-process runs. Format: N/M where N is "
            "the 0-indexed shard ID and M is the total number of shards. "
            "E.g. --shard 0/3 processes videos 0,3,6,...; --shard 1/3 processes 1,4,7,..."
        ),
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help=(
            "Temporal subsampling: process one frame, then skip N. "
            "0 = every frame, 1 = every 2nd frame, 2 = every 3rd frame, "
            "etc. Applies to every frame-loading step and the GPU worker "
            "subprocesses EXCEPT steps 8 (CoTracker), 9 (MEMFOF flow) and "
            "13 (scene flow), which always run at full frame rate. Cached "
            "frame keys are NATIVE frame numbers (decimated steps only "
            "have keys at multiples of skip+1); each cache records its "
            "frame_interval in metadata. Default comes from "
            "pipeline.frame_skip in the config (currently 2). Use a "
            "consistent value across original/generated caches that will "
            "be scored against each other."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to evaluation config YAML (e.g. configs/evaluation/evaluation_utd.yaml "
            "or configs/evaluation/evaluation_pragya.yaml). Overrides auto-detection."
        ),
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5, 6],
        help=(
            "Run a specific pipeline phase only (used internally by the "
            "orchestrator). Phase 1: VLM discovery. Phase 2: non-VLM steps. "
            "Phase 3: VLM post-detection steps. Phase 4: VBench metrics "
            "(needs phase 2/3 caches). Phase 5: paired pixel metrics "
            "(generated sets only; needs --original-videos-root). Phase 6: "
            "V-JEPA 2 video embeddings. If omitted, runs all phases "
            "sequentially as isolated subprocesses."
        ),
    )
    parser.add_argument(
        "--original-videos-root",
        type=Path,
        default=None,
        help=(
            "Root directory containing the ORIGINAL segment mp4s, searched "
            "recursively by stem. Enables step 20 (paired pixel metrics: "
            "LPIPS/SSIM/tLP + boundary panel) when running on a generated "
            "set. Without it phase 5 is skipped."
        ),
    )
    parser.add_argument(
        "--segments-root",
        type=Path,
        default=None,
        help=(
            "Segments root containing <segment>/metadata.json "
            "(pnr_frame_relative + fps). Used by step 20 to anchor the "
            "boundary panel when the alignment sidecar lacks PNR info."
        ),
    )
    parser.add_argument(
        "--force-steps",
        type=str,
        default=None,
        help=(
            "Comma-separated step numbers whose caches should be DELETED "
            "before running, forcing re-processing. E.g. --force-steps 2 "
            "deletes object_detector.json and object_tracker.json for all "
            "videos so step 2 re-runs with the latest code."
        ),
    )
    parser.add_argument(
        "--video-id",
        type=str,
        nargs="+",
        default=None,
        help=(
            "One or more video IDs (filename stems without extension) to "
            "process. Only videos whose stem matches one of these IDs will "
            "be included. Supports substring matching: if the provided ID "
            "is a substring of the filename stem, it counts as a match. "
            "E.g. --video-id ood_oops_3670_seg0_5p050_7p294"
        ),
    )
    parser.add_argument(
        "--generation-model",
        type=str,
        default=None,
        choices=["wan2.7", "pixverse"],
        help="Closed-source generation model (wan2.7 or pixverse)."
    )
    parser.add_argument(
        "--generation-setting",
        type=str,
        default=None,
        choices=["zero_shot", "detection", "textual_anticipation"],
        help="Generation setting (zero_shot, detection, or textual_anticipation)."
    )
    parser.add_argument(
        "--always-prompts",
        type=str,
        default=None,
        help=(
            "Comma-separated classes added to EVERY video's step-2 detection prompts "
            "(e.g. 'person,hand'). The VLM's per-video discovery misses the subject on "
            "many clips - no OOPS original in the pilot sample named a person except one - "
            "and a class the detector never sought is missing evidence, not an absent object. "
            "Changes what the caches contain, so it must be constant across a comparison."
        ),
    )
    parser.add_argument(
        "--discovery-union-root",
        type=Path,
        default=None,
        help=(
            "Original cache root (e.g. .../VideoWorldOODCache/<dataset>). Step 2 then "
            "detects each generated video with the UNION of its own discovered objects and "
            "the paired original's, so the original's entities are searched for in the "
            "generation instead of silently missing (review 11)."
        ),
    )
    args = parser.parse_args()
    if args.discovery_union_root is not None:
        os.environ[DISCOVERY_UNION_ENV] = str(args.discovery_union_root)
    if args.always_prompts:
        os.environ[ALWAYS_PROMPTS_ENV] = args.always_prompts

    # Apply explicit config override before any config access
    if args.config:
        set_config_path(args.config)

    # ── Resolve paths from config ────────────────────────────────────
    from configs import load_base_config, get_cache_dir
    cfg = load_base_config()

    # Override config values with CLI arguments if provided
    if args.generation_model:
        cfg["generation_model"] = args.generation_model
    if args.generation_setting:
        cfg["generation_setting"] = args.generation_setting

    # Re-apply segments_root partitioning in case generation_model was overridden
    from configs import update_config_segments_root
    update_config_segments_root(cfg)

    # Resolve --frame-skip: CLI > config pipeline.frame_skip > 0.
    # Stored in the environment so GPU worker subprocesses and per-phase
    # subprocesses inherit the same temporal sampling.
    _pipe_cfg = cfg.get("pipeline") or {}
    frame_skip = (
        args.frame_skip if args.frame_skip is not None
        else int(_pipe_cfg.get("frame_skip", 0) or 0)
    )
    if frame_skip < 0:
        logger.error("--frame-skip must be >= 0 (got %d).", frame_skip)
        sys.exit(1)
    set_frame_skip(frame_skip)
    if frame_skip:
        logger.info(
            "Frame skip: %d — processing every %s frame (frame_interval=%d)",
            frame_skip,
            {2: "2nd", 3: "3rd"}.get(frame_skip + 1, f"{frame_skip + 1}th"),
            get_frame_interval(),
        )

    # Resolve --cache-dir: CLI > config cache_dir > default
    if args.cache_dir is None:
        args.cache_dir = get_cache_dir()
        logger.info("Cache directory (from config): %s", args.cache_dir)

    # Resolve --video-dir: CLI > config datasets.<dataset>.segments_root
    if args.video_dir is None and args.dataset:
        ds_cfg = cfg.get("datasets", {}).get(args.dataset)
        if ds_cfg and "segments_root" in ds_cfg:
            args.video_dir = Path(ds_cfg["segments_root"])
            logger.info(
                "Video directory (from config datasets.%s.segments_root): %s",
                args.dataset, args.video_dir,
            )
        else:
            logger.error(
                "No --video-dir provided and no datasets.%s.segments_root in config.",
                args.dataset,
            )
            sys.exit(1)
    elif args.video_dir is None:
        logger.error(
            "No --video-dir provided. Either pass --video-dir or "
            "--dataset (to resolve from config)."
        )
        sys.exit(1)

    # Apply --dataset to cache_dir: <cache_dir>/<dataset>/<video_id>/...
    if args.dataset:
        args.cache_dir = args.cache_dir / args.dataset
        logger.info("Dataset: %s", args.dataset)

    # Set global suffix
    set_video_suffix(args.suffix, args.iteration)

    # Step-20 (pixel metrics) configuration
    global _PIXEL_ORIGINALS_ROOT, _PIXEL_SEGMENTS_ROOT
    _PIXEL_ORIGINALS_ROOT = getattr(args, "original_videos_root", None)
    _PIXEL_SEGMENTS_ROOT = getattr(args, "segments_root", None)

    # ── Smoke-test mode ──────────────────────────────────────────────
    # Validate the pipeline (especially new model steps) on one video:
    # force --limit 1, force visualisations ON, override --no-viz.
    if getattr(args, "smoke_test", False):
        if args.limit is None or args.limit < 1:
            args.limit = 1
        if args.no_viz:
            logger.info("Smoke-test: overriding --no-viz (visualisations forced ON).")
            args.no_viz = False
        logger.info(
            "═" * 60 + "\n  SMOKE-TEST MODE: %d video(s), viz ON, "
            "per-step PASS/FAIL summary at end.\n" + "═" * 60,
            args.limit,
        )

    # Determine viz state
    viz_cfg = load_viz_config()
    viz_enabled = viz_cfg["enabled"] and not args.no_viz
    if getattr(args, "smoke_test", False):
        viz_enabled = True  # smoke test always renders viz, even if config disables it
    if getattr(args, "viz_only", False):
        viz_enabled = True  # --viz-only always enables viz
        if args.no_viz:
            logger.warning("--viz-only overrides --no-viz")
    if viz_enabled:
        logger.info("Visualisations ENABLED (%d FPS)", viz_cfg["fps"])
    else:
        logger.info("Visualisations DISABLED")

    # Discover videos
    videos = _discover_videos(args.video_dir)
    if not videos:
        logger.error("No videos found in %s", args.video_dir)
        sys.exit(1)

    # Filter by --video-id if provided
    if args.video_id:
        requested_ids = args.video_id
        filtered = []
        for v in videos:
            stem = v.stem
            # Match if the stem equals or contains any requested ID
            if any(rid == stem or rid in stem for rid in requested_ids):
                filtered.append(v)
        if not filtered:
            logger.error(
                "No videos matched --video-id %s (out of %d discovered).",
                requested_ids, len(videos),
            )
            # Show a few available stems to help the user
            sample = [v.stem for v in videos[:10]]
            logger.error("  Available stems (first 10): %s", sample)
            sys.exit(1)
        logger.info(
            "Filtered to %d video(s) matching --video-id %s (of %d discovered)",
            len(filtered), requested_ids, len(videos),
        )
        videos = filtered

    # Shuffle videos (deterministic by default for consistent sharding)
    _pipeline_cfg = cfg.get("pipeline") or {}
    _seed = _pipeline_cfg.get("seed", 42)
    logger.info("Shuffling videos with seed=%d (deterministic)", _seed)
    random.Random(_seed).shuffle(videos)

    # Apply --shard N/M (filter before --limit)
    if args.shard:
        try:
            shard_id, total_shards = (int(x) for x in args.shard.split("/"))
        except (ValueError, TypeError):
            logger.error("Invalid --shard format '%s'. Expected N/M (e.g. 0/3).", args.shard)
            sys.exit(1)
        if shard_id < 0 or shard_id >= total_shards or total_shards < 1:
            logger.error(
                "Invalid shard %d/%d. Need 0 <= N < M.", shard_id, total_shards
            )
            sys.exit(1)
        all_count = len(videos)
        videos = [v for i, v in enumerate(videos) if i % total_shards == shard_id]
        logger.info(
            "Shard %d/%d: %d videos (of %d total)",
            shard_id, total_shards, len(videos), all_count,
        )

    # Apply --limit
    if args.limit is not None and args.limit > 0:
        videos = videos[: args.limit]
        logger.info("Limiting to %d video(s) (--limit %d)", len(videos), args.limit)

    logger.info("Found %d videos in %s", len(videos), args.video_dir)
    logger.info("Cache directory: %s", args.cache_dir)
    if _VIDEO_SUFFIX:
        logger.info("Video ID suffix: %s", _VIDEO_SUFFIX)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Mirror generation alignment sidecars ({stem}.align.json) into the
    # per-video cache dirs so scoring can recover the comparison mode and
    # context offset (cheap no-op when absent / already mirrored).
    for v in videos:
        _mirror_align_sidecar(args.cache_dir, v)

    # Force-clear caches for specified steps
    if args.force_steps:
        _force_clear_caches(
            [int(s.strip()) for s in args.force_steps.split(",")],
            videos, args.cache_dir,
        )

    # Setup persistent log files (global + per-video)
    parallel_cfg = get_parallel_config()
    if parallel_cfg.get("log_file", True):
        setup_pipeline_logging(args.cache_dir)

    # Determine which steps to run
    if args.steps:
        step_nums_requested = [int(s.strip()) for s in args.steps.split(",")]
    else:
        step_nums_requested = sorted(ALL_STEPS.keys())

    step_names = [ALL_STEPS[s][0] for s in step_nums_requested if s in ALL_STEPS]
    logger.info("\u2550" * 60)
    logger.info("  PIPELINE: %d video(s) \u00d7 %d step(s)", len(videos), len(step_nums_requested))
    logger.info("  Steps: %s", ", ".join(step_names))
    if args.phase is not None:
        logger.info("  Phase: %d (subprocess mode)", args.phase)
    logger.info("\u2550" * 60)

    # Execute pipeline
    total_start = time.time()

    if getattr(args, "viz_only", False):
        # ── VIZ-ONLY MODE: no computation, just generate missing viz ─
        logger.info("═" * 60)
        logger.info("  VIZ-ONLY MODE: generating missing visualisations")
        logger.info("═" * 60)
        for step_num in step_nums_requested:
            if step_num in STEP_VIZ_NAMES:
                step_label = ALL_STEPS.get(step_num, ("?",))[0]
                logger.info("=" * 60)
                logger.info("STEP %d VIZ: %s", step_num, step_label)
                logger.info("=" * 60)
                step_start = time.time()
                _generate_viz_for_step(step_num, videos, args.cache_dir)
                elapsed = time.time() - step_start
                logger.info("Step %d viz completed in %.1f seconds.", step_num, elapsed)
            else:
                logger.info("Step %d: no viz support — skipping.", step_num)
    elif args.phase is not None:
        # ── CHILD SUBPROCESS: run the requested phase directly ──────
        phase_all_steps = PHASE_STEPS.get(args.phase, [])
        phase_step_nums = [s for s in phase_all_steps
                           if s in step_nums_requested and s in ALL_STEPS]

        if not phase_step_nums:
            logger.info("Phase %d: no applicable steps — skipping.", args.phase)
        else:
            # Separate VLM and non-VLM steps within this phase
            vlm_steps_in_phase = [s for s in phase_step_nums if s in VLM_SESSION_STEPS]
            non_vlm_in_phase = [s for s in phase_step_nums if s not in VLM_SESSION_STEPS]

            # Run VLM steps under a shared session
            if vlm_steps_in_phase:
                _run_vlm_session(vlm_steps_in_phase, videos, args.cache_dir, viz_enabled)

            # Run non-VLM steps sequentially
            for step_num in non_vlm_in_phase:
                name, func = ALL_STEPS[step_num]
                logger.info("=" * 60)
                logger.info("STEP %d: %s", step_num, name)
                logger.info("=" * 60)

                step_start = time.time()
                func(videos, args.cache_dir, viz_enabled=viz_enabled)
                elapsed = time.time() - step_start
                logger.info("Step %d completed in %.1f seconds.", step_num, elapsed)
    else:
        # ── ORCHESTRATOR: spawn each phase as an isolated subprocess ─
        forwarded_argv = _build_forwarded_argv(args)

        # Determine which phases have work to do
        active_phases = []
        for phase_num in sorted(PHASE_STEPS.keys()):
            phase_steps = PHASE_STEPS[phase_num]
            if not any(s in step_nums_requested for s in phase_steps):
                continue
            if phase_num == 5 and _PIXEL_ORIGINALS_ROOT is None:
                # Pixel metrics need the paired originals; skip silently
                # unless the user explicitly requested step 20.
                if args.steps and 20 in step_nums_requested:
                    logger.warning(
                        "Step 20 requested but --original-videos-root is "
                        "not set — phase 5 will be skipped."
                    )
                continue
            active_phases.append(phase_num)

        logger.info("Orchestrator: will run phases %s as isolated subprocesses",
                    active_phases)

        for phase_num in active_phases:
            _run_phase_subprocess(phase_num, forwarded_argv)

    total_elapsed = time.time() - total_start
    logger.info("=" * 60)
    logger.info("Pipeline completed in %.1f seconds.", total_elapsed)

    # ── Smoke-test PASS/FAIL summary (orchestrator only) ─────────────
    if getattr(args, "smoke_test", False) and args.phase is None:
        _print_smoke_test_summary(
            step_nums_requested, videos, args.cache_dir, viz_enabled,
        )


def _print_smoke_test_summary(
    step_nums: List[int],
    videos: List[Path],
    cache_dir: Path,
    viz_enabled: bool,
) -> None:
    """Report per-step cache + viz presence for the processed videos.

    For each requested step, checks that every expected cache JSON exists
    (via ``STEP_CACHE_NAMES``) and, when viz is enabled, that at least one
    annotated frame was written (via ``STEP_VIZ_NAMES``).
    """
    logger.info("")
    logger.info("═" * 60)
    logger.info("  SMOKE-TEST SUMMARY  (%d video(s))", len(videos))
    logger.info("═" * 60)
    logger.info("  %-6s %-26s %-8s %-8s", "STEP", "TOOL", "CACHE", "VIZ")
    logger.info("  " + "-" * 52)

    overall_ok = True
    for step in sorted(step_nums):
        cache_names = STEP_CACHE_NAMES.get(step, [])
        viz_names = STEP_VIZ_NAMES.get(step, [])
        for cname in cache_names:
            n_cache = sum(
                1 for v in videos
                if (cache_dir / _video_id(v) / f"{cname}.json").exists()
            )
            cache_ok = n_cache == len(videos)

            if viz_enabled and viz_names:
                vname = viz_names[0]
                n_viz = sum(
                    1 for v in videos
                    if (cache_dir / _video_id(v) / "viz" / vname).is_dir()
                    and any((cache_dir / _video_id(v) / "viz" / vname).glob("*.png"))
                )
                viz_status = "PASS" if n_viz == len(videos) else f"{n_viz}/{len(videos)}"
            else:
                viz_status = "n/a"

            cache_status = "PASS" if cache_ok else f"{n_cache}/{len(videos)}"
            if not cache_ok or (viz_enabled and viz_names and viz_status != "PASS"):
                overall_ok = False
            logger.info(
                "  %-6s %-26s %-8s %-8s", step, cname, cache_status, viz_status,
            )

    logger.info("  " + "-" * 52)
    logger.info("  RESULT: %s", "ALL PASS ✅" if overall_ok else "SOME MISSING ❌")
    logger.info("═" * 60)


if __name__ == "__main__":
    main()

