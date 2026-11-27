"""
parallel_workers — Per-step GPU worker functions for multi-GPU dispatch.

Each worker processes a single video on its assigned GPU.  Workers read
upstream caches from ``cache_dir`` (written by earlier steps), run the
backend's inference, and return structured data dicts for cache writing.

These functions are called from ``GPUDispatcher`` subprocesses and from
the sequential fallback path in ``run_tools.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ---- Video Logger --------------------------------------------------------


class VideoLogger:
    """Context manager that adds a per-video log file for processing duration.

    Attaches a file handler to the root logger so that all log output
    during the ``with`` block is also written to
    ``<cache_dir>/<video_id>/pipeline.log``.  The file is opened in
    append mode so logs from successive steps accumulate.

    Parameters
    ----------
    cache_dir : Path
        Root cache directory.
    video_id : str
        Cache-safe video identifier.
    """

    def __init__(self, cache_dir: Path, video_id: str):
        self.log_path = cache_dir / video_id / "pipeline.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handler: Optional[logging.FileHandler] = None

    def __enter__(self) -> "VideoLogger":
        self._handler = logging.FileHandler(
            str(self.log_path), mode="a", encoding="utf-8",
        )
        self._handler.setLevel(logging.DEBUG)
        self._handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
        logging.getLogger().addHandler(self._handler)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._handler:
            logging.getLogger().removeHandler(self._handler)
            self._handler.close()
            self._handler = None


# ---- Shared helpers ------------------------------------------------------


def _video_id_from_path(video_path: Path, suffix: Optional[str] = None) -> str:
    """Derive a cache-safe video ID (mirrors ``run_tools._video_id``)."""
    if suffix is None:
        suffix = os.environ.get("VIDEO_EVAL_ID_SUFFIX", "")
    h = hashlib.md5(str(video_path.resolve()).encode()).hexdigest()[:8]
    return f"{video_path.stem}_{h}{suffix}"


def _load_video_frames(video_path: str, frame_interval: int = None) -> List[np.ndarray]:
    """Load sampled video frames sequentially via OpenCV.

    ``frame_interval=None`` resolves to the global frame-skip setting
    (see ``evaluation.tools.frame_sampling``). Like ``_iter_video_chunks``, this
    decodes strictly in order with grab()/retrieve() rather than decord's
    random-access ``vr[i]``, whose ``seek_accurate()`` spins forever on
    variable-frame-rate / irregular-keyframe videos (the raw segment originals).
    Sampling stays on native indices 0, interval, 2·interval, … — the same set
    the decord path produced. Only caller: Step 4 (BoxerNet 3D lifting).
    """
    from evaluation.tools.frame_sampling import resolve_frame_interval
    frame_interval = resolve_frame_interval(frame_interval)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video: %s" % video_path)
    try:
        frames: List[np.ndarray] = []
        i = 0
        while True:
            if not cap.grab():
                break
            if i % frame_interval == 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            i += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("Video has 0 decodable frames: %s" % video_path)
    return frames


# Default: ~30 seconds at 30fps
_CHUNK_SIZE = 900


def _get_total_frame_count(video_path: str) -> int:
    """Return total frame count without loading any frames."""
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _iter_video_chunks(
    video_path: str,
    frame_interval: int = None,
    chunk_size: int = _CHUNK_SIZE,
):
    """Yield ``(global_start_idx, frames)`` chunks from a video.

    Each chunk contains at most *chunk_size* frames sampled at
    *frame_interval* (``None`` -> the global frame-skip setting).
    This avoids loading the entire video into memory at once.

    Yields
    ------
    (int, list[np.ndarray])
        ``(global_start_idx, frames)`` where *global_start_idx* is the
        0-based frame index of the first frame in this chunk within the
        full sampled sequence.
    """
    from evaluation.tools.frame_sampling import resolve_frame_interval
    frame_interval = resolve_frame_interval(frame_interval)

    # Sequential decode via OpenCV. We deliberately avoid decord's random-access
    # ``vr[i]`` path, whose ``seek_accurate()`` spins forever (100% CPU, 0% GPU)
    # on variable-frame-rate / irregular-keyframe videos such as the raw dataset
    # segment originals — one such video would otherwise hang the whole shard
    # indefinitely (the dispatcher's ``except`` cannot catch a hang). grab() /
    # retrieve() decode strictly in order and never trigger that seek. Sampling
    # stays on native indices 0, interval, 2·interval, … — the exact frame set
    # the decord path produced — so downstream native-index math is unchanged.
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video: %s" % video_path)
    try:
        sampled: List[np.ndarray] = []
        i = 0
        while True:
            if not cap.grab():
                break
            if i % frame_interval == 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    sampled.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            i += 1
    finally:
        cap.release()

    if not sampled:
        raise RuntimeError("Video has 0 decodable frames: %s" % video_path)

    for ci in range(0, len(sampled), chunk_size):
        frames = sampled[ci:ci + chunk_size]
        logger.info(
            "  Chunk [%d:%d] — %d frames loaded",
            ci, ci + len(frames), len(frames),
        )
        yield ci, frames


def _load_upstream_cache(cache_dir: Path, video_id: str, tool_name: str) -> Dict[str, Any]:
    """Load cached results from an upstream tool."""
    import glob

    base = cache_dir / video_id

    # Prefer exact (un-parameterised) cache
    exact = base / f"{tool_name}.json"
    if exact.exists():
        with open(exact, "r", encoding="utf-8") as f:
            data = json.load(f).get("data")
            if data is None:
                raise ValueError(f"Cache file {exact} has no 'data' key.")
            return data

    # Fall back to parameterised caches, newest first
    pattern = str(base / f"{tool_name}_*.json")
    files = sorted(
        glob.glob(pattern),
        key=lambda p: Path(p).stat().st_mtime,
        reverse=True,
    )
    if files:
        with open(files[0], "r", encoding="utf-8") as f:
            data = json.load(f).get("data")
            if data is None:
                raise ValueError(f"Cache file {files[0]} has no 'data' key.")
            return data

    raise FileNotFoundError(
        f"No cached results for '{tool_name}' / '{video_id}' in {base}"
    )


def _get_video_fps(video_path: str) -> float:
    """Get video FPS using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else 30.0


# ---- Step 3: DA3 Depth worker -------------------------------------------


def depth_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through DA3 on the worker's GPU.

    Processes frames in chunks (~30 s) to limit peak memory.
    Returns the cache-ready dict ``{"data": {...}, "metadata": {...}}``
    or *None* on failure.
    """
    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("depth_worker: processing %s (vid=%s)", video_path, vid)

        video_fps = _get_video_fps(str(video_path))

        # Load cached object detections for per-object depth sampling
        frame_detections: Dict[str, list] = {}
        if cache_dir:
            try:
                det_data = _load_upstream_cache(cache_dir, vid, "object_detector")
                frame_detections = det_data.get("frame_detections", {})
            except FileNotFoundError:
                pass

        # Create depth_maps subfolder for .npy storage
        depth_maps_dir = cache_dir / vid / "depth_maps" if cache_dir else None
        if depth_maps_dir:
            depth_maps_dir.mkdir(parents=True, exist_ok=True)

        from evaluation.tools.frame_sampling import get_frame_interval
        interval = get_frame_interval()

        frame_depths: Dict[str, dict] = {}
        camera_poses: Dict[str, list] = {}
        total_frames = 0

        for chunk_start, chunk_frames in _iter_video_chunks(str(video_path)):
            if not chunk_frames:
                continue

            result = backend.estimate_joint(chunk_frames)

            for ci, depth_map in enumerate(result.depth_maps):
                gi = (chunk_start + ci) * interval  # NATIVE frame index
                frame_idx = str(gi)
                depth_range = [float(np.min(depth_map)), float(np.max(depth_map))]

                if depth_maps_dir:
                    npy_path = depth_maps_dir / f"frame_{gi:04d}.npy"
                    np.save(str(npy_path), depth_map.astype(np.float32))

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

                if ci < len(result.camera_poses):
                    camera_poses[frame_idx] = result.camera_poses[ci].tolist()
                else:
                    camera_poses[frame_idx] = np.eye(4).tolist()

            total_frames += len(chunk_frames)

        if total_frames == 0:
            logger.warning("No frames from %s", video_path)
            return None

        data = {
            "num_frames": total_frames,
            "frame_depths": frame_depths,
            "camera_poses": camera_poses,
            "depth_maps_dir": str(depth_maps_dir) if depth_maps_dir else "",
        }

        return {
            "data": data,
            "metadata": {
                "model": "DepthAnythingV3-Metric-Large",
                "source": "parallel_worker",
            },
        }


# ---- Step 5: VitPose worker ---------------------------------------------


def vitpose_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through VitPose on the worker's GPU.

    Processes frames in chunks (~30 s) to limit peak memory.
    """
    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("vitpose_worker: processing %s (vid=%s)", video_path, vid)

        # Load object_tracker cache to find person boxes. Trajectory
        # "frame" fields are NATIVE indices; the loaded frame stream is
        # decimated, so index boxes by the native index of each sampled
        # frame and re-key results back to native indices.
        from evaluation.tools.frame_sampling import get_frame_interval
        interval = get_frame_interval()

        person_boxes_by_native: Dict[int, List[List[float]]] = {}
        if cache_dir:
            try:
                tracker_data = _load_upstream_cache(cache_dir, vid, "object_tracker")
                tracks = tracker_data.get("tracks", {})

                for tid, track in tracks.items():
                    if track.get("label", "").lower() in ("person", "human", "man", "woman"):
                        for traj in track.get("trajectory", []):
                            if traj.get("visible"):
                                fi_nat = int(traj.get("frame", 0))
                                person_boxes_by_native.setdefault(fi_nat, []).append(traj["bbox"])
            except FileNotFoundError:
                pass

        if not person_boxes_by_native:
            return {
                "data": {"poses": {}},
                "metadata": {"model": "VitPose-Plus-Huge", "source": "parallel_worker"},
            }

        all_poses: Dict = {}
        for chunk_start, chunk_frames in _iter_video_chunks(str(video_path)):
            if not chunk_frames:
                continue
            chunk_boxes = [
                person_boxes_by_native.get((chunk_start + si) * interval, [])
                for si in range(len(chunk_frames))
            ]
            chunk_result = backend.estimate_video_poses(chunk_frames, chunk_boxes)
            # Re-key with global NATIVE frame indices
            for local_key, poses in chunk_result.items():
                global_key = str((chunk_start + int(local_key)) * interval)
                all_poses[global_key] = poses

        return {
            "data": {"poses": all_poses},
            "metadata": {"model": "VitPose-Plus-Huge", "source": "parallel_worker"},
        }


# ---- Step 8: CoTracker3 worker ------------------------------------------


def cotracker_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through CoTracker3 on the worker's GPU.

    CoTracker needs full temporal context, so frames are loaded in
    chunks to limit I/O memory but assembled into a single list.
    """
    vid = _video_id_from_path(video_path)
    points_per_object = 50

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("cotracker_worker: processing %s (vid=%s)", video_path, vid)

        # Load frames in chunks but assemble full list (CoTracker needs continuity).
        # ALWAYS full frame rate — step 8 is exempt from the global frame skip.
        frames: List[np.ndarray] = []
        for _cs, chunk_frames in _iter_video_chunks(str(video_path), frame_interval=1):
            frames.extend(chunk_frames)
        if not frames:
            logger.warning("No frames from %s", video_path)
            return None

        # Load cached object detections
        if not cache_dir:
            return None
        try:
            det_data = _load_upstream_cache(cache_dir, vid, "object_detector")
        except FileNotFoundError:
            logger.warning("No object_detector cache for %s", video_path)
            return None

        frame_detections = det_data.get("frame_detections", {})
        frame0_dets = frame_detections.get("0", [])
        if not frame0_dets:
            logger.warning("No detections in frame 0 for %s", video_path)
            return None

        # Build query points for each object
        import math
        object_query_map: Dict[str, np.ndarray] = {}
        object_labels: Dict[str, str] = {}
        object_seed_bboxes: Dict[str, List[float]] = {}
        all_queries: List[np.ndarray] = []

        for det_idx, det in enumerate(frame0_dets):
            label = det.get("label", "unknown")
            object_key = f"{label}_{det_idx}"
            bbox = det.get("bbox_2d", [0, 0, 0, 0])
            x1, y1, x2, y2 = [float(v) for v in bbox]

            H, W = frames[0].shape[:2]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(W), x2), min(float(H), y2)
            if x2 <= x1 or y2 <= y1:
                continue

            w = x2 - x1
            h = y2 - y1
            aspect = w / h if h > 0 else 1.0
            n_cols = max(1, int(math.sqrt(points_per_object * aspect)))
            n_rows = max(1, int(math.ceil(points_per_object / n_cols)))
            xs = np.linspace(x1, x2, n_cols + 2)[1:-1]
            ys = np.linspace(y1, y2, n_rows + 2)[1:-1]
            xx, yy = np.meshgrid(xs, ys)
            points = np.stack([xx.ravel(), yy.ravel()], axis=1)
            if len(points) > points_per_object:
                indices = np.linspace(0, len(points) - 1, points_per_object, dtype=int)
                points = points[indices]
            points = points.astype(np.float32)

            queries = np.zeros((len(points), 3), dtype=np.float32)
            queries[:, 0] = 0
            queries[:, 1] = points[:, 0]
            queries[:, 2] = points[:, 1]

            object_query_map[object_key] = queries
            object_labels[object_key] = label
            object_seed_bboxes[object_key] = [x1, y1, x2, y2]
            all_queries.append(queries)

        if not all_queries:
            return None

        all_queries_np = np.concatenate(all_queries, axis=0)
        result = backend.track_video(frames, query_points=all_queries_np)

        # Partition tracks back into per-object groups
        object_tracks: Dict[str, Any] = {}
        offset = 0
        for object_key, queries in object_query_map.items():
            label = object_labels.get(object_key, object_key)
            n_pts = len(queries)
            obj_tracks = result.tracks[:, offset:offset + n_pts, :]
            obj_vis = result.visibility[:, offset:offset + n_pts]
            offset += n_pts

            T = obj_tracks.shape[0]
            mean_disp = []
            for t in range(1, T):
                disp = np.linalg.norm(obj_tracks[t] - obj_tracks[t - 1], axis=1)
                mean_disp.append(float(np.mean(disp)))

            vis_counts = [int(np.sum(obj_vis[t])) for t in range(T)]

            seed_bbox = object_seed_bboxes.get(object_key, [0, 0, 0, 0])

            object_tracks[object_key] = {
                "label": label,
                "num_points": n_pts,
                "seed_bbox": [float(v) for v in seed_bbox],
                "tracks": obj_tracks.tolist(),
                "visibility": obj_vis.tolist(),
                "mean_displacement_per_frame": mean_disp,
                "visible_point_count_per_frame": vis_counts,
            }

        data = {
            "num_frames": len(frames),
            "num_objects": len(object_tracks),
            "object_tracks": object_tracks,
        }
        return {
            "data": data,
            # Step 8 is always full-rate — record interval 1 so the global
            # frame-skip metadata default doesn't mislabel this cache.
            "metadata": {"model": "CoTracker3-Offline", "source": "parallel_worker",
                         "frame_interval": 1, "frame_skip": 0},
        }


# ---- Step 9: MEMFOF worker ----------------------------------------------


def memfof_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through MEMFOF on the worker's GPU.

    Processes frames in chunks (~30 s) with 1-frame overlap so
    flow is computed for every consecutive pair.
    """
    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("memfof_worker: processing %s (vid=%s)", video_path, vid)

        # Load cached object detections
        frame_detections: Dict[str, list] = {}
        if cache_dir:
            try:
                det_data = _load_upstream_cache(cache_dir, vid, "object_detector")
                frame_detections = det_data.get("frame_detections", {})
            except FileNotFoundError:
                pass

        # Collect all forward flows across chunks
        all_forward_flows: List[np.ndarray] = []
        global_pair_offset = 0
        frame_shape = None
        carry_frame = None  # last frame of previous chunk (for overlap)

        # ALWAYS full frame rate — step 9 is exempt from the global frame skip.
        for chunk_start, chunk_frames in _iter_video_chunks(str(video_path), frame_interval=1):
            if not chunk_frames:
                continue
            if frame_shape is None:
                frame_shape = chunk_frames[0].shape[:2]

            # Prepend carry frame for boundary flow
            if carry_frame is not None:
                chunk_with_overlap = [carry_frame] + chunk_frames
            else:
                chunk_with_overlap = chunk_frames

            if len(chunk_with_overlap) < 2:
                carry_frame = chunk_frames[-1]
                continue

            flow_result = backend.estimate_flow(chunk_with_overlap)

            # If we prepended a carry frame, skip the first flow pair
            # (it was already computed from the previous chunk)
            start = 1 if carry_frame is not None else 0
            for fi in range(start, flow_result.num_pairs):
                all_forward_flows.append(flow_result.forward_flows[fi])

            carry_frame = chunk_frames[-1]

        if not all_forward_flows:
            logger.warning("MEMFOF: no flow pairs from %s", video_path)
            return None

        H, W = frame_shape if frame_shape else (0, 0)

        # Build per-object flow statistics
        all_labels = set()
        for dets in frame_detections.values():
            for det in dets:
                all_labels.add(det.get("label", "unknown"))

        object_flows: Dict[str, Dict[str, Any]] = {}

        for label in sorted(all_labels):
            flow_time_series: List[Dict[str, Any]] = []
            all_magnitudes: List[float] = []

            for pair_idx, flow_map in enumerate(all_forward_flows):
                # Detections are decimated (native keys at interval
                # multiples); floor to the nearest sampled frame.
                from evaluation.tools.frame_sampling import nearest_sampled_index
                frame_idx = str(nearest_sampled_index(pair_idx + 1))
                dets = frame_detections.get(frame_idx, [])
                obj_dets = [d for d in dets if d.get("label") == label]
                for detection_index, obj_det in enumerate(obj_dets):
                    bbox = obj_det.get("bbox_2d", [0, 0, 0, 0])
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    fH, fW = flow_map.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(fW, x2), min(fH, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    flow_region = flow_map[y1:y2, x1:x2, :]
                    flow_magnitudes = np.linalg.norm(flow_region, axis=2)
                    mean_flow = flow_region.mean(axis=(0, 1))
                    mean_mag = float(np.mean(flow_magnitudes))

                    all_magnitudes.append(mean_mag)
                    flow_time_series.append({
                        "pair_idx": pair_idx,
                        "detection_index": detection_index,
                        "mean_flow": [float(mean_flow[0]), float(mean_flow[1])],
                        "mean_magnitude": mean_mag,
                        "median_magnitude": float(np.median(flow_magnitudes)),
                        "max_magnitude": float(np.max(flow_magnitudes)),
                        "bbox": [x1, y1, x2, y2],
                    })

            if flow_time_series:
                object_flows[label] = {
                    "label": label,
                    "flow_time_series": flow_time_series,
                    "overall_mean_magnitude": float(np.mean(all_magnitudes)),
                    "overall_max_magnitude": float(np.max(all_magnitudes)),
                }

        # Global flow statistics
        global_mags: List[float] = []
        for flow_map in all_forward_flows:
            mag = np.linalg.norm(flow_map, axis=2)
            global_mags.append(float(np.mean(mag)))

        data = {
            "num_pairs": len(all_forward_flows),
            "num_objects": len(object_flows),
            "object_flows": object_flows,
            "global_flow_stats": {
                "mean_magnitude": float(np.mean(global_mags)) if global_mags else 0.0,
                "max_magnitude": float(np.max(global_mags)) if global_mags else 0.0,
            },
        }
        return {
            "data": data,
            # Step 9 is always full-rate.
            "metadata": {"model": "MEMFOF-Tartan-T-TSKH", "source": "parallel_worker",
                         "frame_interval": 1, "frame_skip": 0},
        }


# ---- Scene Flow (ZeroMSF) worker ----------------------------------------


def scene_flow_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through ZeroMSF on the worker's GPU.

    Estimates per-pair 3D scene flow, persists dense maps as ``.npy`` in
    a ``scene_flow/`` subfolder, and samples per-object 3D-flow statistics
    from cached object_detector bboxes.
    """
    from evaluation.tools.scene_flow_estimator import SceneFlowEstimatorTool

    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("scene_flow_worker: processing %s (vid=%s)", video_path, vid)

        # Assemble full frame list (scene flow needs consecutive pairs).
        # ALWAYS full frame rate — step 13 is exempt from the global frame skip.
        frames: List[np.ndarray] = []
        for _cs, chunk_frames in _iter_video_chunks(str(video_path), frame_interval=1):
            frames.extend(chunk_frames)
        if len(frames) < 2:
            logger.warning("Fewer than 2 frames from %s", video_path)
            return None

        sf_result = backend.estimate_flow(frames)

        H, W = frames[0].shape[:2]

        # Persist dense per-pair scene-flow maps
        sf_dir = None
        if cache_dir:
            sf_dir = cache_dir / vid / "scene_flow"
            sf_dir.mkdir(parents=True, exist_ok=True)
            for i, sf_map in enumerate(sf_result.scene_flow):
                np.save(str(sf_dir / f"pair_{i:04d}.npy"), sf_map.astype(np.float32))

        # Per-object scene-flow stats from detector bboxes
        frame_detections: Dict[str, list] = {}
        if cache_dir:
            try:
                det_data = _load_upstream_cache(cache_dir, vid, "object_detector")
                frame_detections = det_data.get("frame_detections", {})
            except FileNotFoundError:
                pass

        object_flows = SceneFlowEstimatorTool._sample_object_flows(
            sf_result.scene_flow, frame_detections, W, H,
        )

        global_mags: List[float] = []
        for sf_map in sf_result.scene_flow:
            global_mags.append(float(np.mean(np.linalg.norm(sf_map, axis=2))))

        data = {
            "num_pairs": sf_result.num_pairs,
            "num_objects": len(object_flows),
            "object_scene_flows": object_flows,
            "scene_flow_dir": str(sf_dir) if sf_dir else "",
            "global_scene_flow_stats": {
                "mean_magnitude": float(np.mean(global_mags)) if global_mags else 0.0,
                "max_magnitude": float(np.max(global_mags)) if global_mags else 0.0,
            },
        }
        return {
            "data": data,
            # Step 13 is always full-rate.
            "metadata": {"model": "ZeroMSF", "source": "parallel_worker",
                         "frame_interval": 1, "frame_skip": 0},
        }


# ---- CLIP feature-extraction worker -------------------------------------


def clip_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through CLIP on the worker's GPU.

    Embeds frames chunk-by-chunk (low memory), persists the full (T, D)
    embedding matrix to ``clip_features/features.npy``, and summarises.
    """
    from evaluation.tools.clip_extractor import CLIPExtractorTool

    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("clip_worker: processing %s (vid=%s)", video_path, vid)

        embed_chunks: List[np.ndarray] = []
        for _cs, chunk_frames in _iter_video_chunks(str(video_path)):
            if not chunk_frames:
                continue
            embed_chunks.append(backend.embed_frames(chunk_frames))

        if not embed_chunks:
            logger.warning("No frames from %s", video_path)
            return None

        embeddings = np.concatenate(embed_chunks, axis=0).astype(np.float32)
        embed_dim = backend.embed_dim

        clip_dir = None
        if cache_dir:
            clip_dir = cache_dir / vid / "clip_features"
            clip_dir.mkdir(parents=True, exist_ok=True)
            np.save(str(clip_dir / "features.npy"), embeddings)

        from evaluation.tools.frame_sampling import get_frame_interval
        data = CLIPExtractorTool._summarise(
            embeddings, clip_dir if clip_dir else Path("."),
            get_frame_interval(), embed_dim,
        )
        return {
            "data": data,
            "metadata": {
                "model": "CLIP-ViT-L-14",
                "embed_dim": embed_dim,
                "source": "parallel_worker",
            },
        }


# ---- V-JEPA 2 feature-extraction worker ----------------------------------


def vjepa2_worker(
    backend: Any,
    video_path: Path,
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through V-JEPA 2 on the worker's GPU.

    Embeds sliding temporal windows (needs random access, so the whole
    sampled-frame list is loaded), persists the (num_windows, D) matrix to
    ``vjepa2_features/features.npy``, and summarises.
    """
    from evaluation.tools.vjepa2_extractor import VJEPA2ExtractorTool
    from evaluation.tools.video_loading import load_video_frames

    vid = _video_id_from_path(video_path)

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("vjepa2_worker: processing %s (vid=%s)", video_path, vid)

        frames = load_video_frames(str(video_path))
        if not frames:
            logger.warning("No frames from %s", video_path)
            return None

        embeddings, start_rows = backend.embed_windows(frames)
        if embeddings.shape[0] == 0:
            logger.warning("No windows embedded for %s", video_path)
            return None
        embed_dim = backend.embed_dim

        feat_dir = None
        if cache_dir:
            feat_dir = cache_dir / vid / "vjepa2_features"
            feat_dir.mkdir(parents=True, exist_ok=True)
            np.save(str(feat_dir / "features.npy"),
                    embeddings.astype(np.float32))

        from evaluation.tools.frame_sampling import get_frame_interval
        data = VJEPA2ExtractorTool._summarise(
            embeddings, start_rows,
            feat_dir if feat_dir else Path("."),
            get_frame_interval(), backend.window_size,
            backend.window_stride, embed_dim, len(frames),
        )
        return {
            "data": data,
            "metadata": {
                "model": "VJEPA2-ViT-L",
                "embed_dim": embed_dim,
                "source": "parallel_worker",
            },
        }


# ---- SAM3 worker (for GPUDispatcher refactor) ----------------------------


def sam3_worker(
    backend: Any,
    work_item: Tuple[str, List[str]],
    cache_dir: Optional[Path],
) -> Optional[Dict[str, Any]]:
    """Process a single video through SAM3 tracking.

    Parameters
    ----------
    work_item : (video_path, text_prompts)
    """
    video_path, prompts = work_item
    vid = _video_id_from_path(Path(video_path))

    with VideoLogger(cache_dir, vid) if cache_dir else _nullcontext():
        logger.info("sam3_worker: processing %s with %d prompts", video_path, len(prompts))
        result = backend.track_video(video_path, prompts)
        return result


# ---- Null context manager helper -----------------------------------------

from contextlib import contextmanager

@contextmanager
def _nullcontext():
    """No-op context manager for when cache_dir is None."""
    yield
