"""Synthetic per-video caches in the run_tools layout, for agentic tests without a GPU."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Box = List[float]
# track key -> (label, {frame: bbox})
Tracks = Dict[str, Tuple[str, Dict[int, Box]]]


def write_cache(video_dir: Path, tool: str, data: Dict[str, Any], meta: Optional[Dict[str, Any]] = None,
                raw: bool = False) -> Path:
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    path = video_dir / f"{tool}.json"
    payload = data if raw else {"data": data, "metadata": {"frame_interval": 1, **(meta or {})}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def detector_and_tracker(video_dir: Path, n_frames: int, tracks: Tracks, width: int = 640, height: int = 360) -> None:
    """object_detector.json (frame_detections) + object_tracker.json (tracks) from one description."""
    frame_detections: Dict[str, List[Dict[str, Any]]] = {str(f): [] for f in range(n_frames)}
    out_tracks: Dict[str, Any] = {}
    for key, (label, boxes) in tracks.items():
        traj = []
        for f in range(n_frames):
            b = boxes.get(f)
            if b is not None:
                frame_detections[str(f)].append({"label": label, "bbox_2d": list(b), "confidence": 1.0,
                                                 "centroid": [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
                                                 "mask_area_px": (b[2] - b[0]) * (b[3] - b[1])})
                traj.append({"frame": f, "bbox": list(b), "visible": True})
            else:
                traj.append({"frame": f, "visible": False})
        visible = [t["frame"] for t in traj if t["visible"]]
        out_tracks[key] = {"label": label, "trajectory": traj, "frames_visible": visible,
                           "frames_occluded": [t["frame"] for t in traj if not t["visible"]]}
    write_cache(video_dir, "object_detector",
                {"num_frames": n_frames, "num_frames_sampled": n_frames, "frame_detections": frame_detections,
                 "unique_objects": sorted({v[0] for v in tracks.values()})},
                meta={"width": width, "height": height})
    write_cache(video_dir, "object_tracker", {"num_frames": n_frames, "tracks": out_tracks, "occlusion_events": []},
                meta={"width": width, "height": height})


def alignment_sidecar(gen_dir: Path, mode: str, gen_start: int, gen_fps: float, pnr_frame: int, orig_fps: float) -> None:
    with open(Path(gen_dir) / "alignment.json", "w", encoding="utf-8") as f:
        json.dump({"comparison_mode": mode, "gen_start": gen_start, "gen_fps": gen_fps,
                   "pnr_frame_relative": pnr_frame, "orig_fps": orig_fps, "exact": True}, f)


def moving_box(x0: float, y0: float, size: float, dx: float, frames: Iterable[int]) -> Dict[int, Box]:
    return {f: [x0 + dx * f, y0, x0 + dx * f + size, y0 + size] for f in frames}


def static_box(x0: float, y0: float, size: float, frames: Iterable[int]) -> Dict[int, Box]:
    return {f: [x0, y0, x0 + size, y0 + size] for f in frames}


class Scene:
    """One original + calibration videos + candidates sharing a frame layout.

    original: ``n_orig`` frames at ``fps`` with the PNR at ``pnr``;
    generated: ``gen_start`` copied context frames + the future, at ``fps``.
    """

    def __init__(self, root: Path, n_orig: int = 120, fps: float = 30.0, pnr: int = 30, gen_start: int = 10,
                 n_gen: int = 100, mode: str = "future_only"):
        self.root, self.n_orig, self.fps, self.pnr, self.gen_start, self.n_gen, self.mode = \
            Path(root), n_orig, fps, pnr, gen_start, n_gen, mode
        self.seg_meta = {"pnr_frame_relative": pnr, "fps": fps, "total_frames": n_orig}

    def orig_frames(self) -> range:
        return range(self.n_orig)

    def gen_frames(self) -> range:
        return range(self.n_gen)

    def video(self, name: str, tracks: Tracks, generated: bool = True, extra: Optional[Dict[str, Dict[str, Any]]] = None) -> Path:
        d = self.root / name
        n = self.n_gen if generated else self.n_orig
        detector_and_tracker(d, n, tracks)
        if generated:
            alignment_sidecar(d, self.mode, self.gen_start, self.fps, self.pnr, self.fps)
        for tool, data in (extra or {}).items():
            write_cache(d, tool, data)
        return d

    def default_tracks(self, generated: bool, shift: float = 0.0, drop: Sequence[str] = ()) -> Tracks:
        """person + skateboard + railing + ground; the person falls after the PNR."""
        frames = self.gen_frames() if generated else self.orig_frames()
        pnr = self.gen_start if generated else self.pnr
        tracks: Tracks = {
            "person_3": ("person", {f: [100 + shift + (2.0 * max(0, f - pnr)), 50 + (3.0 * max(0, f - pnr)),
                                        160 + shift + (2.0 * max(0, f - pnr)), 200 + (3.0 * max(0, f - pnr))] for f in frames}),
            "skateboard_1": ("skateboard", moving_box(110 + shift, 190, 40, 1.0, frames)),
            "railing_0": ("railing", static_box(300, 150, 120, frames)),
            "ground_0": ("ground", static_box(0, 300, 640, frames)),
        }
        for k in drop:
            tracks.pop(k, None)
        return tracks
