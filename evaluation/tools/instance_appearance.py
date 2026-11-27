"""
instance_appearance — per-track colour and mask statistics on NATIVE frames (run_tools step 22).

The generation-artefact checks (setup/AGENTIC_EVALUATION.md §5.7, `scoring/axis_m_artefacts.py`)
need to know whether a tracked object keeps its colour. Nothing cached so far looks at pixels per
instance: CLIP rows are whole-frame, VBench's subject consistency is one number per clip. This
step reads the video once, decodes each detection's mask (``object_detector.mask_rle``, COCO
uncompressed column-major RLE) and stores, per track and per sampled frame:

* ``lab_mean``   mean CIE L*a*b* of the masked pixels (L 0–100, a/b about −128…127)
* ``hue_hist``   normalised 8-bin hue histogram over the chromatic pixels (S ≥ 0.15, V ≥ 0.10)
* ``mask_area``  masked pixel count (bbox-interior fallback when a detection has no mask)

plus ``frame_luma`` (mean L of the whole frame) so a global illumination change can be removed
before two frames of one object are compared.

Keys are native frame indices — the cache contract — whatever convention the detector cache
used (``scoring.cache_keys`` decides; a cache whose keys cannot be mapped is skipped, never
guessed). Tracks are joined to detections by (frame, bbox), which is how step 2 writes both.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CACHE_NAME = "instance_appearance"
HUE_BINS = 8
SCHEMA_VERSION = "instance_appearance_v1"
_MIN_PIXELS = 16                        # below this a colour statistic is noise


# --------------------------------------------------------------------------
# masks and colour statistics
# --------------------------------------------------------------------------


def decode_rle(rle: Dict[str, Any]) -> Optional[np.ndarray]:
    """COCO uncompressed RLE (``counts`` alternating 0/1 runs, column-major) -> bool (H, W)."""
    if not isinstance(rle, dict):
        return None
    counts, size = rle.get("counts"), rle.get("size")
    if not isinstance(counts, list) or not size or len(size) != 2:
        return None
    h, w = int(size[0]), int(size[1])
    total = sum(int(c) for c in counts)
    if total != h * w or h <= 0 or w <= 0:
        return None
    vals = np.arange(len(counts)) % 2
    flat = np.repeat(vals.astype(np.uint8), np.asarray(counts, dtype=np.int64))
    return flat.reshape((h, w), order="F").astype(bool)


def bbox_interior_mask(bbox: Sequence[float], h: int, w: int, shrink: float = 0.2) -> Optional[np.ndarray]:
    """Central part of a bbox, for detections without a mask (edges carry background)."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return None
    xa, xb = int(round(x0 + shrink * bw)), int(round(x1 - shrink * bw))
    ya, yb = int(round(y0 + shrink * bh)), int(round(y1 - shrink * bh))
    xa, xb = max(0, min(w, xa)), max(0, min(w, xb))
    ya, yb = max(0, min(h, ya)), max(0, min(h, yb))
    if xb <= xa or yb <= ya:
        return None
    m = np.zeros((h, w), dtype=bool)
    m[ya:yb, xa:xb] = True
    return m


def colour_stats(rgb: np.ndarray, mask: np.ndarray) -> Optional[Dict[str, Any]]:
    """``lab_mean``, ``hue_hist`` and ``mask_area`` of the masked pixels of one RGB frame."""
    import cv2

    if mask.shape != rgb.shape[:2]:
        return None
    n = int(mask.sum())
    if n < _MIN_PIXELS:
        return None
    px = rgb[mask].reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    lab_mean = [float(lab[:, 0].mean() * 100.0 / 255.0), float(lab[:, 1].mean() - 128.0),
                float(lab[:, 2].mean() - 128.0)]
    hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float64)
    chroma = (hsv[:, 1] >= 0.15 * 255.0) & (hsv[:, 2] >= 0.10 * 255.0)
    if int(chroma.sum()) >= _MIN_PIXELS:
        hist, _ = np.histogram(hsv[chroma, 0], bins=HUE_BINS, range=(0.0, 180.0))
        hue_hist = (hist / max(1, hist.sum())).tolist()
    else:
        hue_hist = [0.0] * HUE_BINS            # achromatic object: no hue to compare
    return {"lab_mean": [round(v, 3) for v in lab_mean], "hue_hist": [round(float(v), 4) for v in hue_hist],
            "mask_area": n, "chromatic_fraction": round(float(chroma.mean()), 4)}


def frame_luma(rgb: np.ndarray) -> float:
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return float(lab[:, :, 0].mean() * 100.0 / 255.0)


# --------------------------------------------------------------------------
# video access
# --------------------------------------------------------------------------


def read_native_frames(video_path: Path, wanted: Sequence[int]) -> Dict[int, np.ndarray]:
    """Sequential grab/retrieve decode of the wanted native frames (RGB). Never seeks: seeking
    trusts the container's frame count, which VFR files over-report."""
    import cv2

    want = set(int(f) for f in wanted)
    out: Dict[int, np.ndarray] = {}
    if not want:
        return out
    last = max(want)
    cap = cv2.VideoCapture(str(video_path))
    try:
        idx = 0
        while idx <= last:
            if not cap.grab():
                break
            if idx in want:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return out


def count_frames(video_path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    n = 0
    try:
        while cap.grab():
            n += 1
    finally:
        cap.release()
    return n


# --------------------------------------------------------------------------
# the cache
# --------------------------------------------------------------------------


def _bbox_key(b: Sequence[float]) -> Tuple[int, int, int, int]:
    return tuple(int(round(float(v))) for v in b[:4])  # type: ignore[return-value]


def compute_instance_appearance(
    video_path: Path, detector: Dict[str, Any], tracker: Dict[str, Any], detector_interval: int = 1,
    native_frames: Optional[int] = None, max_tracks: Optional[int] = None,
) -> Dict[str, Any]:
    """The ``instance_appearance`` payload for one video from its detector + tracker caches.

    Both caches are remapped to native keys first (``scoring.cache_keys``); ``native_frames``
    defaults to the caches' ``num_frames``. Returns ``{"error": ...}`` when the keys cannot be
    mapped — the caller must not write a cache then.
    """
    from evaluation.scoring import cache_keys

    native = int(native_frames or detector.get("num_frames") or tracker.get("num_frames") or 0) or None
    conv_d, k_d = cache_keys.detect_convention(detector, detector_interval, native)
    conv_t, k_t = cache_keys.detect_convention(tracker, detector_interval, native)
    if cache_keys.CONVENTION_UNKNOWN in (conv_d, conv_t):
        return {"error": f"frame_keys_unrecognised: detector={conv_d} tracker={conv_t}"}
    det = cache_keys.remap(detector, conv_d, k_d)
    trk = cache_keys.remap(tracker, conv_t, k_t)

    # (native frame, bbox) -> mask rle, from the detector
    masks: Dict[Tuple[int, Tuple[int, int, int, int]], Any] = {}
    for f, dets in (det.get("frame_detections") or {}).items():
        try:
            fi = int(f)
        except (TypeError, ValueError):
            continue
        for d in dets or []:
            if isinstance(d, dict) and d.get("bbox_2d") is not None and d.get("mask_rle"):
                masks[(fi, _bbox_key(d["bbox_2d"]))] = d["mask_rle"]

    tracks = trk.get("tracks") or {}
    items = sorted(tracks.items(), key=lambda kv: -len((kv[1] or {}).get("frames_visible") or []))
    if max_tracks:
        items = items[:max_tracks]
    wanted = set()
    per_track: Dict[str, List[Tuple[int, Sequence[float]]]] = {}
    for tid, tr in items:
        pts = []
        for pt in (tr or {}).get("trajectory") or []:
            if isinstance(pt, dict) and pt.get("visible", True) and pt.get("bbox") is not None \
                    and isinstance(pt.get("frame"), (int, float)):
                pts.append((int(pt["frame"]), pt["bbox"]))
        per_track[tid] = sorted(pts)
        wanted.update(f for f, _ in pts)

    frames = read_native_frames(Path(video_path), sorted(wanted))
    if wanted and not frames:
        return {"error": f"video_unreadable: {video_path}"}
    luma = {f: round(frame_luma(img), 3) for f, img in frames.items()}

    out_tracks: Dict[str, Any] = {}
    n_rle = n_bbox = 0
    for tid, tr in items:
        rows_f, rows_lab, rows_hue, rows_area, rows_src = [], [], [], [], []
        for f, bbox in per_track.get(tid) or []:
            img = frames.get(f)
            if img is None:
                continue
            h, w = img.shape[:2]
            m = decode_rle(masks.get((f, _bbox_key(bbox))))
            src = "rle"
            if m is None or m.shape != (h, w):
                m = bbox_interior_mask(bbox, h, w)
                src = "bbox"
            if m is None:
                continue
            st = colour_stats(img, m)
            if st is None:
                continue
            rows_f.append(f)
            rows_lab.append(st["lab_mean"])
            rows_hue.append(st["hue_hist"])
            rows_area.append(st["mask_area"])
            rows_src.append(src)
            if src == "rle":
                n_rle += 1
            else:
                n_bbox += 1
        if rows_f:
            out_tracks[tid] = {"label": (tr or {}).get("label", ""), "frames": rows_f, "lab_mean": rows_lab,
                               "hue_hist": rows_hue, "mask_area": rows_area,
                               "mask_source": "rle" if all(s == "rle" for s in rows_src) else "mixed"}
    return {
        "schema_version": SCHEMA_VERSION, "num_frames": native or len(frames), "frame_keys": "native",
        "frame_interval": int(k_d if conv_d != cache_keys.CONVENTION_NATIVE else detector_interval),
        "hue_bins": HUE_BINS, "tracks": out_tracks,
        "frame_luma": {str(f): v for f, v in sorted(luma.items())},
        "source_conventions": {"object_detector": conv_d, "object_tracker": conv_t},
        "mask_rows": {"rle": n_rle, "bbox": n_bbox},
    }


# --------------------------------------------------------------------------
# CLI — one cache dir + one video, or a whole cache root
# --------------------------------------------------------------------------


def _load(video_dir: Path, tool: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    p = video_dir / f"{tool}.json"
    if not p.exists():
        return {}, {}
    with open(p, encoding="utf-8") as f:
        payload = json.load(f)
    return (payload.get("data") or {}), (payload.get("metadata") or {})


def resolve_video(video_dir: Path, video_root: Optional[Path], det_meta: Dict[str, Any]) -> Optional[Path]:
    """The video a cache dir describes: recorded path, else by name under ``video_root``."""
    recorded = det_meta.get("video_path")
    if recorded and Path(recorded).exists():
        return Path(recorded)
    if video_root is None:
        return None
    names = []
    if recorded:
        names.append(Path(recorded).name)
    d = video_dir.name
    names += [f"{d}.mp4"]
    # cache dirs carry a content hash and a role suffix (`_original`, `_mismatch`, …): peel up to
    # three trailing tokens and try each prefix — a stem is unique, so the first hit is the video
    for _ in range(3):
        if "_" not in d:
            break
        d = d.rsplit("_", 1)[0]
        names.append(f"{d}.mp4")
    for n in names:
        for cand in (video_root / n, *sorted(video_root.rglob(n))[:1]):
            if cand.exists():
                return cand
    return None


def build_one(video_dir: Path, video_path: Path, force: bool = False, max_tracks: Optional[int] = None) -> str:
    out = video_dir / f"{CACHE_NAME}.json"
    if out.exists() and not force:
        return "cached"
    det, det_meta = _load(video_dir, "object_detector")
    trk, _ = _load(video_dir, "object_tracker")
    if not det or not trk:
        return "missing_inputs"
    interval = int(det_meta.get("frame_interval", 1) or 1)
    data = compute_instance_appearance(video_path, det, trk, interval, max_tracks=max_tracks)
    if data.get("error"):
        return str(data["error"])
    payload = {"tool_name": CACHE_NAME, "video_id": video_dir.name, "data": data,
               "metadata": {"frame_interval": data["frame_interval"], "source": "instance_appearance.build_one",
                            "video_path": str(video_path), "width": det_meta.get("width"),
                            "height": det_meta.get("height"), "fps": det_meta.get("fps")}}
    tmp = out.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp.replace(out)
    return "written"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build instance_appearance caches (per-track colour statistics).")
    ap.add_argument("--cache-root", type=Path, required=True, help="root holding one directory per video")
    ap.add_argument("--video-root", type=Path, default=None, help="where the videos live (by name)")
    ap.add_argument("--video-ids", nargs="*", default=None, help="only these cache directories")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-tracks", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dirs = [d for d in sorted(args.cache_root.iterdir()) if d.is_dir() and (d / "object_tracker.json").exists()]
    if args.video_ids:
        want = set(args.video_ids)
        dirs = [d for d in dirs if d.name in want or any(d.name.startswith(w) for w in want)]
    tally: Dict[str, int] = {}
    for d in dirs:
        _, det_meta = _load(d, "object_detector")
        video = resolve_video(d, args.video_root, det_meta)
        if video is None:
            status = "video_not_found"
        else:
            try:
                status = build_one(d, video, force=args.force, max_tracks=args.max_tracks)
            except Exception as e:  # noqa: BLE001
                status = f"error:{type(e).__name__}:{e}"
        tally[status] = tally.get(status, 0) + 1
        logger.info("%s: %s", d.name, status)
    logger.info("done: %s", json.dumps(tally))
    return 0


if __name__ == "__main__":
    sys.exit(main())
