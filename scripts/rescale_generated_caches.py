"""Rescale/quarantine generated-video perception caches after conforming.

Run AFTER ``scripts/conform_generated_videos.py --mode swap`` has replaced
each generated video with its original-shape resize.  The videos keep
their exact paths, so cache keys (``{stem}_{md5(resolved_path)[:8]}``)
are unchanged and each existing per-video cache dir still belongs to its
video — but its contents were computed at the old 832x480 resolution.

Per cache dir this script:

  * RESCALES in place (exact affine px mapping — the conformed video is a
    pure per-axis rescale of the old one):
      - ``object_detector.json``  bbox_2d / centroid / mask_area_px /
        mask_rle (decode -> NEAREST resize -> re-encode)
      - ``object_tracker.json``   trajectory bbox / center / mask_area_px
  * QUARANTINES to ``stale_832x480/`` (values or embeddings are functions
    of the old pixels and cannot be corrected post-hoc; the phase-2 rerun
    recomputes them):
      depth, boxer 3D, vitpose, cotracker, optical flow, scene flow,
      motion/contact/spatial/scene-graph (geometry-derived), CLIP, VJEPA,
      pixel metrics, per-video vbench caches
  * KEEPS, patching metadata geometry (resolution-agnostic VLM outputs):
      vlm_discovery, material_classifier, frame/video captions,
      scene_graph_builder_vlm, alignment.json

``chunk_*`` cache dirs (from ``.chunks_*`` generation intermediates) are
never touched — they are not scored.

Example (Cluster):
  python scripts/rescale_generated_caches.py \
      --generation-root ~/OUTPUTS/VideoGeneration/paper_ablation \
      --cache-root ~/OUTPUTS/VideoWorldOODCache/paper_ablation \
      --mode apply --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Cache files invalidated by the resize — moved to stale_832x480/.
QUARANTINE = [
    "depth_estimator.json", "depth_maps",
    "boxer_3d_obbs.json",
    "vitpose_poses.json",
    "point_tracker.json",
    "optical_flow_estimator.json",
    "scene_flow_estimator.json", "scene_flow",
    "motion_estimator.json",
    "contact_detector.json", "spatial_relation.json",
    "scene_graph_builder.json",
    "clip_extractor.json", "clip_features",
    "vjepa2_extractor.json", "vjepa2_features",
    "pixel_metrics.json",
    "vbench_consistency.json", "vbench_motion.json",
    "vbench_quality.json", "vbench.json",
]

# Resolution-agnostic caches kept in place; ToolResult wrappers among them
# get their stamped metadata geometry patched to the new shape.
KEEP_PATCH = [
    "vlm_discovery.json", "material_classifier.json",
    "frame_captioner.json", "video_captioner.json",
    "scene_graph_builder_vlm.json",
]

RESCALE = ["object_detector.json", "object_tracker.json"]


# ---------------------------------------------------------------------------
# RLE helpers (mirrors sam3_backend._mask_to_rle/_rle_to_mask — column-major)
# ---------------------------------------------------------------------------

def _rle_to_mask(rle: Dict[str, Any]) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for run_len in rle["counts"]:
        flat[pos: pos + run_len] = val
        pos += run_len
        val = not val
    return flat.reshape((h, w), order="F")


def _mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    flat = mask.flatten(order="F").astype(np.uint8)
    n = len(flat)
    if n == 0:
        return {"counts": [], "size": list(mask.shape)}
    diff = np.diff(flat)
    change_idx = np.where(diff != 0)[0] + 1
    boundaries = np.concatenate(([0], change_idx, [n]))
    runs = np.diff(boundaries).tolist()
    return {"counts": runs, "size": list(mask.shape)}


def _rescale_rle(
    rle: Dict[str, Any], new_w: int, new_h: int,
) -> Dict[str, Any]:
    from PIL import Image

    mask = _rle_to_mask(rle)
    pil = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (new_w, new_h), Image.NEAREST,
    )
    return _mask_to_rle(np.asarray(pil) > 127)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _video_id(video_path: Path) -> str:
    """Cache key for a generated video (suffix 'none' -> empty)."""
    h = hashlib.md5(str(video_path.resolve()).encode()).hexdigest()[:8]
    return f"{video_path.stem}_{h}"


def probe_shape(path: Path) -> Tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return w, h


def _scale_bbox(b: List, sx: float, sy: float) -> List[int]:
    return [
        int(round(b[0] * sx)), int(round(b[1] * sy)),
        int(round(b[2] * sx)), int(round(b[3] * sy)),
    ]


# ---------------------------------------------------------------------------
# Per-video surgery
# ---------------------------------------------------------------------------

def _quarantine_stale(cache_dir: Path, stale: Path) -> int:
    """Move every QUARANTINE entry out of the cache root into ``stale``.

    Idempotent: if a same-named file is already quarantined, the root copy
    is simply removed. Returns the number of entries handled.
    """
    n = 0
    for name in QUARANTINE:
        src = cache_dir / name
        if not src.exists():
            continue
        stale.mkdir(exist_ok=True)
        dst = stale / name
        if dst.exists():
            if src.is_dir():
                shutil.rmtree(src)
            else:
                src.unlink()
        else:
            shutil.move(str(src), str(dst))
        n += 1
    return n


def _load(path: Path) -> Optional[Dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _dump(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    tmp.replace(path)


def _rescale_detector(
    wrapper: Dict, sx: float, sy: float, new_w: int, new_h: int,
) -> Dict:
    data = wrapper.get("data", {})
    for dets in data.get("frame_detections", {}).values():
        for det in dets:
            if "bbox_2d" in det:
                det["bbox_2d"] = _scale_bbox(det["bbox_2d"], sx, sy)
            if "centroid" in det:
                det["centroid"] = [
                    det["centroid"][0] * sx, det["centroid"][1] * sy,
                ]
            if "mask_area_px" in det:
                det["mask_area_px"] = int(round(
                    det["mask_area_px"] * sx * sy
                ))
            if "mask_rle" in det and det["mask_rle"]:
                det["mask_rle"] = _rescale_rle(det["mask_rle"], new_w, new_h)
    return wrapper


def _rescale_tracker(
    wrapper: Dict, sx: float, sy: float, new_w: int, new_h: int,
) -> Dict:
    data = wrapper.get("data", {})
    for track in data.get("tracks", {}).values():
        for pt in track.get("trajectory", []):
            if "bbox" in pt:
                pt["bbox"] = _scale_bbox(pt["bbox"], sx, sy)
            if "center" in pt:
                pt["center"] = [pt["center"][0] * sx, pt["center"][1] * sy]
            if "mask_area_px" in pt:
                pt["mask_area_px"] = int(round(pt["mask_area_px"] * sx * sy))
    return wrapper


def _patch_meta(wrapper: Dict, new_w: int, new_h: int) -> bool:
    """Update stamped geometry in a ToolResult wrapper. True if changed."""
    meta = wrapper.get("metadata")
    if not isinstance(meta, dict):
        return False
    changed = False
    if meta.get("width") not in (None, new_w):
        meta["width"] = new_w
        changed = True
    if meta.get("height") not in (None, new_h):
        meta["height"] = new_h
        changed = True
    return changed


def surgery_one(job: Tuple[str, str, bool]) -> Dict:
    video_s, cache_dir_s, dry_run = job
    video, cache_dir = Path(video_s), Path(cache_dir_s)
    result: Dict[str, Any] = {"video": video.name, "status": "ok",
                              "rescaled": 0, "quarantined": 0, "patched": 0}
    try:
        new_w, new_h = probe_shape(video)
        if new_w <= 0 or new_h <= 0:
            return {**result, "status": "error", "detail": "probe failed"}

        # Old geometry: detector metadata when stamped (also the
        # idempotency check — equal to the new shape means this cache was
        # already rescaled). Caches built before run_tools stamped
        # geometry lack width/height; for those, probe the quarantined
        # pre-swap video (<stem>.mp4.old832) — that IS the old shape.
        stale = cache_dir / "stale_832x480"
        det_path = cache_dir / "object_detector.json"
        det = _load(det_path)
        if det is None:
            # No SAM3 cache to rescale (video never detected in the old
            # run) — phase 2 will compute it fresh. But any leftover
            # resolution-contaminated caches (esp. pixel_metrics / vbench,
            # which phase 2/6 never rewrite) are still stale and MUST be
            # moved out of the read path so scoring can't pick them up.
            if not dry_run:
                result["quarantined"] += _quarantine_stale(cache_dir, stale)
            return {**result, "status": "no-detector-quarantined"}
        meta = det.get("metadata") or {}
        old_w, old_h = meta.get("width"), meta.get("height")
        if old_w and old_h and (old_w, old_h) == (new_w, new_h):
            return {**result, "status": "already-done"}
        if not old_w or not old_h:
            old832 = video.with_name(video.name + ".old832")
            if not old832.exists():
                return {**result, "status": "error",
                        "detail": "no geometry in metadata and no .old832"}
            old_w, old_h = probe_shape(old832)
            if old_w <= 0 or old_h <= 0:
                return {**result, "status": "error",
                        "detail": "old832 probe failed"}

        sx, sy = new_w / old_w, new_h / old_h

        if not dry_run:
            # 1. Rescale SAM3 caches in place.
            _rescale_detector(det, sx, sy, new_w, new_h)
            dmeta = det.setdefault("metadata", {})
            dmeta["width"] = new_w
            dmeta["height"] = new_h
            dmeta["rescaled_from"] = [old_w, old_h]
            _dump(det_path, det)
            result["rescaled"] += 1

            trk_path = cache_dir / "object_tracker.json"
            trk = _load(trk_path)
            if trk is not None:
                _rescale_tracker(trk, sx, sy, new_w, new_h)
                trk.setdefault("metadata", {})["width"] = new_w
                trk["metadata"]["height"] = new_h
                trk["metadata"]["rescaled_from"] = [old_w, old_h]
                _dump(trk_path, trk)
                result["rescaled"] += 1

            # 2. Quarantine resolution-contaminated caches.
            result["quarantined"] += _quarantine_stale(cache_dir, stale)

            # 3. Patch kept VLM caches' stamped geometry.
            for name in KEEP_PATCH:
                p = cache_dir / name
                obj = _load(p)
                if obj is not None and _patch_meta(obj, new_w, new_h):
                    _dump(p, obj)
                    result["patched"] += 1

            # 4. Alignment sidecars may carry backfilled top-level
            # width/height (scripts/backfill_alignment_metadata.py
            # --geometry) — refresh them in both the cache mirror and the
            # generation-side {stem}.align.json.
            for p in (
                cache_dir / "alignment.json",
                video.parent / f"{video.stem}.align.json",
            ):
                obj = _load(p)
                if obj is None:
                    continue
                if "width" in obj or "height" in obj:
                    if (obj.get("width"), obj.get("height")) != (new_w, new_h):
                        obj["width"] = new_w
                        obj["height"] = new_h
                        _dump(p, obj)
                        result["patched"] += 1
        return result
    except Exception as e:
        return {**result, "status": "error", "detail": repr(e)}


# ---------------------------------------------------------------------------
# Discovery / driver
# ---------------------------------------------------------------------------

def collect_jobs(
    generation_root: Path, cache_root: Path,
    datasets: List[str], cells: Optional[List[str]], dry_run: bool,
) -> Tuple[List[Tuple[str, str, bool]], int]:
    jobs: List[Tuple[str, str, bool]] = []
    missing_cache = 0
    for cell_dir in sorted(generation_root.glob("*/*/1/*")):
        if not cell_dir.is_dir() or cell_dir.name not in datasets:
            continue
        rel = "/".join(cell_dir.parts[-4:-2])
        if cells and rel not in cells:
            continue
        cache_cell = cache_root / cell_dir.relative_to(generation_root)
        for mp4 in sorted(cell_dir.glob("*.mp4")):
            cache_dir = cache_cell / _video_id(mp4)
            if not cache_dir.is_dir():
                missing_cache += 1
                continue
            jobs.append((str(mp4), str(cache_dir), dry_run))
    return jobs, missing_cache


def mode_verify(jobs: List[Tuple[str, str, bool]]) -> int:
    problems = done = 0
    for video_s, cache_dir_s, _ in jobs:
        cache_dir = Path(cache_dir_s)
        new_w, new_h = probe_shape(Path(video_s))
        # No-detector dirs are checked for leftover stale files too — they
        # skip the geometry check (nothing was rescaled) but still must
        # not carry stale pixel_metrics/vbench in the read path.
        det = _load(cache_dir / "object_detector.json")
        if det is not None:
            meta = det.get("metadata", {})
            if (meta.get("width"), meta.get("height")) != (new_w, new_h):
                problems += 1
                print(f"  STALE-GEOMETRY {cache_dir.name}: cache "
                      f"{meta.get('width')}x{meta.get('height')} "
                      f"vs video {new_w}x{new_h}")
                continue
        leftover = [n for n in QUARANTINE if (cache_dir / n).exists()]
        if leftover:
            problems += 1
            print(f"  LEFTOVER {cache_dir.name}: {leftover}")
            continue
        done += 1
    print(f"verify: {done} cache dirs consistent, {problems} problems")
    return 1 if problems else 0


def mode_cleanup(jobs: List[Tuple[str, str, bool]], dry_run: bool) -> int:
    removed = 0
    for _, cache_dir_s, _ in jobs:
        stale = Path(cache_dir_s) / "stale_832x480"
        if stale.is_dir():
            if not dry_run:
                shutil.rmtree(stale)
            removed += 1
    print(f"cleanup: {removed} stale_832x480 dirs removed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generation-root", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--mode", required=True,
                    choices=["apply", "verify", "cleanup"])
    ap.add_argument("--datasets", nargs="+",
                    default=["oops", "captaincook"])
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.generation_root = args.generation_root.expanduser()
    args.cache_root = args.cache_root.expanduser()

    jobs, missing_cache = collect_jobs(
        args.generation_root, args.cache_root,
        args.datasets, args.cells, args.dry_run,
    )
    print(f"{args.mode}: {len(jobs)} video/cache pairs "
          f"({missing_cache} videos without cache dirs)")

    if args.mode == "verify":
        return mode_verify(jobs)
    if args.mode == "cleanup":
        return mode_cleanup(jobs, args.dry_run)

    counts: Dict[str, int] = {}
    errors: List[str] = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(surgery_one, jobs), 1):
            counts[res["status"]] = counts.get(res["status"], 0) + 1
            if res["status"] == "error":
                errors.append(f"{res['video']}: {res.get('detail')}")
            if i % 500 == 0 or i == len(jobs):
                print(f"  processed {i}/{len(jobs)} {counts}", flush=True)
    for e in errors[:50]:
        print(f"  ERROR {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
