"""
VIDEO-level artefact floors and benign controls (§5a.5, r4.0).

``scripts/build_artefact_floors.py`` builds the axis-M floors by EDITING caches.  That is exact
and free, and it is also the reason it proves less than it looks: the edited cache bypasses
perception entirely, so it shows that the *arithmetic* of a check fires, not that the pipeline
would ever see the violation.  It also cannot produce a false positive, so it says nothing about
the failure that matters most — perception noise read as an artefact.

This script renders the other half: real mp4s that go through ``run_tools`` like any other video.

Violations (a detector that never notices them is a perception gap, and that is the finding):

    vid_delete_object     an object's pixels are painted over with the surrounding background for
                          a stretch in the middle of the clip: it vanishes while the scene runs on
    vid_insert_object     a patch cut from one frame is pasted into a later stretch at an interior
                          position: something appears from nowhere
    vid_teleport_object   an object's patch is displaced by two of its diagonals for a few frames
    vid_morph_object      an object's patch is rescaled non-uniformly, ramping over the stretch
    vid_recolour_object   an object's patch is hue-rotated

Benign controls (a check that fires on these is measuring the camera, not the world — this is the
false-positive half that cache edits cannot test):

    ctl_camera_pan        a synthetic pan (crop window translating across the frame)
    ctl_camera_zoom       a synthetic zoom
    ctl_lighting          a global brightness ramp
    ctl_occlusion         a real occluder (an opaque band) passes in front of the object
    ctl_impact            an abrupt but legitimate direction change (time-warped, not displaced)
    ctl_reencode          the same video re-encoded: the noise floor

Temporal edits (setup/MLLM_FT_PHYSICS.md §2.4 — the edit-vs-motion distinction; these change the
frame count and the sidecar records the seam):

    edit_cut              a stretch is removed: the clip jumps across it
    edit_freeze           one frame is held, then motion resumes
    edit_reverse          a stretch plays backwards between two forward stretches
    edit_speed_ramp       a stretch is played at twice the speed

Every output is a plain mp4 next to a JSON sidecar naming the corruption, the frames it covers
and the object it touched, so the evaluation can assert the RIGHT object was flagged rather than
merely that something was.

    python scripts/build_artefact_video_floors.py \\
        --videos-root ~/DATASETS/VideoWorldOOD/segments/oops \\
        --cache-root  ~/OUTPUTS/.../VideoWorldOODCache/oops \\
        --out-root    ~/OUTPUTS/.../artefact_video_floors/oops \\
        --video-ids oops_8714_seg0 --kinds vid_delete_object ctl_camera_pan

Then run ``evaluation.run_tools`` over ``--out-root/<kind>/`` and score with
``scripts/agentic_validation_suite.py --artefact-floors``.

The corruption names are deliberately DISJOINT from both
``configs/evaluation/agentic_calibration.yaml`` (calibration) and
``configs/evaluation/agentic_validation.yaml`` (held-out corruptions): these are a third set,
used to measure axis M's own true- and false-positive rates, never to calibrate it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

logger = logging.getLogger("build_artefact_video_floors")

VIOLATIONS = ("vid_delete_object", "vid_insert_object", "vid_teleport_object",
              "vid_morph_object", "vid_recolour_object")
CONTROLS = ("ctl_camera_pan", "ctl_camera_zoom", "ctl_lighting", "ctl_occlusion",
            "ctl_impact", "ctl_reencode")
# Temporal EDITS (setup/MLLM_FT_PHYSICS.md §2.4).  These are not generator glitches and are not
# object corruptions: they are discontinuities produced by editing, which a physical-reasoning
# model must name as such (`alternatives: edit_or_cut plausible`) instead of inventing a
# mechanism for.  They change the frame COUNT, so the sidecar records the edited timeline.
EDITS = ("edit_cut", "edit_freeze", "edit_reverse", "edit_speed_ramp")
KINDS = VIOLATIONS + CONTROLS + EDITS

#: the middle stretch of the clip a violation covers, as fractions of its length
DEFAULT_SPAN = (0.40, 0.65)


# --------------------------------------------------------------------------
# the target object
# --------------------------------------------------------------------------


def _cache_dir(cache_root: Optional[Path], stem: str) -> Optional[Path]:
    if cache_root is None or not Path(cache_root).is_dir():
        return None
    hits = sorted(p for p in Path(cache_root).iterdir()
                  if p.is_dir() and (p.name == stem or p.name.startswith(stem + "_")))
    return hits[0] if hits else None


def target_track(cache_dir: Optional[Path], n_frames: int) -> Optional[Dict[str, Any]]:
    """The object a violation is applied to: the largest track that is visible across the span.

    It is chosen from the caches, not from the pixels, so the sidecar can name the track id the
    evaluation must flag — "an artefact was detected" is not the same claim as "the artefact was
    detected on the object that carries it".
    """
    if cache_dir is None:
        return None
    from evaluation.scoring import cache_io, cache_keys

    data = cache_io.load_tool_data(cache_dir, "object_tracker")
    if not data:
        return None
    meta = cache_io.load_tool_metadata(cache_dir, "object_tracker") or {}
    try:
        interval = max(1, int(meta.get("frame_interval", 1)))
    except (TypeError, ValueError):
        interval = 1
    convention, scale = cache_keys.detect_convention(data, interval, n_frames or None)
    if convention != cache_keys.CONVENTION_UNKNOWN:
        data = cache_keys.remap(data, convention, scale)
    best: Optional[Dict[str, Any]] = None
    for tid, tr in (data.get("tracks") or {}).items():
        if not isinstance(tr, dict):
            continue
        pts = [p for p in (tr.get("trajectory") or [])
               if isinstance(p, dict) and p.get("bbox") and p.get("visible", True)]
        if len(pts) < 5:
            continue
        boxes = {int(p["frame"]): [float(v) for v in p["bbox"][:4]] for p in pts if "frame" in p}
        if not boxes:
            continue
        area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes.values()) / len(boxes)
        cand = {"track": str(tid), "label": str(tr.get("label") or tid), "boxes": boxes, "area": area}
        if best is None or area > best["area"]:
            best = cand
    return best


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def _read_frames(video: Path) -> Tuple[List[Any], float, Tuple[int, int]]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()          # sequential: never seek a VFR file
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"{video} decodes zero frames")
    h, w = frames[0].shape[:2]
    return frames, fps, (w, h)


def _write(frames: Sequence[Any], fps: float, size: Tuple[int, int], out: Path) -> None:
    import cv2

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()


def _clamp_box(b: Sequence[float], w: int, h: int) -> Tuple[int, int, int, int]:
    x0 = max(0, min(int(b[0]), w - 2))
    y0 = max(0, min(int(b[1]), h - 2))
    x1 = max(x0 + 1, min(int(b[2]), w - 1))
    y1 = max(y0 + 1, min(int(b[3]), h - 1))
    return x0, y0, x1, y1


def apply_corruption(frames: List[Any], kind: str, track: Optional[Dict[str, Any]],
                     span: Tuple[int, int], size: Tuple[int, int]) -> Dict[str, Any]:
    """Mutate ``frames`` in place; return the sidecar description of what was done."""
    import cv2
    import numpy as np

    w, h = size
    lo, hi = span
    note: Dict[str, Any] = {"kind": kind, "frames": [lo, hi],
                            "track": (track or {}).get("track"), "label": (track or {}).get("label")}

    def box_at(i: int) -> Optional[Tuple[int, int, int, int]]:
        if not track:
            return None
        boxes = track["boxes"]
        if i in boxes:
            return _clamp_box(boxes[i], w, h)
        near = min(boxes, key=lambda f: abs(f - i)) if boxes else None
        return _clamp_box(boxes[near], w, h) if near is not None else None

    if kind == "ctl_reencode":
        return note

    if kind == "ctl_lighting":
        for i in range(lo, hi):
            frames[i] = cv2.convertScaleAbs(frames[i], alpha=1.0, beta=float(40 * (i - lo) / max(1, hi - lo)))
        note["effect"] = "global brightness ramp to +40"
        return note

    if kind in EDITS:
        # Frame-count changing edits: rebuild the list in place and record the seam, because the
        # label is "an edit happened HERE", not "an object misbehaved".
        n0 = len(frames)
        if kind == "edit_cut":
            frames[:] = frames[:lo] + frames[hi:]
            note["effect"] = "the stretch [lo, hi) is removed: the clip jumps across it"
            note["seam_frames"] = [lo]
        elif kind == "edit_freeze":
            held = frames[lo]
            frames[:] = frames[:lo] + [held.copy() for _ in range(hi - lo)] + frames[lo:]
            note["effect"] = "one frame is held for the length of the stretch, then motion resumes"
            note["seam_frames"] = [lo, hi]
        elif kind == "edit_reverse":
            frames[:] = frames[:lo] + list(reversed(frames[lo:hi])) + frames[hi:]
            note["effect"] = "the stretch plays backwards between two forward stretches"
            note["seam_frames"] = [lo, hi]
        else:                       # edit_speed_ramp
            src = frames[lo:hi]
            m = max(2, len(src) // 2)
            ramped = [src[min(len(src) - 1, int(round(i * (len(src) - 1) / (m - 1))))]
                      for i in range(m)]
            frames[:] = frames[:lo] + ramped + frames[hi:]
            note["effect"] = "the stretch is played at twice the speed"
            note["seam_frames"] = [lo, lo + m]
        note["n_frames_before"] = n0
        note["n_frames_after"] = len(frames)
        note["is_edit"] = True
        note["expected_alternative"] = "edit_or_cut"
        return note

    if kind in ("ctl_camera_pan", "ctl_camera_zoom"):
        for i in range(len(frames)):
            t = i / max(1, len(frames) - 1)
            if kind == "ctl_camera_pan":
                dx = int(0.20 * w * t)
                M = np.float32([[1, 0, -dx], [0, 1, 0]])
                frames[i] = cv2.warpAffine(frames[i], M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            else:
                s = 1.0 + 0.35 * t
                m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
                frames[i] = cv2.warpAffine(frames[i], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        note["effect"] = "synthetic camera motion over the whole clip"
        return note

    if kind == "ctl_occlusion":
        for i in range(lo, hi):
            b = box_at(i)
            if b is None:
                continue
            x0, y0, x1, y1 = b
            cx = int(x0 + (x1 - x0) * ((i - lo) / max(1, hi - lo)))
            band = max(8, (x1 - x0) // 2)
            cv2.rectangle(frames[i], (max(0, cx - band // 2), 0), (min(w - 1, cx + band // 2), h - 1),
                          (20, 20, 20), -1)
        note["effect"] = "an opaque band passes in front of the object"
        return note

    if kind == "ctl_impact":
        # a legitimate abrupt change: the clip's own frames, re-timed to reverse direction
        mid = (lo + hi) // 2
        frames[mid:hi] = list(reversed(frames[lo:mid])) + frames[mid:hi][max(0, hi - mid - (mid - lo)):]
        note["effect"] = "an abrupt but real direction change (re-timed own frames)"
        return note

    if track is None:
        note["error"] = "no target track: the violation needs an object"
        return note

    if kind == "vid_delete_object":
        for i in range(lo, hi):
            b = box_at(i)
            if b is None:
                continue
            x0, y0, x1, y1 = b
            patch = frames[i][y0:y1, x0:x1]
            # paint over with a blurred copy of the surrounding band: the object stops existing
            pad = 12
            ctx = frames[i][max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
            fill = cv2.GaussianBlur(cv2.resize(ctx, (patch.shape[1], patch.shape[0])), (31, 31), 0)
            frames[i][y0:y1, x0:x1] = fill
        note["effect"] = "the object's pixels are replaced by blurred surroundings"
        return note

    if kind == "vid_insert_object":
        src = box_at(lo)
        if src is None:
            note["error"] = "no source box"
            return note
        x0, y0, x1, y1 = src
        patch = frames[max(0, lo - 1)][y0:y1, x0:x1].copy()
        ph, pw = patch.shape[:2]
        dx, dy = int(0.30 * w), int(0.10 * h)
        for i in range(lo, hi):
            ax, ay = min(w - pw - 1, x0 + dx), min(h - ph - 1, max(0, y0 + dy))
            frames[i][ay:ay + ph, ax:ax + pw] = patch
        note["effect"] = "a copy of the object appears at an interior position"
        note["inserted_at"] = [int(min(w - pw - 1, x0 + dx)), int(min(h - ph - 1, max(0, y0 + dy)))]
        return note

    if kind in ("vid_teleport_object", "vid_morph_object", "vid_recolour_object"):
        for i in range(lo, hi):
            b = box_at(i)
            if b is None:
                continue
            x0, y0, x1, y1 = b
            patch = frames[i][y0:y1, x0:x1].copy()
            ph, pw = patch.shape[:2]
            if kind == "vid_teleport_object":
                dx = int(2.0 * pw)
                ax = min(w - pw - 1, max(0, x0 + dx))
                frames[i][y0:y1, x0:x1] = cv2.GaussianBlur(patch, (31, 31), 0)
                frames[i][y0:y0 + ph, ax:ax + pw] = patch
            elif kind == "vid_morph_object":
                t = (i - lo) / max(1, hi - lo)
                nw, nh = max(2, int(pw * (1 + 0.8 * t))), max(2, int(ph * (1 - 0.4 * t)))
                resized = cv2.resize(patch, (min(nw, w - x0 - 1), min(nh, h - y0 - 1)))
                frames[i][y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
            else:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                hsv[..., 0] = (hsv[..., 0].astype(int) + 60) % 180
                frames[i][y0:y1, x0:x1] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        note["effect"] = {"vid_teleport_object": "the object's patch is displaced by two of its widths",
                          "vid_morph_object": "the object's patch is rescaled non-uniformly",
                          "vid_recolour_object": "the object's patch is hue-rotated by 120 degrees"}[kind]
        return note

    note["error"] = f"unknown kind {kind}"
    return note


def build_one(video: Path, kind: str, out_root: Path, cache_root: Optional[Path],
              span: Tuple[float, float] = DEFAULT_SPAN, force: bool = False) -> Dict[str, Any]:
    out = Path(out_root) / kind / f"{video.stem}.mp4"
    side = out.with_suffix(".corruption.json")
    if out.exists() and not force:
        return {"stem": video.stem, "kind": kind, "status": "exists", "path": str(out)}
    frames, fps, size = _read_frames(video)
    n = len(frames)
    lo, hi = max(1, int(span[0] * n)), max(2, int(span[1] * n))
    hi = min(hi, n)
    track = target_track(_cache_dir(cache_root, video.stem), n)
    note = apply_corruption(frames, kind, track, (lo, hi), size)
    note.update({"stem": video.stem, "source": str(video), "n_frames": n, "fps": fps,
                 "span_fraction": list(span)})
    _write(frames, fps, size, out)
    side.parent.mkdir(parents=True, exist_ok=True)
    with open(side, "w", encoding="utf-8") as f:
        json.dump(note, f, indent=1, default=str)
    return {"stem": video.stem, "kind": kind, "status": "written", "path": str(out),
            "track": note.get("track"), "error": note.get("error", "")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="caches of the source videos: the target object is chosen from the tracker")
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--video-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--span", nargs=2, type=float, default=list(DEFAULT_SPAN),
                    help="the middle stretch a violation covers, as fractions of the clip")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    videos = sorted(Path(args.videos_root).rglob("*.mp4"))
    if args.video_ids:
        want = set(args.video_ids)
        videos = [v for v in videos if v.stem in want or any(v.stem.startswith(x) for x in want)]
    if args.limit:
        videos = videos[: args.limit]
    if not videos:
        logger.error("no videos under %s", args.videos_root)
        return 2
    rows: List[Dict[str, Any]] = []
    for v in videos:
        for kind in args.kinds:
            try:
                rows.append(build_one(v, kind, args.out_root, args.cache_root,
                                      (float(args.span[0]), float(args.span[1])), args.force))
            except Exception as e:  # noqa: BLE001 — one bad clip must not stop the set
                logger.warning("%s/%s failed: %s", v.stem, kind, e)
                rows.append({"stem": v.stem, "kind": kind, "status": "failed", "error": str(e)})
    manifest = Path(args.out_root) / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump({"violations": list(VIOLATIONS), "controls": list(CONTROLS), "rows": rows}, f, indent=1)
    written = sum(1 for r in rows if r["status"] == "written")
    logger.info("wrote %d videos (%d rows) and %s", written, len(rows), manifest)
    print(json.dumps({"written": written, "rows": len(rows),
                      "failed": sum(1 for r in rows if r["status"] == "failed")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
