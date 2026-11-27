"""
Build the physical-plausibility floors for the generation-artefact checks by EDITING the ceiling's
caches (setup/AGENTIC_EVALUATION.md §5.7, r3.17). No video is synthesised: each floor is the
ceiling directory with one cache rewritten to contain exactly the violation its check must
detect, so the floor is exact, costs nothing and cannot disagree with the tracker.

    floor_pp_entry     a copy of each of the K largest tracks starts mid-window at an interior,
                       unoccluded position (``unexplained_entry``)
    floor_pp_exit      the K largest tracks end mid-window while interior and unoccluded
                       (``unexplained_exit``)
    floor_pp_shape     every other entry of the K largest tracks has its aspect and area jittered
                       (``shape_jitter``)
    floor_pp_colour    every other appearance row of the K largest tracks is shifted in a*/b* and
                       its hue histogram rolled (``hue_shift``; needs ``instance_appearance``)
    floor_pp_teleport  every third entry of the K largest tracks is displaced by two bbox
                       diagonals (``track_teleport``)

Edits are applied in the cache's OWN key space (scaled keys stay scaled); only the window start
is mapped from native frames through ``scoring.cache_keys``. Everything else in the directory is
symlinked (copied where symlinks are unavailable), and the ceiling's video is linked under the
role's name so anchor review can still show frames.

    python scripts/build_artefact_floors.py --calibration-cache ~/tmp/agentic5/cal/oops \\
        --calibration-videos ~/tmp/agentic5/calvids/oops [--k 3] [--force]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.scoring import cache_keys  # noqa: E402
from evaluation.scoring.axis_m_artefacts import is_background  # noqa: E402

logger = logging.getLogger("build_artefact_floors")

ROLES = ("floor_pp_entry", "floor_pp_exit", "floor_pp_shape", "floor_pp_colour", "floor_pp_teleport")
EDITED = {"floor_pp_entry": ["object_tracker.json"], "floor_pp_exit": ["object_tracker.json"],
          "floor_pp_shape": ["object_tracker.json"], "floor_pp_colour": ["instance_appearance.json"],
          "floor_pp_teleport": ["object_tracker.json"]}
_MARGIN = 0.05          # interior = at least this fraction of W/H away from every edge (metric: 0.03)
_WARM_S = 0.15          # the metric's warm-up / cool-down: a ghost must start after it, a cut end before it


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _load(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    except (OSError, NotImplementedError):
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _frame_size(meta: Dict[str, Any], tracks: Dict[str, Any]) -> Tuple[float, float]:
    w, h = meta.get("width"), meta.get("height")
    if w and h:
        return float(w), float(h)
    xs = [pt["bbox"][2] for t in tracks.values() for pt in t.get("trajectory") or [] if pt.get("bbox")] or [1.0]
    ys = [pt["bbox"][3] for t in tracks.values() for pt in t.get("trajectory") or [] if pt.get("bbox")] or [1.0]
    return float(max(xs)), float(max(ys))


def _visible(track: Dict[str, Any]) -> List[Dict[str, Any]]:
    return sorted((pt for pt in track.get("trajectory") or []
                   if isinstance(pt, dict) and pt.get("visible", True) and pt.get("bbox") is not None
                   and isinstance(pt.get("frame"), (int, float))), key=lambda p: p["frame"])


def _interior(b: Sequence[float], w: float, h: float) -> bool:
    return b[0] > _MARGIN * w and b[1] > _MARGIN * h and b[2] < w * (1 - _MARGIN) and b[3] < h * (1 - _MARGIN)


def _covered(b: Sequence[float], other: Sequence[float]) -> float:
    ix = max(0.0, min(b[2], other[2]) - max(b[0], other[0]))
    iy = max(0.0, min(b[3], other[3]) - max(b[1], other[1]))
    a = (b[2] - b[0]) * (b[3] - b[1])
    return ix * iy / a if a > 0 else 0.0


def _unoccluded(b: Sequence[float], frame: int, tracks: Dict[str, Any], skip: str, tol: int,
                frame_area: float = float("inf")) -> bool:
    """Same notion of an occluder as the metric: not a background surface, not most of the frame."""
    for tid, t in tracks.items():
        if tid == skip or is_background(str(t.get("label") or tid)):
            continue
        for pt in t.get("trajectory") or []:
            if not (isinstance(pt, dict) and pt.get("bbox") is not None and pt.get("visible", True)):
                continue
            if abs(int(pt.get("frame", -10 ** 9)) - frame) > tol:
                continue
            ub = pt["bbox"]
            if (ub[2] - ub[0]) * (ub[3] - ub[1]) > 0.6 * frame_area:
                continue
            if _covered(b, ub) >= 0.2:                       # metric: 0.25 within two frames
                return False
    return True


def _finish(track: Dict[str, Any]) -> None:
    """Recompute the derived fields after a trajectory edit."""
    vis = [int(pt["frame"]) for pt in track.get("trajectory") or [] if pt.get("visible", True)]
    occ = [int(pt["frame"]) for pt in track.get("trajectory") or [] if not pt.get("visible", True)]
    track["frames_visible"] = sorted(vis)
    track["frames_occluded"] = sorted(occ)
    track["first_seen"] = min(vis) if vis else 0
    track["last_seen"] = max(vis) if vis else 0


def _move(pt: Dict[str, Any], dx: float, dy: float) -> Dict[str, Any]:
    b = pt["bbox"]
    p2 = dict(pt)
    p2["bbox"] = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
    if pt.get("center"):
        p2["center"] = [pt["center"][0] + dx, pt["center"][1] + dy]
    return p2


def _key_stride(tracker: Dict[str, Any], interval: int) -> Tuple[str, int]:
    native = int(tracker.get("num_frames") or 0) or None
    return cache_keys.detect_convention(tracker, interval, native)


def _window_start_key(cache_dir: Path, tracker: Dict[str, Any], interval: int) -> int:
    """The scored window's first frame in the tracker's own key space."""
    align = {}
    if (cache_dir / "alignment.json").exists():
        align = _load(cache_dir / "alignment.json")
    start_native = max(int(align.get("pnr_frame_relative") or 0), int(align.get("gen_start") or 0))
    conv, scale = _key_stride(tracker, interval)
    if conv == cache_keys.CONVENTION_SCALED:
        return start_native * scale
    if conv == cache_keys.CONVENTION_POSITIONAL:
        return int(math.ceil(start_native / scale))
    return start_native


def _tol_keys(tracker: Dict[str, Any], interval: int, native_frames: int = 2) -> int:
    """``native_frames`` of tolerance expressed in the cache's key space (at least one key)."""
    conv, scale = _key_stride(tracker, interval)
    if conv == cache_keys.CONVENTION_SCALED:
        return max(1, native_frames * scale)
    if conv == cache_keys.CONVENTION_POSITIONAL:
        return max(1, int(math.ceil(native_frames / scale)))
    return max(1, native_frames)


def _window_end_key(tracker: Dict[str, Any], interval: int) -> Optional[int]:
    """The last native frame + 1 in the tracker's key space (the window runs to the clip's end)."""
    n = int(tracker.get("num_frames") or 0)
    if not n:
        return None
    conv, scale = _key_stride(tracker, interval)
    if conv == cache_keys.CONVENTION_SCALED:
        return n * scale
    if conv == cache_keys.CONVENTION_POSITIONAL:
        return int(math.ceil(n / scale))
    return n


def _largest(tracks: Dict[str, Any], start_key: int, w: float, h: float, k: int,
             need_interior: bool = True) -> List[str]:
    """The K tracks with the most (interior) area × length inside the window (K is raised to a
    quarter of the eligible tracks so the floor moves a crowded scene, not three of 45 objects).
    Only the entry / exit edits need interior tracks — a border-touching object can still be
    jittered, recoloured or teleported."""
    scored = []
    for tid, t in tracks.items():
        if is_background(str(t.get("label") or tid)):
            continue                                         # scenery is never the edited object
        pts = [pt for pt in _visible(t) if int(pt["frame"]) >= start_key]
        if len(pts) < 6:
            continue
        area = sum((pt["bbox"][2] - pt["bbox"][0]) * (pt["bbox"][3] - pt["bbox"][1]) for pt in pts) / len(pts)
        interior = sum(1 for pt in pts if _interior(pt["bbox"], w, h)) / len(pts)
        if (need_interior and interior < 0.3) or area < 0.001 * w * h:
            continue
        scored.append((area * len(pts) * (interior if need_interior else 1.0), tid))
    k = max(k, int(math.ceil(0.25 * len(scored))))
    return [tid for _, tid in sorted(scored, reverse=True)[:k]]


# --------------------------------------------------------------------------
# the edits (each returns the edited data or None when nothing could be edited)
# --------------------------------------------------------------------------


def edit_entry(data: Dict[str, Any], meta: Dict[str, Any], start_key: int, k: int, tol: int = 2,
               warm_keys: int = 0) -> Optional[Dict[str, Any]]:
    tracks = data.get("tracks") or {}
    w, h = _frame_size(meta, tracks)
    out = json.loads(json.dumps(data))
    added = 0
    for tid in _largest(tracks, start_key, w, h, k):
        pts = [pt for pt in _visible(tracks[tid]) if int(pt["frame"]) >= start_key]
        # first point past the warm-up, but no later than 40 % in so the ghost keeps >= 3 points
        after_warm = [i for i, pt in enumerate(pts) if int(pt["frame"]) > start_key + warm_keys]
        if not after_warm:
            continue
        cut = min(after_warm[0], max(0, int(len(pts) * 0.4)))
        cut = max(cut, after_warm[0])
        ghost_pts = pts[cut:]
        if len(ghost_pts) < 3:
            continue
        b0 = ghost_pts[0]["bbox"]
        bw, bh = b0[2] - b0[0], b0[3] - b0[1]
        placed = None
        for dx, dy in ((-0.3 * w, 0), (0.3 * w, 0), (0, -0.3 * h), (0, 0.3 * h), (-0.2 * w, -0.2 * h), (0.2 * w, 0.2 * h)):
            nb = [b0[0] + dx, b0[1] + dy, b0[2] + dx, b0[3] + dy]
            # keep the whole displaced trajectory inside the interior margin
            if not _interior(nb, w, h) or bw > 0.7 * w or bh > 0.7 * h:
                continue
            if _unoccluded(nb, int(ghost_pts[0]["frame"]), tracks, tid, tol, w * h):
                placed = (dx, dy)
                break
        if placed is None:
            continue
        dx, dy = placed
        ghost = {"label": tracks[tid].get("label", tid), "trajectory": []}
        for pt in ghost_pts:
            p2 = _move(pt, dx, dy)
            b = p2["bbox"]
            b[0], b[2] = max(0.0, b[0]), min(w, b[2])
            b[1], b[3] = max(0.0, b[1]), min(h, b[3])
            ghost["trajectory"].append(p2)
        _finish(ghost)
        out["tracks"][f"{tid}_ghost"] = ghost
        added += 1
    return out if added else None


def edit_exit(data: Dict[str, Any], meta: Dict[str, Any], start_key: int, k: int, tol: int = 2,
              end_key: Optional[int] = None, cool_keys: int = 0) -> Optional[Dict[str, Any]]:
    tracks = data.get("tracks") or {}
    w, h = _frame_size(meta, tracks)
    out = json.loads(json.dumps(data))
    cut_any = 0
    for tid in _largest(tracks, start_key, w, h, k):
        vis = _visible(tracks[tid])
        inwin = [i for i, pt in enumerate(vis) if int(pt["frame"]) >= start_key]
        if len(inwin) < 4:
            continue
        last_ok = (end_key - cool_keys) if end_key is not None else None
        chosen = None
        for frac in (0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.65, 0.7):
            i = inwin[min(len(inwin) - 1, int(len(inwin) * frac))]
            f = int(vis[i]["frame"])
            if i == inwin[0] or (last_ok is not None and f >= last_ok):
                continue                                     # a cut at the window end is not an exit
            b = vis[i]["bbox"]
            if _interior(b, w, h) and _unoccluded(b, f, tracks, tid, tol, w * h):
                chosen = f
                break
        if chosen is None:
            continue
        t2 = out["tracks"][tid]
        t2["trajectory"] = [pt for pt in t2.get("trajectory") or [] if int(pt.get("frame", 10 ** 9)) <= chosen]
        _finish(t2)
        cut_any += 1
    return out if cut_any else None


def edit_shape(data: Dict[str, Any], meta: Dict[str, Any], start_key: int, k: int) -> Optional[Dict[str, Any]]:
    tracks = data.get("tracks") or {}
    w, h = _frame_size(meta, tracks)
    out = json.loads(json.dumps(data))
    edited = 0
    for tid in _largest(tracks, start_key, w, h, k, need_interior=False):
        t2 = out["tracks"][tid]
        pts = [pt for pt in t2.get("trajectory") or [] if pt.get("visible", True) and pt.get("bbox") is not None
               and int(pt.get("frame", -1)) >= start_key]
        for j, pt in enumerate(pts[int(len(pts) * 0.3):]):
            if j % 2:
                b = pt["bbox"]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                bw, bh = (b[2] - b[0]) * 2.0, (b[3] - b[1]) * 0.5
                pt["bbox"] = [max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(w, cx + bw / 2), min(h, cy + bh / 2)]
                if isinstance(pt.get("mask_area_px"), (int, float)):
                    pt["mask_area_px"] = int(pt["mask_area_px"] * 1.8)
                edited += 1
    return out if edited else None


def edit_teleport(data: Dict[str, Any], meta: Dict[str, Any], start_key: int, k: int) -> Optional[Dict[str, Any]]:
    tracks = data.get("tracks") or {}
    w, h = _frame_size(meta, tracks)
    out = json.loads(json.dumps(data))
    edited = 0
    for tid in _largest(tracks, start_key, w, h, k, need_interior=False):
        t2 = out["tracks"][tid]
        pts = [pt for pt in t2.get("trajectory") or [] if pt.get("visible", True) and pt.get("bbox") is not None
               and int(pt.get("frame", -1)) >= start_key]
        sign = 1.0
        for j, pt in enumerate(pts[int(len(pts) * 0.3):]):
            if j % 3 == 1:
                b = pt["bbox"]
                diag = math.hypot(b[2] - b[0], b[3] - b[1])
                dx = sign * 2.0 * diag
                if b[0] + dx < 0 or b[2] + dx > w:
                    dx = -dx
                moved = _move(pt, dx, 0.0)
                pt.update(moved)
                sign = -sign
                edited += 1
    return out if edited else None


def edit_colour(app: Dict[str, Any], tracker: Dict[str, Any], meta: Dict[str, Any], start_key: int, k: int,
                key_to_native) -> Optional[Dict[str, Any]]:
    tracks = tracker.get("tracks") or {}
    w, h = _frame_size(meta, tracks)
    out = json.loads(json.dumps(app))
    rows = out.get("tracks") or {}
    start_native = key_to_native(start_key)
    edited = 0
    for tid in _largest(tracks, start_key, w, h, k, need_interior=False):
        r = rows.get(tid)
        if not isinstance(r, dict):
            continue
        frames = r.get("frames") or []
        idx = [i for i, f in enumerate(frames) if int(f) >= start_native]
        bins = int(out.get("hue_bins") or 8)
        for j, i in enumerate(idx[int(len(idx) * 0.3):]):
            if j % 2:
                lab = r["lab_mean"][i]
                r["lab_mean"][i] = [lab[0], lab[1] + 25.0, lab[2] - 25.0]
                hh = r["hue_hist"][i]
                if sum(hh) > 0:
                    r["hue_hist"][i] = hh[bins // 2:] + hh[:bins // 2]
                edited += 1
    return out if edited else None


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def build_floor_dir(ceiling_dir: Path, role: str, out_dir: Path, k: int = 3, force: bool = False) -> str:
    """One floor directory from one ceiling directory. Returns a status word."""
    tr_path = ceiling_dir / "object_tracker.json"
    if not tr_path.exists():
        return "no_tracker"
    if out_dir.exists() and not force and all((out_dir / n).exists() for n in EDITED[role]):
        return "cached"
    payload = _load(tr_path)
    data, meta = payload.get("data") or {}, payload.get("metadata") or {}
    interval = int(meta.get("frame_interval", 1) or 1)
    start_key = _window_start_key(ceiling_dir, data, interval)
    conv, scale = _key_stride(data, interval)

    if role == "floor_pp_colour":
        app_path = ceiling_dir / "instance_appearance.json"
        if not app_path.exists():
            return "no_appearance"
        app_payload = _load(app_path)

        def key_to_native(x: int) -> int:
            if conv == cache_keys.CONVENTION_SCALED:
                return x // scale
            if conv == cache_keys.CONVENTION_POSITIONAL:
                return x * scale
            return x
        edited = edit_colour(app_payload.get("data") or {}, data, meta, start_key, k, key_to_native)
        if edited is None:
            return "nothing_to_edit"
        out_payload = dict(app_payload)
        out_payload["data"] = edited
        out_payload["metadata"] = {**(app_payload.get("metadata") or {}), "floor_role": role, "corruption": "hue_shift"}
        edited_name = "instance_appearance.json"
    else:
        if role in ("floor_pp_entry", "floor_pp_exit"):
            fps = float(meta.get("fps") or 24.0)
            guard = _tol_keys(data, interval, int(round(_WARM_S * fps)) + 2)
            tol = _tol_keys(data, interval, 2)
            if role == "floor_pp_entry":
                edited = edit_entry(data, meta, start_key, k, tol=tol, warm_keys=guard)
            else:
                edited = edit_exit(data, meta, start_key, k, tol=tol, end_key=_window_end_key(data, interval),
                                   cool_keys=guard)
        else:
            fn = {"floor_pp_shape": edit_shape, "floor_pp_teleport": edit_teleport}[role]
            edited = fn(data, meta, start_key, k)
        if edited is None:
            return "nothing_to_edit"
        out_payload = dict(payload)
        out_payload["data"] = edited
        out_payload["metadata"] = {**meta, "floor_role": role,
                                   "corruption": {"floor_pp_entry": "unexplained_entry", "floor_pp_exit": "unexplained_exit",
                                                  "floor_pp_shape": "shape_jitter", "floor_pp_teleport": "track_teleport"}[role]}
        edited_name = "object_tracker.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in ceiling_dir.iterdir():
        if item.name == edited_name:
            continue
        _link(item.resolve(), out_dir / item.name)
    if (out_dir / edited_name).is_symlink() or (out_dir / edited_name).exists():
        (out_dir / edited_name).unlink()
    _dump(out_dir / edited_name, out_payload)
    return "written"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration-cache", type=Path, required=True, help="root with a ceiling/ directory of cache dirs")
    ap.add_argument("--calibration-videos", type=Path, default=None, help="root with ceiling/<stem>.mp4")
    ap.add_argument("--roles", nargs="*", default=list(ROLES))
    ap.add_argument("--k", type=int, default=3, help="tracks edited per floor")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ceiling_root = args.calibration_cache / "ceiling"
    if not ceiling_root.is_dir():
        logger.error("no ceiling directory under %s", args.calibration_cache)
        return 2
    tally: Dict[str, int] = {}
    for cdir in sorted(p for p in ceiling_root.iterdir() if p.is_dir()):
        for role in args.roles:
            status = build_floor_dir(cdir, role, args.calibration_cache / role / cdir.name, k=args.k, force=args.force)
            tally[f"{role}:{status}"] = tally.get(f"{role}:{status}", 0) + 1
            logger.info("%s %s: %s", role, cdir.name, status)
    if args.calibration_videos and (args.calibration_videos / "ceiling").is_dir():
        for v in sorted((args.calibration_videos / "ceiling").glob("*.mp4")):
            for role in args.roles:
                (args.calibration_videos / role).mkdir(parents=True, exist_ok=True)
                _link(v.resolve(), args.calibration_videos / role / v.name)
    logger.info("done: %s", json.dumps(tally, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
