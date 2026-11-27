"""
How many frames of each video actually DECODE? (setup/AGENTIC_EVALUATION.md §9a, fifteenth review)

Found while inspecting the ++ loop's evidence grids: on OOPS 6369 the container reports 115 frames
and the segment metadata and every cache say 115, but OpenCV decodes only **74** (3.04 s at
23.98 fps). The clip's caches therefore describe frames that cannot be read, the PNR sits at 81 %
of the real clip instead of 52 %, and the "future" the evaluator scores is largely non-existent.
OOPS 2447 decodes 88 of 152. Both are variable-frame-rate segments cut by the dataset builder.

This script decodes every video sequentially (never seeking — seeks past a VFR file's real end
silently fail) and compares the count with:

* ``<frames-root>/<stem>/metadata.json``  -> ``total_frames`` / ``fps`` / ``pnr_frame_relative``
* ``<cache-root>/<video-id>/object_detector.json`` -> ``data.num_frames`` (after key repair)

and reports, per video and in aggregate: the decodable count, the shortfall, whether the PNR is
beyond the decodable end (the segment cannot be scored at all), and whether the caches overstate
the clip. Output is a JSON report plus a printed summary; nothing is modified.

    python scripts/audit_decodable_frames.py \\
        --videos-root ~/DATASETS/VideoWorldOOD/segments/oops \\
        --frames-root ~/DATASETS/VideoWorldOOD/frames/oops \\
        --cache-root  ~/OUTPUTS/VideoWorldOOD/VideoWorldOODCache/oops \\
        --output      ~/tmp/agentic5/audit_oops.json --workers 8
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("audit_decodable_frames")

TRUNCATION_TOLERANCE = 0.99          # decoded / claimed below this counts as truncated


def decode_count(video: Path, limit: int = 100_000) -> Dict[str, Any]:
    """Sequential grab count, container metadata and the last readable timestamp."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"decoded": 0, "error": "unopenable"}
    n, last_ms = 0, 0.0
    try:
        while n < limit and cap.grab():
            last_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or last_ms
            n += 1
        container = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return {"decoded": n, "container_frames": container, "fps": round(fps, 3),
            "last_ms": round(last_ms, 1), "width": w, "height": h,
            "decoded_s": round(n / fps, 3) if fps > 0 else None}


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def _cache_dir(cache_root: Optional[Path], stem: str) -> Optional[Path]:
    """The cache directory of a segment: ``<stem>_<hash>[_original]``."""
    if cache_root is None or not cache_root.is_dir():
        return None
    hits = sorted(p for p in cache_root.iterdir() if p.is_dir() and p.name.startswith(stem + "_"))
    return hits[0] if hits else None


def audit_one(args: Dict[str, Any]) -> Dict[str, Any]:
    video = Path(args["video"])
    stem = video.stem
    out: Dict[str, Any] = {"stem": stem, "video": str(video)}
    out.update(decode_count(video))
    meta = _load_json(Path(args["frames_root"]) / stem / "metadata.json") if args.get("frames_root") else {}
    if meta:
        out["meta_total_frames"] = meta.get("total_frames")
        out["meta_fps"] = meta.get("fps")
        out["pnr_frame_relative"] = meta.get("pnr_frame_relative")
    cdir = _cache_dir(Path(args["cache_root"]) if args.get("cache_root") else None, stem)
    if cdir is not None:
        det = _load_json(cdir / "object_detector.json")
        out["cache_dir"] = cdir.name
        out["cache_num_frames"] = ((det.get("data") or {}).get("num_frames"))
        out["cache_frame_interval"] = ((det.get("metadata") or {}).get("frame_interval"))
    claimed = out.get("meta_total_frames") or out.get("cache_num_frames") or out.get("container_frames") or 0
    decoded = int(out.get("decoded") or 0)
    out["claimed_frames"] = claimed
    out["shortfall"] = int(claimed) - decoded if claimed else 0
    out["decoded_ratio"] = round(decoded / claimed, 4) if claimed else None
    out["truncated"] = bool(claimed and decoded < TRUNCATION_TOLERANCE * claimed)
    pnr = out.get("pnr_frame_relative")
    out["pnr_beyond_decodable"] = bool(isinstance(pnr, (int, float)) and decoded and int(pnr) >= decoded)
    if isinstance(pnr, (int, float)) and decoded:
        out["pnr_position_real"] = round(float(pnr) / decoded, 3)
    return out


def summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    trunc = [r for r in rows if r.get("truncated")]
    unread = [r for r in rows if not r.get("decoded")]
    pnr_bad = [r for r in rows if r.get("pnr_beyond_decodable")]
    ratios = sorted(r["decoded_ratio"] for r in rows if r.get("decoded_ratio") is not None)
    buckets: Dict[str, int] = {}
    for r in ratios:
        key = "<50%" if r < 0.5 else "50-75%" if r < 0.75 else "75-90%" if r < 0.9 else "90-99%" if r < 0.99 else ">=99%"
        buckets[key] = buckets.get(key, 0) + 1
    return {
        "videos": len(rows), "truncated": len(trunc), "unreadable": len(unread),
        "pnr_beyond_decodable": len(pnr_bad),
        "median_decoded_ratio": ratios[len(ratios) // 2] if ratios else None,
        "ratio_buckets": buckets,
        "lost_frames_total": sum(max(0, int(r.get("shortfall") or 0)) for r in trunc),
        "worst": [{k: r.get(k) for k in ("stem", "decoded", "claimed_frames", "decoded_ratio",
                                         "pnr_frame_relative", "pnr_position_real", "fps")}
                  for r in sorted(trunc, key=lambda x: x.get("decoded_ratio") or 0)[:20]],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos-root", type=Path, required=True, help="directory of segment mp4s (searched recursively)")
    ap.add_argument("--frames-root", type=Path, default=None, help="<root>/<stem>/metadata.json")
    ap.add_argument("--cache-root", type=Path, default=None, help="<root>/<stem>_<hash>/object_detector.json")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="audit only the first N videos (smoke test)")
    ap.add_argument("--video-ids", nargs="*", default=None, help="only these stems")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    videos = sorted(p for p in args.videos_root.rglob("*.mp4"))
    if args.video_ids:
        want = set(args.video_ids)
        videos = [v for v in videos if v.stem in want or any(v.stem.startswith(w) for w in want)]
    if args.limit:
        videos = videos[: args.limit]
    if not videos:
        logger.error("no videos under %s", args.videos_root)
        return 2
    logger.info("auditing %d videos with %d workers", len(videos), args.workers)
    payload = [{"video": str(v), "frames_root": str(args.frames_root) if args.frames_root else None,
                "cache_root": str(args.cache_root) if args.cache_root else None} for v in videos]
    rows: List[Dict[str, Any]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(audit_one, payload, chunksize=8), 1):
                rows.append(row)
                if i % 100 == 0:
                    logger.info("  %d/%d", i, len(videos))
    else:
        for i, item in enumerate(payload, 1):
            rows.append(audit_one(item))
            if i % 100 == 0:
                logger.info("  %d/%d", i, len(videos))
    summary = summarise(rows)
    report = {"root": str(args.videos_root), "summary": summary, "videos": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        logger.info("wrote %s", args.output)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
