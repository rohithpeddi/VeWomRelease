"""
Build the authoritative timeline of every video of a dataset (§5a.1, r4.0).

The evaluator addresses everything in frames, and until r4.0 it took the frame count from
``metadata.total_frames``, which the r3.21 audit showed overstates the real clip on 89 % of oops
and 99 % of captaincook segments.  Every cache inherits the same claim, so nothing downstream can
notice.  This script measures the length ONCE per dataset and writes a record the evaluator reads
instead:

    python scripts/build_timeline_records.py \\
        --videos-root ~/DATASETS/VideoWorldOOD/segments/oops \\
        --frames-root ~/DATASETS/VideoWorldOOD/frames/oops \\
        --cache-root  ~/OUTPUTS/VideoWorldOOD/VideoWorldOODCache/oops \\
        --output      ~/OUTPUTS/VideoWorldOOD/timelines/oops.json --workers 8

    python -m evaluation.run_agentic_scoring ... --timelines ~/OUTPUTS/.../timelines/oops.json

Per video it records the sequentially decoded frame count (never seeking: a seek past a VFR
file's real end silently returns the last frame), the caches' own frame extent after the
``cache_keys`` repair, the metadata's claim, the PNR and the REAL post-PNR future — which is what
decides whether a segment can be scored at all (``timeline.min_future_s``).

The summary prints the distribution of real futures and the segments the gate would exclude, so
the sampling decision is made on numbers rather than on the five segments everyone has looked at.
Nothing is modified; decoding needs OpenCV, the cache part does not.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.scoring import timeline as tlm          # noqa: E402

logger = logging.getLogger("build_timeline_records")


def _decode(video: Path, limit: int = 200_000) -> Dict[str, Any]:
    """Sequential decode count and container metadata (the only measurement of the file itself)."""
    try:
        import cv2
    except ImportError:
        return {"decoded": None, "error": "opencv_missing"}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"decoded": 0, "error": "unopenable"}
    n, last_ms = 0, 0.0
    try:
        while n < limit and cap.grab():
            last_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or last_ms
            n += 1
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        container = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return {"decoded": n, "container_frames": container, "fps": round(fps, 3), "last_ms": round(last_ms, 1)}


def _cache_dir(cache_root: Optional[Path], stem: str) -> Optional[Path]:
    if cache_root is None or not Path(cache_root).is_dir():
        return None
    hits = sorted(p for p in Path(cache_root).iterdir()
                  if p.is_dir() and (p.name == stem or p.name.startswith(stem + "_")))
    return hits[0] if hits else None


def _one(job: Dict[str, Any]) -> Dict[str, Any]:
    stem = str(job["stem"])
    video = Path(job["video"]) if job.get("video") else None
    meta: Dict[str, Any] = {}
    if job.get("frames_root"):
        p = Path(job["frames_root"]) / stem / "metadata.json"
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    meta = json.load(f) or {}
            except (OSError, json.JSONDecodeError):
                meta = {}
    dec: Dict[str, Any] = {}
    if video is not None and video.exists() and not job.get("no_decode"):
        dec = _decode(video)
    cdir = _cache_dir(Path(job["cache_root"]) if job.get("cache_root") else None, stem)
    tl = tlm.build_timeline(cdir, video_id=stem, kind="original", seg_meta=meta,
                            fps=float(meta.get("fps") or dec.get("fps") or 0.0) or None,
                            decoded=dec.get("decoded"),
                            pnr_frame=(int(meta["pnr_frame_relative"])
                                       if isinstance(meta.get("pnr_frame_relative"), (int, float)) else None),
                            tools=tuple(job.get("tools") or tlm.EXTENT_TOOLS))
    row = tl.to_dict()
    row.update({"stem": stem, "video": str(video) if video else None,
                "cache_dir": cdir.name if cdir else None, "decode_error": dec.get("error", "")})
    return row


def summarise(rows: Sequence[Dict[str, Any]], min_future_s: float) -> Dict[str, Any]:
    futures = sorted(float(r.get("future_s") or 0.0) for r in rows)
    ratios = sorted(float(r["n_frames"]) / float(r["claimed_frames"])
                    for r in rows if r.get("claimed_frames") and r.get("n_frames"))
    short = [r["stem"] for r in rows if float(r.get("future_s") or 0.0) < min_future_s]
    untrusted = [r["stem"] for r in rows if not r.get("trusted")]
    buckets: Dict[str, int] = {}
    for f in futures:
        key = "<0.5s" if f < 0.5 else "0.5-1s" if f < 1 else "1-2s" if f < 2 else "2-5s" if f < 5 else ">=5s"
        buckets[key] = buckets.get(key, 0) + 1
    return {"videos": len(rows),
            "median_future_s": futures[len(futures) // 2] if futures else None,
            "future_buckets": buckets,
            "median_real_over_claimed": ratios[len(ratios) // 2] if ratios else None,
            "truncated": sum(1 for r in rows if r.get("truncated")),
            "pnr_beyond_end": sum(1 for r in rows if r.get("pnr_beyond_end")),
            "untrusted": len(untrusted), "untrusted_examples": untrusted[:10],
            "below_min_future_s": {"threshold": min_future_s, "n": len(short), "examples": short[:10]},
            "sources": {s: sum(1 for r in rows if r.get("source") == s)
                        for s in (tlm.SOURCE_DECODED, tlm.SOURCE_CACHE, tlm.SOURCE_CLAIMED, tlm.SOURCE_UNKNOWN)}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos-root", type=Path, default=None, help="segment mp4s (searched recursively)")
    ap.add_argument("--frames-root", type=Path, default=None, help="<root>/<stem>/metadata.json")
    ap.add_argument("--cache-root", type=Path, default=None, help="<root>/<stem>_<hash>/*.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--video-ids", nargs="*", default=None)
    ap.add_argument("--no-decode", action="store_true",
                    help="skip decoding: the record then rests on cache evidence and says so")
    ap.add_argument("--min-future-s", type=float, default=None,
                    help="threshold for the summary's exclusion count (default: agentic_v4.yaml)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.min_future_s is None:
        from evaluation.agentic.manifests import load_manifests

        args.min_future_s = float(load_manifests().timeline_cfg().get("min_future_s", 1.0))

    stems: Dict[str, Optional[Path]] = {}
    if args.videos_root and Path(args.videos_root).exists():
        for v in sorted(Path(args.videos_root).rglob("*.mp4")):
            stems.setdefault(v.stem, v)
    if args.cache_root and Path(args.cache_root).exists():
        from evaluation.scoring import cache_io

        for vid in cache_io.discover_videos(Path(args.cache_root)):
            stems.setdefault(cache_io.stem_of(vid), None)
    if args.video_ids:
        want = set(args.video_ids)
        stems = {s: v for s, v in stems.items() if s in want or any(s.startswith(w) for w in want)}
    if args.limit:
        stems = dict(list(sorted(stems.items()))[: args.limit])
    if not stems:
        logger.error("no videos or caches found: pass --videos-root and/or --cache-root")
        return 2

    jobs = [{"stem": s, "video": str(v) if v else None,
             "frames_root": str(args.frames_root) if args.frames_root else None,
             "cache_root": str(args.cache_root) if args.cache_root else None,
             "no_decode": bool(args.no_decode)} for s, v in sorted(stems.items())]
    logger.info("building %d timelines with %d workers (decode=%s)", len(jobs), args.workers, not args.no_decode)
    rows: List[Dict[str, Any]] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, row in enumerate(pool.map(_one, jobs, chunksize=4), 1):
                rows.append(row)
                if i % 100 == 0:
                    logger.info("  %d/%d", i, len(jobs))
    else:
        for i, job in enumerate(jobs, 1):
            rows.append(_one(job))
            if i % 100 == 0:
                logger.info("  %d/%d", i, len(jobs))

    summary = summarise(rows, float(args.min_future_s))
    payload = {"version": tlm.TIMELINE_VERSION, "summary": summary,
               "timelines": {r["stem"]: r for r in rows}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    logger.info("wrote %s", args.output)
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
