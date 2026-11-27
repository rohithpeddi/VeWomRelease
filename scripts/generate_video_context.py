#!/usr/bin/env python3
"""
Generate VideoContext clips for the anticipation pipeline.

For each segment video under ``segments_root``, trim from video start to the
PNR timestamp (``pnr_frame_ts``) to produce a pre-PNR context clip.  These
clips are the standard input for the Early Detection and Anticipation pipelines.

Output clips are written to ``context_root/{dataset}/`` with naming::

    {video_id}_seg{N}.mp4

Usage::

    python scripts/generate_video_context.py \\
        --config configs/anticipation/config_pragya.yaml \\
        --datasets oops,captaincook --workers 6

    # Dry-run — show the job plan without trimming
    python scripts/generate_video_context.py \\
        --config configs/anticipation/config_pragya.yaml --list-only
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
)
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"  # fall back to system ffmpeg

# Segment filename: {video_id}_seg{N}_{start}_{end}.mp4
_SEG_RE = re.compile(
    r"^(?P<vid>.+?)_seg(?P<seg>\d+)_(?P<start>[\d]+p?[\d]*)_(?P<end>[\d]+p?[\d]*)\.mp4$"
)


# ───────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────

def _index_segment_files(folder: Path) -> Dict[tuple, Path]:
    """{(video_id, seg_index): Path} for every segment file in *folder*."""
    out: Dict[tuple, Path] = {}
    if not folder.is_dir():
        return out
    for p in folder.iterdir():
        m = _SEG_RE.match(p.name)
        if m:
            out[(m["vid"], int(m["seg"]))] = p
    return out


def _trim_one(src: Path, dst: Path, dur: float) -> tuple:
    """Trim *src* from t=0 to t=dur into *dst* (re-encode for accuracy)."""
    if dst.exists() and dst.stat().st_size > 0:
        return True, "skip_exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-t", f"{dur:.4f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        return False, err[-1] if err else f"ffmpeg exit {proc.returncode}"
    return True, "ok"


# ───────────────────────────────────────────────────────────────────────
# Job planning
# ───────────────────────────────────────────────────────────────────────

def _plan_jobs(
    cfg: Any, datasets: List[str],
) -> List[Dict[str, Any]]:
    """Build trim jobs by joining segment files with PNR annotations."""
    jobs: List[Dict[str, Any]] = []

    for ds in datasets:
        # Load PNR annotations
        ann_path = cfg.pnr_annotations(ds)
        if not ann_path.exists():
            logger.warning("PNR annotations missing for %s: %s", ds, ann_path)
            continue
        with open(ann_path, "r", encoding="utf-8") as f:
            pnr_data = json.load(f)
        pnr_map = {d["video_id"]: d for d in pnr_data}

        # Index segment files on disk
        try:
            seg_root = cfg.segments_root(ds)
        except KeyError:
            # segments_root may not be configured; try context_root parent
            logger.warning("segments_root not configured for %s, skipping.", ds)
            continue
        on_disk = _index_segment_files(seg_root)
        if not on_disk:
            logger.warning("No segment files found in %s", seg_root)
            continue

        # Destination
        ctx_root = cfg.context_root(ds)

        for (vid, seg_idx), src_path in sorted(on_disk.items()):
            job: Dict[str, Any] = {
                "dataset": ds,
                "video_id": vid,
                "seg_index": seg_idx,
                "src": str(src_path),
                "dst": str(ctx_root / f"{vid}_seg{seg_idx}.mp4"),
                "pnr_frame_ts": None,
                "context_duration": None,
                "status": None,
                "message": "",
            }

            entry = pnr_map.get(vid)
            if not entry or not entry.get("pnr_annotations"):
                job["status"] = "skip_no_annotation"
                jobs.append(job)
                continue

            anns = entry["pnr_annotations"]
            if seg_idx >= len(anns):
                job["status"] = "skip_seg_out_of_range"
                jobs.append(job)
                continue

            step = anns[seg_idx]
            pnr_ts = step.get("pnr_frame_ts")
            pnr_start = step.get("pnr_start", 0.0) or 0.0
            job["pnr_frame_ts"] = pnr_ts

            if pnr_ts is None:
                job["status"] = "skip_no_pnr_ts"
                jobs.append(job)
                continue

            # Context duration = pnr_frame_ts - pnr_start (relative within segment)
            dur = pnr_ts - pnr_start
            job["context_duration"] = dur
            if dur <= 0:
                job["status"] = "skip_non_positive_duration"
                jobs.append(job)
                continue

            jobs.append(job)

    return jobs


# ───────────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate VideoContext clips (pre-PNR trimmed) for the anticipation pipeline."
    )
    ap.add_argument("--config", required=True, help="Path to anticipation config YAML.")
    ap.add_argument("--datasets", default=None,
                    help="Comma-separated datasets (override config).")
    ap.add_argument("--workers", type=int, default=6,
                    help="Parallel ffmpeg workers (default 6).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process only the first N jobs (0 = all).")
    ap.add_argument("--list-only", action="store_true",
                    help="Build job plan and print summary, but don't trim.")
    args = ap.parse_args()

    # Load config
    from configs import set_config_path
    set_config_path(args.config)
    from anticipation.config import AnticipationConfig
    cfg = AnticipationConfig.load()

    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    jobs = _plan_jobs(cfg, datasets)

    # Summarize
    by_status: Dict[str, int] = {}
    for j in jobs:
        key = j["status"] or "to_trim"
        by_status[key] = by_status.get(key, 0) + 1

    print("=" * 64)
    print("  VideoContext generation plan")
    print("=" * 64)
    for ds in datasets:
        n = sum(1 for j in jobs if j["dataset"] == ds)
        print(f"  {ds}: {n} jobs")
    for status, n in sorted(by_status.items()):
        print(f"    {status:<30}: {n}")
    print(f"  ffmpeg: {FFMPEG}")
    print()

    if args.list_only:
        return

    to_run = [j for j in jobs if j["status"] is None]
    if args.limit and args.limit > 0:
        to_run = to_run[:args.limit]
        print(f"  --limit={args.limit}  -> processing first {len(to_run)} jobs only")

    if not to_run:
        print("Nothing to trim.")
        return

    print(f"\nTrimming {len(to_run)} clips with {args.workers} workers ...")
    try:
        from tqdm import tqdm
        pbar = tqdm(total=len(to_run), unit="clip")
    except ImportError:
        pbar = None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_to_job = {
            ex.submit(_trim_one, Path(j["src"]), Path(j["dst"]),
                      j["context_duration"]): j
            for j in to_run
        }
        for fut in as_completed(fut_to_job):
            j = fut_to_job[fut]
            try:
                ok, msg = fut.result()
                j["status"] = msg if ok else "error"
                j["message"] = msg
            except Exception as e:
                j["status"] = "error"
                j["message"] = str(e)
            if pbar:
                pbar.update(1)
    if pbar:
        pbar.close()

    # Write manifest alongside the first dataset's context_root
    manifest_path = Path(to_run[0]["dst"]).parent.parent / "context_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"jobs": jobs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    final: Dict[str, int] = {}
    for j in jobs:
        key = j["status"] or "not_processed"
        final[key] = final.get(key, 0) + 1
    print("\n--- result ---")
    for status, n in sorted(final.items()):
        print(f"  {status:<30}: {n}")
    print(f"  manifest: {manifest_path}")


if __name__ == "__main__":
    main()
