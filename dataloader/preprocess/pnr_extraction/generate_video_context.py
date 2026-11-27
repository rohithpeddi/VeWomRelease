#!/usr/bin/env python3
"""
Generate the 'video-context' dataset.

For each entry in paths.SAMPLED_FILE, locate the corresponding segmented PNR
clip and trim it from the segment start (pnr_start) to the point-of-no-return
frame (pnr_frame_ts). The step processed per entry is given by the
`sampled_step_index` field on the record (defaults to 0). One context clip
is produced per sampled entry -- not per video, so a multi-step video may
contribute multiple clips (currently only captaincook).

Input  : paths.SEG_VIDEOS_ROOT / <CaptainCook|OOPS> /
             <video_id>_seg<N>_<pnr_start>_<pnr_end>.mp4
             (decimals written with 'p', e.g. "464p605" = 464.605s)

Output : paths.CONTEXT_VIDEOS_ROOT / <CaptainCook|OOPS> /
             <video_id>_seg<N>_<pnr_start>_<pnr_frame_ts>.mp4
         + paths.MANIFEST_FILE with per-file trim metadata.

Trim length = pnr_frame_ts - pnr_start  (the 'context' metric).

Trimming uses the ffmpeg binary bundled with the `imageio_ffmpeg` package
(no system ffmpeg required). Re-encoded with libx264 veryfast / crf 20 so
the cut is frame-accurate.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imageio_ffmpeg
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import (  # noqa: E402
    CONTEXT_VIDEOS_ROOT,
    DATASET_FOLDERS,
    MANIFEST_FILE,
    SAMPLED_FILE,
    SEG_VIDEOS_ROOT,
)

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# filename pattern: <video_id>_seg<N>_<start>_<end>.mp4 with 'p' decimal separator
FILE_RE = re.compile(
    r"^(?P<video_id>.+)_seg(?P<seg>\d+)_(?P<start>[\d]+p?[\d]*)_(?P<end>[\d]+p?[\d]*)\.mp4$"
)


# --------------------------------------------------------------------------- #
def to_p(value: float) -> str:
    """Format like the input files: 464.605 -> '464p605' (always 3 decimals)."""
    return f"{value:.3f}".replace(".", "p")


def index_segment_files(folder: Path) -> dict:
    """{(video_id, seg_index): Path} for every <id>_seg<N>_*_*.mp4 in folder."""
    out = {}
    if not folder.is_dir():
        return out
    for p in folder.iterdir():
        m = FILE_RE.match(p.name)
        if m:
            out[(m["video_id"], int(m["seg"]))] = p
    return out


def trim_one(src: Path, dst: Path, dur: float) -> tuple[bool, str]:
    """Trim src from t=0 to t=dur seconds into dst (re-encode for accuracy)."""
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


# --------------------------------------------------------------------------- #
def plan_jobs(sampled: dict) -> list:
    """
    Join sampled entries with their on-disk segment files. Each entry
    declares which PNR step to use via `sampled_step_index` (default 0).
    One job per entry, so the job count matches the sampled count.
    """
    jobs = []
    for ds_key, folder_name in DATASET_FOLDERS.items():
        src_folder = SEG_VIDEOS_ROOT / folder_name
        dst_folder = CONTEXT_VIDEOS_ROOT / folder_name
        on_disk = index_segment_files(src_folder)

        for rec in sampled.get(ds_key, []):
            vid = rec.get("video_id")
            seg_idx = int(rec.get("sampled_step_index", 0))
            steps = rec.get("pnr_annotations", []) or []

            job = {
                "dataset": ds_key,
                "video_id": vid,
                "seg_index": seg_idx,
                "pnr_start": None,
                "pnr_end": None,
                "pnr_frame_ts": None,
                "context_duration": None,
                "src": None,
                "dst": None,
                "status": None,
                "message": "",
            }

            if seg_idx >= len(steps):
                job["status"] = "skip_step_out_of_range"
                jobs.append(job)
                continue

            step = steps[seg_idx]
            ps = step.get("pnr_start")
            ts = step.get("pnr_frame_ts")
            pe = step.get("pnr_end")
            job["pnr_start"]    = ps
            job["pnr_end"]      = pe
            job["pnr_frame_ts"] = ts

            if ps is None or ts is None:
                job["status"] = "skip_missing_fields"
                jobs.append(job)
                continue

            dur = ts - ps
            job["context_duration"] = dur
            if dur <= 0:
                job["status"] = "skip_non_positive_context"
                jobs.append(job)
                continue

            src = on_disk.get((vid, seg_idx))
            if src is None:
                job["status"] = "skip_no_source_file"
                jobs.append(job)
                continue

            dst_name = f"{vid}_seg{seg_idx}_{to_p(ps)}_{to_p(ts)}.mp4"
            job["src"] = str(src)
            job["dst"] = str(dst_folder / dst_name)
            jobs.append(job)

    return jobs


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6,
                    help="Parallel ffmpeg workers (default 6).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process only the first N jobs (0 = all). For dry-run.")
    ap.add_argument("--list-only", action="store_true",
                    help="Build job plan and print summary, but don't trim.")
    args = ap.parse_args()

    if not SAMPLED_FILE.is_file():
        sys.exit(f"ERROR: sampled file not found: {SAMPLED_FILE}\n"
                 f"Run sample_pnr_videos.py first.")

    sampled = json.loads(SAMPLED_FILE.read_text(encoding="utf-8"))
    jobs = plan_jobs(sampled)

    by_status = {}
    for j in jobs:
        key = j["status"] or "to_trim"
        by_status[key] = by_status.get(key, 0) + 1

    n_cc = sum(1 for j in jobs if j["dataset"] == "captaincook")
    n_oops = sum(1 for j in jobs if j["dataset"] == "oops")

    print("=" * 64)
    print("  Video-context generation plan")
    print("=" * 64)
    print(f"  Sampled videos        : "
          f"captaincook={len(sampled.get('captaincook', []))}, "
          f"oops={len(sampled.get('oops', []))}")
    print(f"  Jobs (sampled units)  : "
          f"captaincook={n_cc}, oops={n_oops}, total={len(jobs)}")
    for status, n in sorted(by_status.items()):
        print(f"    {status:<30}: {n}")
    print(f"  ffmpeg                : {FFMPEG}")
    print(f"  Output root           : {CONTEXT_VIDEOS_ROOT}")
    print()

    if args.list_only:
        return

    to_run = [j for j in jobs if j["status"] is None]
    if args.limit and args.limit > 0:
        to_run = to_run[: args.limit]
        print(f"  --limit={args.limit}  -> processing first {len(to_run)} jobs only")

    if not to_run:
        print("Nothing to trim.")
        return

    print(f"\nTrimming {len(to_run)} clips with {args.workers} workers ...")
    with ThreadPoolExecutor(max_workers=args.workers) as ex, \
         tqdm(total=len(to_run), unit="clip") as pbar:
        fut_to_job = {
            ex.submit(trim_one, Path(j["src"]), Path(j["dst"]),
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
            pbar.update(1)

    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(
        json.dumps({"jobs": jobs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    final = {}
    for j in jobs:
        key = j["status"] or "not_processed"
        final[key] = final.get(key, 0) + 1
    print("\n--- result ---")
    for status, n in sorted(final.items()):
        print(f"  {status:<30}: {n}")
    print(f"  manifest: {MANIFEST_FILE}")


if __name__ == "__main__":
    main()
