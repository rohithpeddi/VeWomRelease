"""
Generic frame extraction for PNR-annotated video segments.

Reads a *_pnr.json annotation file and extracts every frame from each
PNR-annotated segment (start → end) of the source videos.

Usage:
    python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook
    python dataloader/preprocess/extract_pnr_frames.py --dataset holoassist --workers 4
    python dataloader/preprocess/extract_pnr_frames.py --dataset oops --dry-run
    python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --config configs/generation/generation_pragya.yaml
    python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --limit 5
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
_DATALOADER_ROOT = _SCRIPT_DIR.parent
_PROJECT_ROOT = _DATALOADER_ROOT.parent
sys.path.insert(0, str(_PROJECT_ROOT))


def _set_config_override(config_path: str) -> None:
    """Apply an explicit config override before any config access."""
    from configs import set_config_path
    set_config_path(config_path)


def _load_config() -> dict:
    """Load configuration via the centralized config loader."""
    from configs import load_base_config
    return load_base_config()


def _resolve_video_path(video_dir: str, orig_video_id: str) -> Path:
    """Resolve the full path to a source video file (legacy naming).

    Tries common extensions: .mp4, .avi, .mkv, .mov
    For oops, orig_video_id may already contain .mp4 extension.
    """
    video_dir = Path(video_dir)

    # If orig_video_id already has an extension, try it directly
    candidate = video_dir / orig_video_id
    if candidate.exists():
        return candidate

    # Try common video extensions
    for ext in [".mp4", ".avi", ".mkv", ".mov", ".MP4"]:
        candidate = video_dir / f"{orig_video_id}{ext}"
        if candidate.exists():
            return candidate

    return video_dir / f"{orig_video_id}.mp4"  # fallback


def _resolve_segment_video_path(
    video_dir: str,
    video_id: str,
    seg_idx: int,
    orig_video_id: str = "",
) -> Tuple[Path, float]:
    """Find a pre-cut segment video file and parse its clip start time.

    Segment files follow the naming convention::

        {video_id}_seg{N}_{start_ts}_{end_ts}.mp4

    where timestamps use ``p`` as decimal separator
    (e.g., ``464p605`` = 464.605).

    Falls back to legacy ``{orig_video_id}.mp4`` naming if no pre-cut
    segment file is found.

    Returns
    -------
    tuple of (Path, float)
        Path to the segment video and the clip start time parsed from the
        filename (``-1.0`` for full source videos / unparseable names).
    """
    video_dir = Path(video_dir)

    # 1. Try pre-cut segment pattern: {video_id}_seg{N}_{start}_{end}.mp4
    pattern = f"{video_id}_seg{seg_idx}_*.mp4"
    matches = sorted(video_dir.glob(pattern))

    if matches:
        video_path = matches[0]
        # Parse clip start time from filename
        stem = video_path.stem  # e.g. ood_captaincook_102_seg0_464p605_470p328
        parts = stem.rsplit("_", 2)  # [prefix, start_ts, end_ts]
        clip_start = -1.0
        if len(parts) >= 3:
            try:
                clip_start = float(parts[-2].replace("p", "."))
            except ValueError:
                pass
        return video_path, clip_start

    # 2. Fallback: legacy full source video by orig_video_id
    if orig_video_id:
        return _resolve_video_path(video_dir, orig_video_id), -1.0

    return video_dir / f"{video_id}.mp4", -1.0


def _extract_segment(
    video_path: Path,
    output_dir: Path,
    start_time: float,
    end_time: float,
    pnr_frame_abs: int,
    pnr_frame_ts: float,
    pnr_start: float,
    pnr_end: float,
    dry_run: bool = False,
    annotation_start_time: float = -1.0,
    annotation_end_time: float = -1.0,
    clip_start_time: float = -1.0,
) -> Dict:
    """Extract every frame from a single segment of a video.

    Parameters
    ----------
    video_path : Path
        Source video file.
    output_dir : Path
        Directory to save extracted frames.
    start_time : float
        Segment start time in seconds (0 for pre-cut segments).
    end_time : float
        Segment end time in seconds.  -1 means until end of video.
    pnr_frame_abs : int
        Absolute PNR frame index in the source video.
    pnr_frame_ts : float
        PNR timestamp in seconds (relative to start_time for pre-cut).
    pnr_start : float
        PNR window start (-1 if absent).
    pnr_end : float
        PNR window end (-1 if absent).
    dry_run : bool
        If True, only print what would be done without writing frames.
    annotation_start_time : float
        Original annotation start time in the full source video (-1 if N/A).
    annotation_end_time : float
        Original annotation end time in the full source video (-1 if N/A).
    clip_start_time : float
        Start time of the pre-cut clip in the original timeline (-1 if N/A).

    Returns
    -------
    dict
        Metadata about the extraction (fps, frame count, PNR index, etc.).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Cannot open video: {video_path}"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        return {"error": f"Invalid FPS for {video_path}"}

    # Compute frame range
    start_frame = int(start_time * fps)
    if end_time < 0:
        end_frame = total_video_frames - 1
    else:
        end_frame = int(end_time * fps)

    end_frame = min(end_frame, total_video_frames - 1)
    num_frames = end_frame - start_frame + 1

    # Compute PNR frame index relative to segment start
    pnr_frame_relative = int(pnr_frame_ts * fps) - start_frame
    pnr_frame_relative = max(0, min(pnr_frame_relative, num_frames - 1))

    metadata = {
        "video_path": str(video_path),
        "fps": fps,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "total_frames": num_frames,
        "pnr_frame_abs": pnr_frame_abs,
        "pnr_frame_ts": pnr_frame_ts,
        "pnr_frame_relative": pnr_frame_relative,
        "pnr_start": pnr_start,
        "pnr_end": pnr_end,
        "start_time": start_time,
        "end_time": end_time,
    }

    # Store original annotation times for downstream traceability
    if clip_start_time >= 0:
        metadata["clip_start_time"] = clip_start_time
        metadata["is_precut_segment"] = True
    if annotation_start_time >= 0:
        metadata["annotation_start_time"] = annotation_start_time
    if annotation_end_time >= 0:
        metadata["annotation_end_time"] = annotation_end_time

    if dry_run:
        cap.release()
        return metadata

    output_dir.mkdir(parents=True, exist_ok=True)

    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    extracted = 0
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = output_dir / f"frame_{i:06d}.jpg"
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        extracted += 1

    cap.release()

    metadata["extracted_frames"] = extracted

    # Save metadata
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def _build_segment_dir_name(
    video_id: str,
    seg_idx: int,
    pnr_start: float,
    pnr_end: float,
    ann_start: float = 0.0,
    ann_end: float = -1.0,
) -> str:
    """Build segment directory name matching the segment video filename.

    Mirrors :func:`build_segment_dir_name` in ``pnr_dataset.py`` but is
    standalone to avoid a torch dependency.

    Format: ``{video_id}_seg{N}_{start}_{end}`` with ``p`` as decimal sep.
    """
    if pnr_start >= 0 and pnr_end > 0:
        start_val, end_val = pnr_start, pnr_end
    elif ann_end > 0:
        start_val, end_val = ann_start, ann_end
    else:
        return f"{video_id}_seg{seg_idx}"

    start_str = f"{start_val:.3f}".replace(".", "p")
    end_str = f"{end_val:.3f}".replace(".", "p")
    return f"{video_id}_seg{seg_idx}_{start_str}_{end_str}"


def _process_video(args: Tuple) -> List[Dict]:
    """Process all PNR segments of a single video. Used by multiprocessing."""
    video_entry, video_dir, pnr_frames_root, dry_run = args

    video_id = video_entry["video_id"]
    orig_video_id = video_entry["orig_video_id"]
    pnr_annotations = video_entry.get("pnr_annotations", [])

    results = []

    for seg_idx, pnr in enumerate(pnr_annotations):
        annotation_start = float(pnr.get("start", 0))
        annotation_end = float(pnr.get("end", -1))
        pnr_frame_abs = int(pnr.get("pnr_frame", 0))
        pnr_frame_ts = float(pnr.get("pnr_frame_ts", 0))
        pnr_start = float(pnr.get("pnr_start", -1))
        pnr_end = float(pnr.get("pnr_end", -1))

        # Build output directory name matching segment video filename
        seg_dir_name = _build_segment_dir_name(
            video_id, seg_idx, pnr_start, pnr_end, annotation_start, annotation_end,
        )
        output_dir = Path(pnr_frames_root) / seg_dir_name

        # Skip if already extracted (idempotent)
        meta_file = output_dir / "metadata.json"
        if meta_file.exists() and not dry_run:
            results.append({"skipped": True, "video_id": video_id, "segment": seg_idx})
            continue

        # Resolve segment video path (handles pre-cut naming convention)
        video_path, clip_start_time = _resolve_segment_video_path(
            video_dir, video_id, seg_idx, orig_video_id,
        )

        # For pre-cut segments the video file IS the clip, so we extract
        # from frame 0 to end and adjust PNR timestamp relative to clip start.
        if clip_start_time >= 0:
            adjusted_pnr_ts = pnr_frame_ts - clip_start_time
            extract_start = 0.0
            extract_end = -1.0  # read entire file
        else:
            # Legacy: full source video — seek to annotation timestamps
            adjusted_pnr_ts = pnr_frame_ts
            extract_start = annotation_start
            extract_end = annotation_end

        result = _extract_segment(
            video_path=video_path,
            output_dir=output_dir,
            start_time=extract_start,
            end_time=extract_end,
            pnr_frame_abs=pnr_frame_abs,
            pnr_frame_ts=adjusted_pnr_ts,
            pnr_start=pnr_start,
            pnr_end=pnr_end,
            dry_run=dry_run,
            annotation_start_time=annotation_start,
            annotation_end_time=annotation_end,
            clip_start_time=clip_start_time,
        )
        result["video_id"] = video_id
        result["segment"] = seg_idx
        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames for PNR-annotated video segments."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["captaincook", "holoassist", "oops", "assembly"],
        help="Dataset to extract frames for.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without writing frames.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to the first N videos (useful for testing). E.g. --limit 5.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to generation config YAML (e.g. configs/generation/generation_pragya.yaml). "
            "Overrides auto-detection from conda env."
        ),
    )
    args = parser.parse_args()

    # Apply explicit config override before any config access
    if args.config:
        _set_config_override(args.config)

    config = _load_config()
    ds_config = config["datasets"][args.dataset]

    # Resolve annotation path (relative to dataloader/ directory)
    pnr_annotations_path = _DATALOADER_ROOT / ds_config["pnr_annotations"]
    video_dir = ds_config["segments_root"]
    pnr_frames_root = ds_config["pnr_frames_root"]

    print(f"Dataset:       {args.dataset}")
    print(f"Annotations:   {pnr_annotations_path}")
    print(f"Video dir:     {video_dir}")
    print(f"Output root:   {pnr_frames_root}")
    print(f"Workers:       {args.workers}")
    print(f"Dry run:       {args.dry_run}")

    if not pnr_annotations_path.exists():
        print(f"\n✗ Annotation file not found: {pnr_annotations_path}")
        print(f"  Expected bundled PNR annotation file under dataloader/annotations/{args.dataset}_pnr.json")
        sys.exit(1)

    with open(pnr_annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    print(f"\nLoaded {len(annotations)} videos")

    # Apply --limit
    if args.limit is not None and args.limit > 0:
        annotations = annotations[:args.limit]
        print(f"Limiting to first {len(annotations)} videos (--limit {args.limit})")

    total_segments = sum(
        len(v.get("pnr_annotations", [])) for v in annotations
    )
    print(f"Total PNR segments to extract: {total_segments}")

    # Prepare work items
    work_items = [
        (entry, video_dir, pnr_frames_root, args.dry_run)
        for entry in annotations
    ]

    # Process
    all_results = []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for batch_results in pool.imap_unordered(_process_video, work_items):
                all_results.extend(batch_results)
    else:
        for i, item in enumerate(work_items, 1):
            batch_results = _process_video(item)
            all_results.extend(batch_results)
            if i % 10 == 0 or i == len(work_items):
                print(f"  Processed {i}/{len(work_items)} videos …")

    # Summary
    errors = [r for r in all_results if "error" in r]
    skipped = [r for r in all_results if r.get("skipped")]
    extracted = [r for r in all_results if "extracted_frames" in r]
    dry = [r for r in all_results if "total_frames" in r and "extracted_frames" not in r]

    print(f"\n{'=' * 50}")
    print(f"Results:")
    print(f"  Extracted: {len(extracted)}")
    print(f"  Skipped (already done): {len(skipped)}")
    print(f"  Dry-run previewed: {len(dry)}")
    print(f"  Errors: {len(errors)}")

    if errors:
        for e in errors[:5]:
            print(f"    ✗ {e.get('video_id', '?')}/seg{e.get('segment', '?')}: {e.get('error')}")

    if dry:
        total_est_frames = sum(r.get("total_frames", 0) for r in dry)
        print(f"\n  Dry-run estimate: {total_est_frames} total frames across {len(dry)} segments")


if __name__ == "__main__":
    main()
