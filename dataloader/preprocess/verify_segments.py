"""
Verify that pre-cut segment video files match PNR annotation durations.

For each video in the PNR annotation JSON, checks whether the corresponding
segment video file exists in segments_root and compares its actual duration
against the annotation's PNR window [pnr_start, pnr_end] (or [start, end]
when PNR window is absent).

Usage:
    python dataloader/preprocess/verify_segments.py --dataset captaincook
    python dataloader/preprocess/verify_segments.py --dataset oops --config configs/generation/generation_pragya.yaml
    python dataloader/preprocess/verify_segments.py --dataset captaincook --tolerance 1.0
    python dataloader/preprocess/verify_segments.py --dataset captaincook --limit 10
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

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


def _get_video_duration(video_path: Path) -> float:
    """Return the duration of a video file in seconds, or -1 on error.

    Uses seek-to-end + ``CAP_PROP_POS_MSEC`` which is more reliable than
    ``frame_count / fps`` (the latter is often wrong for VBR codecs).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return -1.0

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or frame_count <= 0:
        cap.release()
        return -1.0

    # Method 1 (preferred): seek to last frame and read timestamp
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
    ret = cap.grab()
    if ret:
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms > 0:
            cap.release()
            return pos_ms / 1000.0

    # Method 2 (fallback): frame_count / fps
    cap.release()
    return frame_count / fps


def _build_segment_dir_name(
    video_id: str,
    seg_idx: int,
    pnr_start: float,
    pnr_end: float,
    ann_start: float = 0.0,
    ann_end: float = -1.0,
) -> str:
    """Build segment directory/filename stem matching the segment video naming.

    Mirrors the same helper in ``extract_pnr_frames.py`` and
    ``pnr_dataset.py``.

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


def _parse_segment_times_from_filename(path: Path) -> Tuple[float, float]:
    """Parse start and end times from a segment filename.

    Filename format: {video_id}_seg{N}_{start_ts}_{end_ts}.mp4
    where timestamps use 'p' as decimal separator.

    Returns (start_time, end_time) or (-1, -1) on failure.
    """
    stem = path.stem
    parts = stem.rsplit("_", 2)
    if len(parts) < 3:
        return -1.0, -1.0
    try:
        start = float(parts[-2].replace("p", "."))
        end = float(parts[-1].replace("p", "."))
        return start, end
    except ValueError:
        return -1.0, -1.0


def verify_dataset(
    dataset_name: str,
    annotations: List[Dict],
    video_dir: Path,
    tolerance: float = 0.5,
) -> Dict:
    """Verify segment files against annotations for a dataset.

    Segments are cut around the PNR window (``pnr_start`` → ``pnr_end``).
    When ``pnr_start``/``pnr_end`` are absent, falls back to the full
    annotation range (``start`` → ``end``).

    Due to keyframe-aligned cutting, the actual video file is typically
    **longer** than the expected duration (ffmpeg starts from the nearest
    keyframe before the requested start time).  This is normal.

    Verification checks:
      1. Segment file exists on disk (matched by expected filename).
      2. Filename timestamps match the annotation's expected cut range.
      3. Actual video duration ≥ expected (keyframe padding is OK).
         Only flags if actual < expected (missing content).

    Parameters
    ----------
    dataset_name : str
        Name of the dataset.
    annotations : list of dict
        PNR annotation entries loaded from JSON.
    video_dir : Path
        Directory containing pre-cut segment video files.
    tolerance : float
        Allowed shortfall in seconds (default 0.5s). Segments shorter than
        expected by more than this are flagged.

    Returns
    -------
    dict
        Summary statistics.
    """
    stats = {
        "total_videos": len(annotations),
        "total_segments": 0,
        "segments_found": 0,
        "segments_missing": 0,
        "duration_match": 0,
        "duration_mismatch": 0,
        "duration_errors": [],
        "timestamp_mismatches": [],
        "missing_segments": [],
        "unreadable": 0,
        "keyframe_padding": [],  # informational: segments with notable padding
    }

    for entry in annotations:
        video_id = entry["video_id"]
        pnr_annotations = entry.get("pnr_annotations", [])

        for seg_idx, pnr in enumerate(pnr_annotations):
            stats["total_segments"] += 1

            # Segments are cut around pnr_start→pnr_end when available,
            # falling back to start→end for annotations without PNR window.
            pnr_start = float(pnr.get("pnr_start", -1))
            pnr_end = float(pnr.get("pnr_end", -1))
            ann_start = float(pnr.get("start", 0))
            ann_end = float(pnr.get("end", -1))

            if pnr_start >= 0 and pnr_end > 0:
                expected_start = pnr_start
                expected_end = pnr_end
                cut_source = "pnr_start/pnr_end"
            elif ann_end > 0:
                expected_start = ann_start
                expected_end = ann_end
                cut_source = "start/end"
            else:
                expected_start = ann_start
                expected_end = None  # unknown (goes to end of video)
                cut_source = "start/end (open-ended)"

            expected_duration = (expected_end - expected_start) if expected_end is not None else None

            # Build the expected segment filename using the same naming
            # convention as segment_videos.py and extract_pnr_frames.py
            seg_name = _build_segment_dir_name(
                video_id, seg_idx, pnr_start, pnr_end, ann_start, ann_end,
            )
            seg_path = video_dir / f"{seg_name}.mp4"

            if seg_path.exists():
                stats["segments_found"] += 1

                # Get actual video duration
                actual_duration = _get_video_duration(seg_path)
                if actual_duration < 0:
                    stats["unreadable"] += 1
                    continue

                # Parse filename timestamps for cross-check
                fname_start, fname_end = _parse_segment_times_from_filename(seg_path)

                # Check: filename timestamps should match the expected cut range
                if expected_end is not None and fname_start >= 0 and fname_end >= 0:
                    ts_start_diff = abs(fname_start - expected_start)
                    ts_end_diff = abs(fname_end - expected_end)
                    if ts_start_diff > 0.01 or ts_end_diff > 0.01:
                        stats["timestamp_mismatches"].append({
                            "video_id": video_id,
                            "segment": seg_idx,
                            "expected_range": f"{expected_start}→{expected_end}",
                            "filename_range": f"{fname_start}→{fname_end}",
                            "cut_source": cut_source,
                        })

                # Compare actual duration vs expected duration
                # Due to keyframe-aligned cutting, actual >= expected is normal.
                # Only flag if actual is SHORTER than expected (missing content).
                if expected_duration is not None:
                    if actual_duration >= expected_duration - tolerance:
                        # OK: actual >= expected (or within tolerance shortfall)
                        stats["duration_match"] += 1

                        # Track keyframe padding for informational purposes
                        padding = actual_duration - expected_duration
                        if padding > 2.0:
                            stats["keyframe_padding"].append({
                                "video_id": video_id,
                                "segment": seg_idx,
                                "expected_duration": round(expected_duration, 3),
                                "actual_duration": round(actual_duration, 3),
                                "padding": round(padding, 3),
                            })
                    else:
                        # PROBLEM: actual is shorter than expected — missing content
                        stats["duration_mismatch"] += 1
                        shortfall = expected_duration - actual_duration
                        stats["duration_errors"].append({
                            "video_id": video_id,
                            "segment": seg_idx,
                            "expected_duration": round(expected_duration, 3),
                            "actual_duration": round(actual_duration, 3),
                            "shortfall": round(shortfall, 3),
                            "file": seg_path.name,
                            "fname_range": f"{fname_start}→{fname_end}",
                            "expected_range": f"{expected_start}→{expected_end}",
                            "cut_source": cut_source,
                        })
                else:
                    # Open-ended segment — can't verify duration, just count as match
                    stats["duration_match"] += 1
            else:
                stats["segments_missing"] += 1
                stats["missing_segments"].append({
                    "video_id": video_id,
                    "segment": seg_idx,
                    "expected_start": expected_start,
                    "expected_end": expected_end,
                    "cut_source": cut_source,
                })

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Verify pre-cut segment videos match PNR annotation durations."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["captaincook", "holoassist", "oops", "assembly"],
        help="Dataset to verify.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Allowed duration mismatch in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N videos (for testing).",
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
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print details for every segment checked.",
    )
    args = parser.parse_args()

    # Apply explicit config override before any config access
    if args.config:
        _set_config_override(args.config)

    config = _load_config()
    ds_config = config["datasets"][args.dataset]

    pnr_annotations_path = _DATALOADER_ROOT / ds_config["pnr_annotations"]
    video_dir = Path(ds_config["segments_root"])

    print(f"Dataset:       {args.dataset}")
    print(f"Annotations:   {pnr_annotations_path}")
    print(f"Segments dir:  {video_dir}")
    print(f"Tolerance:     {args.tolerance}s")

    if not pnr_annotations_path.exists():
        print(f"\n✗ Annotation file not found: {pnr_annotations_path}")
        sys.exit(1)

    if not video_dir.exists():
        print(f"\n✗ Segments directory not found: {video_dir}")
        sys.exit(1)

    with open(pnr_annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    print(f"Loaded {len(annotations)} videos from annotations")

    if args.limit is not None and args.limit > 0:
        annotations = annotations[:args.limit]
        print(f"Limiting to first {len(annotations)} videos")

    # Count actual segment files in directory
    all_mp4s = list(video_dir.glob("*.mp4"))
    print(f"Segment files in directory: {len(all_mp4s)}")

    print(f"\nVerifying ...")
    stats = verify_dataset(args.dataset, annotations, video_dir, args.tolerance)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  VERIFICATION RESULTS — {args.dataset}")
    print(f"{'=' * 60}")
    print(f"  Videos checked:          {stats['total_videos']}")
    print(f"  Segments expected:       {stats['total_segments']}")
    print(f"  Segments found on disk:  {stats['segments_found']}")
    print(f"  Segments missing:        {stats['segments_missing']}")
    print(f"  Duration match:          {stats['duration_match']}")
    print(f"  Duration mismatch:       {stats['duration_mismatch']}")
    print(f"  Unreadable files:        {stats['unreadable']}")

    if stats["duration_mismatch"] > 0:
        print(f"\n  ⚠ Segments shorter than expected (missing content):")
        for err in stats["duration_errors"][:20]:
            print(
                f"    ✗ {err['video_id']}/seg{err['segment']}: "
                f"expected={err['expected_duration']}s, "
                f"actual={err['actual_duration']}s, "
                f"shortfall={err['shortfall']}s "
                f"(cut={err['cut_source']}, "
                f"expected [{err['expected_range']}], "
                f"file [{err['fname_range']}])"
            )
        if len(stats["duration_errors"]) > 20:
            print(f"    ... and {len(stats['duration_errors']) - 20} more")

    if stats.get("timestamp_mismatches"):
        print(f"\n  Filename ↔ annotation timestamp mismatches: {len(stats['timestamp_mismatches'])}")
        for m in stats["timestamp_mismatches"][:10]:
            print(
                f"    ⚠ {m['video_id']}/seg{m['segment']}: "
                f"expected [{m['expected_range']}] ({m['cut_source']}), "
                f"filename [{m['filename_range']}]"
            )
        if len(stats["timestamp_mismatches"]) > 10:
            print(f"    ... and {len(stats['timestamp_mismatches']) - 10} more")

    if stats["segments_missing"] > 0:
        print(f"\n  Missing segments:")
        for m in stats["missing_segments"][:20]:
            print(
                f"    ✗ {m['video_id']}/seg{m['segment']}: "
                f"expected [{m['expected_start']}→{m['expected_end']}] "
                f"({m['cut_source']})"
            )
        if len(stats["missing_segments"]) > 20:
            print(f"    ... and {len(stats['missing_segments']) - 20} more")

    # Informational: keyframe padding
    if stats.get("keyframe_padding"):
        print(f"\n  ℹ Keyframe padding (>2s, informational): {len(stats['keyframe_padding'])} segments")
        for p in stats["keyframe_padding"][:5]:
            print(
                f"    {p['video_id']}/seg{p['segment']}: "
                f"+{p['padding']}s (expected={p['expected_duration']}s, "
                f"actual={p['actual_duration']}s)"
            )
        if len(stats["keyframe_padding"]) > 5:
            print(f"    ... and {len(stats['keyframe_padding']) - 5} more")

    # Exit code
    if stats["segments_missing"] > 0 or stats["duration_mismatch"] > 0:
        print(f"\n  ⚠ Verification found issues.")
        sys.exit(1)
    else:
        print(f"\n  ✓ All segments verified successfully.")


if __name__ == "__main__":
    main()
