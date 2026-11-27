"""
Build the per-dataset TIMESTAMP SPEC — the frozen list of post-PNR timestamps
every segment is evaluated at.

Writes ``{spec_dir}/{dataset}_timestamps.json`` (see
:mod:`anticipation.common.timestamp_spec`). The forecast predictors and the
ground-truth generator both read this file, so their event / interaction /
scene-graph outputs share identical timestamps and scoring is a direct compare.

Per segment the post-PNR window extent is chosen by ``timestamps.extent_source``:

  * ``annotation_end`` — extent = ``end - pnr_ts``  (CaptainCook: all segments).
  * ``video_end``      — extent = ``full_segment_duration - pnr_offset_in_file``
                         (OOPS: no annotation end; reads the segment video).
  * ``fixed``          — extent = ``fixed_horizon_sec``.
  * ``auto`` (default) — annotation_end when ``end>0``, else video_end when the
                         segment video is available, else ``default_horizon_sec``.

Run (from the UTD machine, so segment videos are reachable for OOPS)::

    python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml
    python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml \
        --datasets oops --extent-source video_end
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import set_config_path                                     # noqa: E402
from anticipation.common.log_setup import setup_logging                 # noqa: E402
from anticipation.common.timestamp_spec import (                        # noqa: E402
    SegmentSpec, TimestampSpec, compute_timestamps, spec_filename,
)
from anticipation.config import AnticipationConfig                      # noqa: E402
from anticipation.groundtruth.segment_iter import _parse_segment_filename  # noqa: E402

logger = logging.getLogger("anticipation.timestamp_spec.build")


def _load_pnr_annotations(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _scan_segment_files(seg_root: Path) -> Dict[Tuple[str, int], Tuple[Path, Optional[float]]]:
    """Map ``(video_id, seg_idx) -> (video_path, file_start)`` from filenames."""
    out: Dict[Tuple[str, int], Tuple[Path, Optional[float]]] = {}
    if not seg_root.exists():
        return out
    for p in sorted(seg_root.glob("*.mp4")):
        parsed = _parse_segment_filename(p.name)
        if parsed is None:
            continue
        vid, seg_idx, file_start = parsed
        out.setdefault((vid, seg_idx), (p, file_start))
    return out


def _duration(video_path: Path) -> Optional[float]:
    try:
        from anticipation.common.frames import get_video_duration
        return float(get_video_duration(str(video_path)))
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Could not read duration for %s: %s", video_path, exc)
        return None


def _resolve_extent(
    tc, pnr_ts: float, end_ts: Optional[float],
    seg_file: Optional[Tuple[Path, Optional[float]]], ann_start: float,
) -> Tuple[float, str, Optional[float]]:
    """Return ``(extent_sec, source_used, file_start)`` per the extent policy."""
    src = tc.extent_source

    def _annotation_end() -> Optional[float]:
        if end_ts is not None and end_ts > pnr_ts:
            return end_ts - pnr_ts
        return None

    def _video_end() -> Tuple[Optional[float], Optional[float]]:
        if seg_file is None:
            return None, None
        path, file_start = seg_file
        fs = file_start if file_start is not None else ann_start
        dur = _duration(path)
        if dur is None:
            return None, fs
        pnr_offset = max(0.0, pnr_ts - fs)
        return max(0.0, dur - pnr_offset), fs

    file_start_used: Optional[float] = (
        seg_file[1] if seg_file and seg_file[1] is not None else None
    )

    if src == "fixed":
        return _clamp(tc.fixed_horizon_sec, tc), "fixed", file_start_used

    if src == "annotation_end":
        ext = _annotation_end()
        if ext is not None:
            return _clamp(ext, tc), "annotation_end", file_start_used
        return _clamp(tc.default_horizon_sec, tc), "default", file_start_used

    if src == "video_end":
        ext, fs = _video_end()
        if ext is not None and ext > 0:
            return _clamp(ext, tc), "video_end", fs
        return _clamp(tc.default_horizon_sec, tc), "default", fs

    # "auto": annotation_end → video_end → default.
    ext = _annotation_end()
    if ext is not None:
        return _clamp(ext, tc), "annotation_end", file_start_used
    ext, fs = _video_end()
    if ext is not None and ext > 0:
        return _clamp(ext, tc), "video_end", fs
    return _clamp(tc.default_horizon_sec, tc), "default", fs if seg_file else file_start_used


def _clamp(extent: float, tc) -> float:
    ext = max(0.0, float(extent))
    if tc.max_horizon_sec is None:   # None → full window, no clamp
        return ext
    return min(ext, tc.max_horizon_sec)


def build_dataset_spec(
    cfg: AnticipationConfig, dataset: str,
) -> TimestampSpec:
    tc = cfg.timestamps
    spec = TimestampSpec(
        dataset=dataset, fps=tc.fps,
        meta={
            "extent_source": tc.extent_source,
            "max_frames": tc.max_frames,
            "max_horizon_sec": tc.max_horizon_sec,
            "default_horizon_sec": tc.default_horizon_sec,
        },
    )

    ann_path = cfg.pnr_annotations(dataset)
    if not ann_path.exists():
        logger.warning("PNR annotations missing for %s: %s", dataset, ann_path)
        return spec
    annotations = _load_pnr_annotations(ann_path)

    # Segment-file index (only needed for video_end / auto-fallback).
    seg_index: Dict[Tuple[str, int], Tuple[Path, Optional[float]]] = {}
    if tc.extent_source in ("video_end", "auto"):
        try:
            seg_root = cfg.segments_root(dataset)
            seg_index = _scan_segment_files(seg_root)
            logger.info("  %s: indexed %d segment videos under %s",
                        dataset, len(seg_index), seg_root)
        except KeyError:
            logger.warning("  %s: no segments_root configured; video_end extent "
                           "will fall back to default_horizon_sec.", dataset)

    source_counts: Dict[str, int] = {}
    for entry in annotations:
        video_id = entry.get("video_id", "")
        anns = entry.get("pnr_annotations", []) or []
        for seg_idx, ann in enumerate(anns):
            pnr_ts = ann.get("pnr_frame_ts")
            if pnr_ts is None:
                continue
            pnr_ts = float(pnr_ts)
            end = ann.get("end")
            end_ts = float(end) if end is not None and float(end) > 0 else None
            ann_start = float(ann.get("start", 0.0) or 0.0)
            seg_file = seg_index.get((video_id, seg_idx))

            extent, source_used, file_start = _resolve_extent(
                tc, pnr_ts, end_ts, seg_file, ann_start,
            )
            timestamps = compute_timestamps(extent, tc.fps, tc.max_frames)
            spec.add(SegmentSpec(
                dataset=dataset, video_id=video_id, segment_id=seg_idx,
                pnr_ts=pnr_ts, fps=tc.fps, extent_sec=round(extent, 4),
                extent_source=source_used, timestamps=timestamps,
                end_ts=end_ts, file_start=file_start,
            ))
            source_counts[source_used] = source_counts.get(source_used, 0) + 1

    logger.info("  %s: %d segments  (extent sources: %s)",
                dataset, len(spec), dict(sorted(source_counts.items())))
    return spec


def main() -> None:
    p = argparse.ArgumentParser(description="Build per-dataset post-PNR timestamp specs.")
    p.add_argument("--config", required=True, help="Path to an anticipation config YAML.")
    p.add_argument("--datasets", default=None, help="Comma-separated datasets (override).")
    p.add_argument("--extent-source", default=None,
                   choices=["auto", "annotation_end", "video_end", "fixed"],
                   help="Override timestamps.extent_source.")
    p.add_argument("--fps", type=float, default=None, help="Override timestamps.fps.")
    args = p.parse_args()

    set_config_path(args.config)
    cfg = AnticipationConfig.load()
    if args.extent_source:
        cfg.timestamps.extent_source = args.extent_source
    if args.fps:
        cfg.timestamps.fps = args.fps

    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    spec_dir = cfg.timestamp_spec_dir()
    setup_logging(cfg.output_root(), run_name="build_timestamp_spec")

    logger.info("=" * 72)
    logger.info("  Build Timestamp Spec")
    logger.info("  datasets=%s  fps=%s  extent_source=%s",
                datasets, cfg.timestamps.fps, cfg.timestamps.extent_source)
    logger.info("  spec_dir=%s", spec_dir)
    logger.info("=" * 72)

    for dataset in datasets:
        spec = build_dataset_spec(cfg, dataset)
        spec.save(spec_dir / spec_filename(dataset))

    logger.info("DONE")


if __name__ == "__main__":
    main()
