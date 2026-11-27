"""
Full-segment iteration for ground-truth generation.

Unlike :mod:`anticipation.common.dataset_iter` (which reads pre-PNR *context*
clips), this iterates the **complete** segment videos under
``paths.segments_root`` — the files that still contain the post-PNR content we
need to annotate.

Segment filenames follow the convention produced by ``segment_videos.py``::

    {video_id}_seg{N}_{start}_{end}.mp4   # 'p' as decimal sep, e.g. 464p605
    {video_id}_seg{N}.mp4                 # when no valid bounds were available

``pnr_frame_ts`` in the annotations is on the **original video timeline**, and
the segment file begins at its ``{start}`` boundary, so the PNR offset *within
the file* is ``pnr_frame_ts - file_start`` (clamped in the pipeline once the
real file duration is known).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from anticipation.groundtruth.config import GroundTruthConfig
from dataloader.datasets.video_id_filter import (
    load_allowed_segment_ids,
    segment_key,
)

logger = logging.getLogger(__name__)

# {video_id}_seg{N}_{start}_{end}.mp4  with 'p' decimal separator.
_SEG_BOUNDS_RE = re.compile(
    r"^(?P<vid>.+)_seg(?P<seg>\d+)_(?P<start>[\d]+p?[\d]*)_(?P<end>[\d]+p?[\d]*)\.mp4$"
)
# {video_id}_seg{N}.mp4  (no bounds).
_SEG_SIMPLE_RE = re.compile(r"^(?P<vid>.+?)_seg(?P<seg>\d+)\.mp4$")


@dataclass
class FullSegmentItem:
    dataset: str
    video_id: str
    segment_id: int
    video_path: str
    pnr_ts: float                 # PNR timestamp on the original-video timeline
    file_start: float             # segment file's start boundary (same timeline)
    ann_end: Optional[float] = None  # annotation end (sec) or None when -1/absent

    @property
    def pnr_offset_in_file(self) -> float:
        """PNR offset within the segment file (before clamping to duration)."""
        return max(0.0, self.pnr_ts - self.file_start)


def _p_to_float(token: str) -> Optional[float]:
    """Parse a filename time token ('464p605' → 464.605)."""
    try:
        return float(token.replace("p", "."))
    except ValueError:
        return None


def _load_pnr_map(path: Path) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {d["video_id"]: d for d in data}


def _parse_segment_filename(name: str):
    """Return ``(video_id, seg_idx, file_start)`` or ``None``.

    ``file_start`` is the parsed start boundary, or ``None`` when the filename
    carries no bounds (the pipeline then falls back to the annotation start).
    """
    m = _SEG_BOUNDS_RE.match(name)
    if m:
        return m.group("vid"), int(m.group("seg")), _p_to_float(m.group("start"))
    m = _SEG_SIMPLE_RE.match(name)
    if m:
        return m.group("vid"), int(m.group("seg")), None
    return None


def iter_full_segments(
    cfg: GroundTruthConfig, dataset: str
) -> Iterator[FullSegmentItem]:
    """Yield a :class:`FullSegmentItem` for every annotated segment video."""
    ann_path = cfg.pnr_annotations(dataset)
    if not ann_path.exists():
        logger.warning("PNR annotations missing for %s: %s", dataset, ann_path)
        return
    pnr_map = _load_pnr_map(ann_path)

    seg_root = cfg.segments_root(dataset)
    if not seg_root.exists():
        logger.warning("segments_root missing: %s", seg_root)
        return

    # Completed-cache allowlist (None → no allowlist file → process everything).
    allowed = load_allowed_segment_ids(dataset)
    skipped_incomplete = 0

    for video_path in sorted(seg_root.glob("*.mp4")):
        parsed = _parse_segment_filename(video_path.name)
        if parsed is None:
            continue
        video_id, seg_idx, file_start = parsed
        entry = pnr_map.get(video_id)
        if not entry or not entry.get("pnr_annotations"):
            continue

        # Skip segments whose perception cache is incomplete.
        if allowed is not None and segment_key(video_id, seg_idx) not in allowed:
            skipped_incomplete += 1
            continue

        anns = entry["pnr_annotations"]
        if seg_idx >= len(anns):
            logger.warning(
                "seg_idx %d out of range for %s (has %d annotations); skipping.",
                seg_idx, video_id, len(anns),
            )
            continue
        ann = anns[seg_idx]
        pnr_ts = ann.get("pnr_frame_ts")
        if pnr_ts is None:
            continue

        # Prefer the filename-encoded start; else the annotation 'start'.
        if file_start is None:
            file_start = float(ann.get("start", 0.0) or 0.0)

        end = ann.get("end")
        ann_end = float(end) if end is not None and float(end) > 0 else None

        yield FullSegmentItem(
            dataset=dataset,
            video_id=video_id,
            segment_id=seg_idx,
            video_path=str(video_path),
            pnr_ts=float(pnr_ts),
            file_start=float(file_start),
            ann_end=ann_end,
        )

    if allowed is not None and skipped_incomplete:
        logger.info(
            "[%s] Skipped %d segment(s) not in completed-cache allowlist.",
            dataset, skipped_incomplete,
        )


def collect_full_segments(
    cfg: GroundTruthConfig, dataset: str
) -> List[FullSegmentItem]:
    return list(iter_full_segments(cfg, dataset))
