"""
Segment iteration for the anticipation pipelines.

Yields one :class:`SegmentItem` per PNR segment by matching VideoContext clips
(pre-PNR trimmed) under ``context_root`` against a dataset's PNR annotations.
Paths and annotation files come entirely from
:class:`anticipation.config.AnticipationConfig`.

VideoContext clip filenames follow the convention::

    {video_id}_seg{N}.mp4

produced by ``scripts/generate_video_context.py``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from anticipation.config import AnticipationConfig
from dataloader.datasets.video_id_filter import (
    load_allowed_segment_ids,
    segment_key,
)

logger = logging.getLogger(__name__)

# Matches: {video_id}_seg{N}.mp4
_CONTEXT_RE = re.compile(r"^(?P<vid>.+?)_seg(?P<seg>\d+)\.mp4$")

# Legacy: {video_id}_seg{N}_{start}_{end}.mp4  (kept for backwards compat)
_SEG_RE = re.compile(r"^(?P<vid>.+?)_seg(?P<seg>\d+)_")


@dataclass
class SegmentItem:
    dataset: str
    video_id: str
    segment_id: int
    video_path: str
    pnr_ts: float
    end_ts: Optional[float] = None   # segment end (sec); None when unknown (-1)


def _load_pnr_map(path: Path) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {d["video_id"]: d for d in data}


def _parse_context_filename(name: str) -> Optional[tuple]:
    """Parse a VideoContext clip filename: ``{vid}_seg{N}.mp4``."""
    m = _CONTEXT_RE.match(name)
    if m:
        return m.group("vid"), int(m.group("seg"))
    # Fallback: try the legacy segment filename pattern
    m = _SEG_RE.match(name)
    if m:
        return m.group("vid"), int(m.group("seg"))
    return None


def iter_context_clips(cfg: AnticipationConfig, dataset: str) -> Iterator[SegmentItem]:
    """Yield ``SegmentItem`` for every annotated context clip of *dataset*.

    Reads from ``context_root`` (pre-PNR trimmed VideoContext clips).
    A clip is included only if its ``video_id`` appears in the dataset's
    PNR annotations with a valid segment index.
    """
    ann_path = cfg.pnr_annotations(dataset)
    if not ann_path.exists():
        logger.warning("PNR annotations missing for %s: %s", dataset, ann_path)
        return
    pnr_map = _load_pnr_map(ann_path)

    ctx_root = cfg.context_root(dataset)
    if not ctx_root.exists():
        logger.warning("context_root missing: %s", ctx_root)
        return

    # Completed-cache allowlist (None → no allowlist file → process everything).
    allowed = load_allowed_segment_ids(dataset)
    skipped_incomplete = 0

    for video_path in sorted(ctx_root.glob("*.mp4")):
        parsed = _parse_context_filename(video_path.name)
        if parsed is None:
            continue
        video_id, seg_idx = parsed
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

        # Segment end (sec); annotations use -1 / missing when the post-PNR
        # extent is unknown — leave end_ts None and let the K-helper fall back.
        end = ann.get("end")
        end_ts = float(end) if end is not None and float(end) > 0 else None

        yield SegmentItem(
            dataset=dataset,
            video_id=video_id,
            segment_id=seg_idx,
            video_path=str(video_path),
            pnr_ts=float(pnr_ts),
            end_ts=end_ts,
        )

    if allowed is not None and skipped_incomplete:
        logger.info(
            "[%s] Skipped %d context clip(s) not in completed-cache allowlist.",
            dataset, skipped_incomplete,
        )


def collect_segments(cfg: AnticipationConfig, dataset: str) -> List[SegmentItem]:
    """Eager list of segments (for sharding / counting)."""
    return list(iter_context_clips(cfg, dataset))
