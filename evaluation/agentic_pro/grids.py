"""
Evidence grids for a single video, with a LIST of crops per row (§3.1, gap G6).

The r4.0 grid builder shows one actor crop beside each frame of an aligned PAIR.  PRO's L1
confirmation and L4 rubric both need the PARTICIPANT crops and the candidate's own ENTITY crop on
every row of a SINGLE video, which is what G6 asks for.  This module implements that here rather
than changing the shared builder, so nothing in the r4.0 evaluator moves underneath it.

Boxes arrive in the CACHE's pixel space and are scaled to the decoded frame's, because a cache
written at one resolution and a video decoded at another would otherwise crop the wrong region —
silently, and in a way that makes every grid look plausible.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.agentic.evidence import FrameSource

logger = logging.getLogger(__name__)

GRIDS_VERSION = "agentic_pro_grids_v1"

#: (frame index, [boxes to crop beside it])
Row = Tuple[int, List[Optional[Sequence[float]]]]


def sample_frames(frames: Sequence[int], n: int) -> List[int]:
    """At most ``n`` evenly spaced frames, always including the first and the last.

    Evenly spaced rather than "the most interesting": choosing the frames by a signal would make
    the grid depend on the thing being judged.
    """
    frames = [int(f) for f in frames]
    if n <= 0 or not frames:
        return []
    if len(frames) <= n:
        return frames
    step = (len(frames) - 1) / (n - 1) if n > 1 else 1
    picked = sorted({frames[min(len(frames) - 1, int(round(i * step)))] for i in range(n)})
    return picked


def build_grid(source: FrameSource, side: str, rows: Sequence[Row], out_path: Path, *,
               cache_wh: Optional[Tuple[float, float]] = None, tile: int = 320,
               pad: float = 0.15) -> Optional[Path]:
    """One image: per row, the frame followed by its crops.  ``None`` when nothing can be decoded.

    A row whose frame cannot be decoded is SKIPPED rather than padded with a blank: a blank row in
    an evidence grid is an invitation to read something into it.  A missing box gives a grey tile,
    which says "this object is not here" rather than showing a wrong crop.
    """
    try:
        from PIL import Image                     # noqa: WPS433
    except ImportError:
        logger.info("PIL is not available: evidence grids are disabled and calls run text-only")
        return None
    if not rows:
        return None

    def _crop(img: "Image.Image", box: Optional[Sequence[float]]) -> "Image.Image":
        if box is None or len(box) < 4:
            return Image.new("RGB", (tile, tile), (64, 64, 64))
        cw, ch = cache_wh or (img.width, img.height)
        sx, sy = img.width / max(1.0, float(cw)), img.height / max(1.0, float(ch))
        x0, y0, x1, y1 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        x0, y0 = max(0.0, x0 - pad * w), max(0.0, y0 - pad * h)
        x1, y1 = min(img.width, x1 + pad * w), min(img.height, y1 + pad * h)
        c = img.crop((int(x0), int(y0), max(int(x0) + 1, int(x1)), max(int(y0) + 1, int(y1))))
        c.thumbnail((tile, tile))
        return c

    built: List[List["Image.Image"]] = []
    width_tiles = 0
    for frame_index, boxes in rows:
        path = source.frame(side, int(frame_index))
        if path is None or not Path(path).exists():
            continue
        try:
            img = Image.open(path).convert("RGB")
        except (OSError, ValueError):
            continue
        crops = [_crop(img, b) for b in (boxes or [])]
        img.thumbnail((tile, tile))
        built.append([img] + crops)
        width_tiles = max(width_tiles, 1 + len(crops))
    if not built:
        return None

    height = sum(max(t.height for t in r) for r in built)
    canvas = Image.new("RGB", (max(1, width_tiles) * tile, height), (0, 0, 0))
    y = 0
    for r in built:
        for i, t in enumerate(r):
            canvas.paste(t, (i * tile, y))
        y += max(t.height for t in r)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def participant_boxes(inventory: Any, frame: int, track_ids: Sequence[str]) -> List[Optional[Sequence[float]]]:
    return [inventory.box_at(tid, int(frame)) for tid in track_ids]


class NullFrameSource(FrameSource):
    """Used when no video file is available.  Every call then runs text-only on the blinded facts,
    which is a weaker but honest observation — not a grid of frames that do not exist."""

    @property
    def available(self) -> bool:
        return False

    def frame(self, side: str, frame_index: int) -> Optional[Path]:
        return None
