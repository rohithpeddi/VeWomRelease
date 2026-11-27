"""
Timestamp Spec — the canonical, persisted list of post-PNR timestamps each
segment is evaluated at.

Both sides of the benchmark must target the **same** future timestamps so their
outputs line up field-for-field:

  * the **predictors** (detection + forecast, any VLM) roll out interactions /
    scene graphs at these offsets, and
  * the **ground-truth** generator annotates the full video at these offsets.

The spec removes the on-the-fly, per-run timestamp derivation (previously buried
in ``driver._write_rollout_spec``) and freezes it into one JSON per dataset::

    {spec_dir}/{dataset}_timestamps.json

Semantics
---------
* ``timestamps`` are offsets in **seconds after the PNR** (e.g. 0.333, 0.667…
  at 3 fps → one every 1/3 s). They are shared by interaction anticipation
  **and** scene-graph anticipation.
* **event** anticipation covers the whole post-PNR window ``[0, extent_sec]``
  (a single label, no per-frame timestamps).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SPEC_VERSION = 1


def segment_stem(video_id: str, segment_id: int) -> str:
    """Stable stem, matching the prediction/output file stem convention."""
    return video_id if segment_id == 0 else f"{video_id}_seg{segment_id}"


def segment_key(dataset: str, video_id: str, segment_id: int) -> str:
    """Unique lookup key across datasets."""
    return f"{dataset}/{video_id}/seg{segment_id}"


def compute_timestamps(
    extent_sec: float, fps: float, max_frames: Optional[int] = None,
) -> List[float]:
    """Post-PNR offsets ``[1/fps, 2/fps, …]`` covering ``extent_sec``.

    ``K = floor(extent_sec * fps)`` (min 1), covering the **full** post-PNR
    window. When ``max_frames`` is not ``None`` it caps ``K`` (use ``None`` for
    the full window). Frame *i* (1-based) sits at ``i/fps`` seconds after the
    PNR — the first future frame is at ``1/fps`` (never 0), matching
    :func:`anticipation.common.frames.future_timestamps`.
    """
    dt = 1.0 / fps if fps > 0 else 1.0
    k = int(extent_sec * fps) if extent_sec > 0 else 0
    k = max(1, k)
    if max_frames is not None:
        k = min(k, int(max_frames))
    return [round((i + 1) * dt, 4) for i in range(k)]


@dataclass
class SegmentSpec:
    """Post-PNR evaluation timestamps for one segment."""

    dataset: str
    video_id: str
    segment_id: int
    pnr_ts: float                       # PNR timestamp on the original timeline
    fps: float
    extent_sec: float                   # length of the post-PNR window used
    extent_source: str                  # annotation_end | video_end | fixed | default
    timestamps: List[float]             # offsets after PNR (interaction + scene_graph)
    end_ts: Optional[float] = None      # annotation end (sec) or None
    file_start: Optional[float] = None  # segment-file start boundary (for GT mapping)

    @property
    def K(self) -> int:
        return len(self.timestamps)

    def to_rollout_spec(self) -> Dict[str, Any]:
        """Shape consumed by the forecast rollout (cache ``rollout_spec`` slot)."""
        return {
            "fps": self.fps,
            "K": self.K,
            "timestamps": list(self.timestamps),
            "k_source": self.extent_source,
            "extent_sec": self.extent_sec,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SegmentSpec":
        return cls(
            dataset=d["dataset"],
            video_id=d["video_id"],
            segment_id=int(d["segment_id"]),
            pnr_ts=float(d["pnr_ts"]),
            fps=float(d["fps"]),
            extent_sec=float(d["extent_sec"]),
            extent_source=str(d.get("extent_source", "")),
            timestamps=[float(t) for t in d.get("timestamps", [])],
            end_ts=(float(d["end_ts"]) if d.get("end_ts") is not None else None),
            file_start=(float(d["file_start"]) if d.get("file_start") is not None else None),
        )


@dataclass
class TimestampSpec:
    """All segment specs for one dataset."""

    dataset: str
    fps: float
    segments: Dict[str, SegmentSpec] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    version: int = SPEC_VERSION

    def add(self, spec: SegmentSpec) -> None:
        self.segments[segment_key(spec.dataset, spec.video_id, spec.segment_id)] = spec

    def get(self, video_id: str, segment_id: int) -> Optional[SegmentSpec]:
        return self.segments.get(segment_key(self.dataset, video_id, segment_id))

    def __len__(self) -> int:
        return len(self.segments)

    # ── Persistence ──────────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "dataset": self.dataset,
            "fps": self.fps,
            "meta": self.meta,
            "segments": {k: v.to_dict() for k, v in self.segments.items()},
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info("Wrote timestamp spec: %s (%d segments)", path, len(self.segments))
        return path

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TimestampSpec":
        segs = {
            k: SegmentSpec.from_dict(v) for k, v in (d.get("segments") or {}).items()
        }
        return cls(
            dataset=d.get("dataset", ""),
            fps=float(d.get("fps", 3.0)),
            segments=segs,
            meta=dict(d.get("meta", {}) or {}),
            version=int(d.get("version", SPEC_VERSION)),
        )

    @classmethod
    def load(cls, path: Path) -> "TimestampSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def spec_filename(dataset: str) -> str:
    return f"{dataset}_timestamps.json"


def load_spec_if_exists(spec_dir: Optional[Path], dataset: str) -> Optional[TimestampSpec]:
    """Load ``{spec_dir}/{dataset}_timestamps.json`` when it exists, else None."""
    if spec_dir is None:
        return None
    path = Path(spec_dir) / spec_filename(dataset)
    if not path.exists():
        return None
    try:
        return TimestampSpec.load(path)
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Failed to load timestamp spec %s: %s", path, exc)
        return None
