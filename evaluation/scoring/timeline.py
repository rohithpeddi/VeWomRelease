"""
Authoritative timelines for a cached video (setup/AGENTIC_EVALUATION.md §5a.1, r4.0).

Every number the evaluator produces is addressed in frames: windows, coverage, tempo, endpoint
selection, evidence grids.  Until r4.0 the frame count came from ``metadata.total_frames`` (or a
cache's ``num_frames``, which inherits it), and the r3.21 audit showed that count overstates the
real clip on 89 % of oops and 99 % of captaincook segments (median real/claimed 0.74).  The
surplus window is simply empty, so a wrong timeline reads as thin coverage rather than as an
error — which is exactly the failure mode that must not be silent.

This module builds ONE record per video and makes every downstream reader ask it instead of the
metadata:

* ``n_frames``  — the authoritative length, with ``source`` saying where it came from
  (``decoded`` > ``cache_extent`` > ``claimed``) and ``claimed`` / ``decoded`` / ``cache_extent``
  all kept beside it, so a disagreement is visible rather than averaged away;
* ``tools``     — per tool, the native frame keys the cache actually holds (after
  ``cache_keys`` repair), its stride and its extent;
* ``frame_status(tool, f)`` — ``processed`` / ``not_processed`` / ``past_end``: the three cases the
  old code could not tell apart.  "The detector found nothing here", "the tool never looked here"
  and "the video ended before here" are different facts and only the first is evidence of absence;
* ``future_s`` — the REAL post-PNR duration, which is what decides whether a segment can be
  scored at all (OOPS 2447 has 0.20 s of it, 6369 has 0.58 s).

Nothing here decodes video by itself: decoding is done once per dataset by
``scripts/build_timeline_records.py`` (which wraps ``scripts/audit_decodable_frames.py``) and
handed in as ``decoded``.  Without it the record still works, one rung lower on the ladder, and
says so.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.scoring import cache_io, cache_keys

logger = logging.getLogger(__name__)

TIMELINE_VERSION = "timeline_v1"

#: the caches whose frame keys define the evidence extent of a video
EXTENT_TOOLS = ("object_detector", "object_tracker", "clip_extractor", "spatial_relation",
                "contact_detector", "scene_graph_builder", "depth_estimator", "instance_appearance")

SOURCE_DECODED = "decoded"
SOURCE_CACHE = "cache_extent"
SOURCE_CLAIMED = "claimed"
SOURCE_UNKNOWN = "unknown"

STATUS_PROCESSED = "processed"          # the tool looked at this frame (an empty result is evidence)
STATUS_NOT_PROCESSED = "not_processed"  # inside the clip, but this tool never looked here
STATUS_PAST_END = "past_end"            # beyond the authoritative end of the video

#: decoded / claimed below this counts as a truncated clip (same constant as the audit script)
TRUNCATION_TOLERANCE = 0.99


# --------------------------------------------------------------------------
# per-tool
# --------------------------------------------------------------------------


@dataclass
class ToolTimeline:
    """What one cache of one video actually holds, in NATIVE frame indices."""

    tool: str
    present: bool = False
    convention: str = cache_keys.CONVENTION_NATIVE
    scale: int = 1
    interval: int = 1
    frames: List[int] = field(default_factory=list)
    error: str = ""

    @property
    def n(self) -> int:
        return len(self.frames)

    @property
    def first(self) -> Optional[int]:
        return self.frames[0] if self.frames else None

    @property
    def last(self) -> Optional[int]:
        return self.frames[-1] if self.frames else None

    @property
    def extent(self) -> int:
        """One past the last frame this cache describes (0 when it describes none)."""
        return (self.frames[-1] + max(1, self.interval)) if self.frames else 0

    def covers(self, frame: int) -> bool:
        if not self.frames:
            return False
        k = max(1, int(self.interval))
        lo, hi = self.frames[0], self.frames[-1]
        if not (lo <= frame <= hi + k - 1):
            return False
        # the frame is covered when a sampled key is within one stride below it
        import bisect
        i = bisect.bisect_right(self.frames, frame) - 1
        return i >= 0 and frame - self.frames[i] < k

    def coverage(self, lo: int, hi: int) -> Optional[float]:
        """Fraction of the sampled positions of ``[lo, hi)`` this cache holds (None: no stride)."""
        if hi <= lo:
            return None
        k = max(1, int(self.interval))
        expected = max(1, (hi - lo + k - 1) // k)
        have = sum(1 for f in self.frames if lo <= f < hi)
        return min(1.0, have / expected)

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "present": self.present, "convention": self.convention,
                "scale": self.scale, "interval": self.interval, "n": self.n,
                "first": self.first, "last": self.last, "extent": self.extent, "error": self.error}


# --------------------------------------------------------------------------
# per-video
# --------------------------------------------------------------------------


@dataclass
class Timeline:
    """The authoritative timeline of one cached video."""

    video_id: str = ""
    kind: str = "original"              # original | generated | anchor
    fps: float = 0.0
    claimed_frames: int = 0             # metadata total_frames / a cache's num_frames
    decoded_frames: Optional[int] = None
    cache_extent: int = 0
    n_frames: int = 0
    source: str = SOURCE_UNKNOWN
    pnr_frame: Optional[int] = None
    tools: Dict[str, ToolTimeline] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    version: str = TIMELINE_VERSION

    # -- derived ----------------------------------------------------------
    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0

    @property
    def future_frames(self) -> int:
        if self.pnr_frame is None:
            return self.n_frames
        return max(0, self.n_frames - int(self.pnr_frame))

    @property
    def future_s(self) -> float:
        return self.future_frames / self.fps if self.fps > 0 else 0.0

    @property
    def truncated(self) -> bool:
        """Does the authoritative length fall short of what the metadata claims?"""
        return bool(self.claimed_frames and self.n_frames < TRUNCATION_TOLERANCE * self.claimed_frames)

    @property
    def pnr_beyond_end(self) -> bool:
        return bool(self.pnr_frame is not None and self.n_frames and int(self.pnr_frame) >= self.n_frames)

    @property
    def trusted(self) -> bool:
        """A timeline is trusted when its length was MEASURED (decoded or from cache evidence)
        and the PNR lies inside it."""
        return self.source in (SOURCE_DECODED, SOURCE_CACHE) and not self.pnr_beyond_end and self.n_frames > 0

    def tool(self, name: str) -> ToolTimeline:
        return self.tools.get(name) or ToolTimeline(tool=name)

    def frame_status(self, tool: str, frame: int) -> str:
        """``processed`` / ``not_processed`` / ``past_end`` for one frame of one cache."""
        if self.n_frames and frame >= self.n_frames:
            return STATUS_PAST_END
        return STATUS_PROCESSED if self.tool(tool).covers(int(frame)) else STATUS_NOT_PROCESSED

    def coverage(self, tool: str, lo: int, hi: int) -> Optional[float]:
        """Fraction of ``[lo, hi)`` the cache holds, with the window CLIPPED to the real clip."""
        hi = min(int(hi), self.n_frames) if self.n_frames else int(hi)
        return self.tool(tool).coverage(int(lo), hi)

    def to_dict(self) -> Dict[str, Any]:
        return {"video_id": self.video_id, "kind": self.kind, "fps": self.fps,
                "claimed_frames": self.claimed_frames, "decoded_frames": self.decoded_frames,
                "cache_extent": self.cache_extent, "n_frames": self.n_frames, "source": self.source,
                "pnr_frame": self.pnr_frame, "duration_s": round(self.duration_s, 3),
                "future_s": round(self.future_s, 3), "truncated": self.truncated,
                "pnr_beyond_end": self.pnr_beyond_end, "trusted": self.trusted,
                "warnings": list(self.warnings), "version": self.version,
                "tools": {k: v.to_dict() for k, v in sorted(self.tools.items())}}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Timeline":
        tl = cls(video_id=str(d.get("video_id", "")), kind=str(d.get("kind", "original")),
                 fps=float(d.get("fps") or 0.0), claimed_frames=int(d.get("claimed_frames") or 0),
                 decoded_frames=(int(d["decoded_frames"]) if d.get("decoded_frames") is not None else None),
                 cache_extent=int(d.get("cache_extent") or 0), n_frames=int(d.get("n_frames") or 0),
                 source=str(d.get("source", SOURCE_UNKNOWN)),
                 pnr_frame=(int(d["pnr_frame"]) if d.get("pnr_frame") is not None else None),
                 warnings=list(d.get("warnings") or []), version=str(d.get("version", TIMELINE_VERSION)))
        for name, raw in (d.get("tools") or {}).items():
            tl.tools[name] = ToolTimeline(tool=name, present=bool(raw.get("present")),
                                          convention=str(raw.get("convention", cache_keys.CONVENTION_NATIVE)),
                                          scale=int(raw.get("scale", 1)), interval=int(raw.get("interval", 1)),
                                          frames=[], error=str(raw.get("error", "")))
        return tl


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------


def _native_frames(data: Dict[str, Any], interval: int, claimed: Optional[int]) -> Tuple[List[int], str, int]:
    """Native frame keys of one cache, after the ``cache_keys`` repair."""
    convention, scale = cache_keys.detect_convention(data, interval, claimed)
    if convention == cache_keys.CONVENTION_UNKNOWN:
        return [], convention, scale
    fixed = cache_keys.remap(data, convention, scale)
    name, keys = cache_keys._primary_map(fixed)      # noqa: SLF001 — one module, one convention
    return (sorted(set(keys)) if name else []), convention, scale


def build_tool_timeline(video_dir: Path, tool: str, claimed: Optional[int]) -> ToolTimeline:
    data = cache_io.load_tool_data(Path(video_dir), tool)
    if not data:
        return ToolTimeline(tool=tool, present=False, error="missing")
    meta = cache_io.load_tool_metadata(Path(video_dir), tool) or {}
    try:
        interval = max(1, int(meta.get("frame_interval", 1)))
    except (TypeError, ValueError):
        interval = 1
    frames, convention, scale = _native_frames(data, interval, claimed)
    tl = ToolTimeline(tool=tool, present=True, convention=convention, scale=scale,
                      interval=interval, frames=frames)
    if convention == cache_keys.CONVENTION_UNKNOWN:
        tl.error = "frame_keys_unrecognised"
    elif not frames:
        tl.error = "no_frame_keys"
    else:
        # the stride the keys themselves show wins over declared metadata (the contact and
        # scene-graph caches declare none)
        if len(frames) > 2:
            steps = {b - a for a, b in zip(frames, frames[1:])}
            if len(steps) == 1:
                tl.interval = max(1, steps.pop())
    return tl


def claimed_frames(video_dir: Optional[Path], seg_meta: Optional[Dict[str, Any]] = None,
                   dir_for: Optional[Callable[[str], Optional[Path]]] = None) -> int:
    """What the dataset and the caches SAY the clip is — kept only for the disagreement record."""
    for key in ("total_frames", "num_frames", "n_frames"):
        v = (seg_meta or {}).get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    for tool in ("object_detector", "object_tracker"):
        d = dir_for(tool) if dir_for is not None else video_dir
        if d is None:
            continue
        data = cache_io.load_tool_data(Path(d), tool)
        n = data.get("num_frames")
        if isinstance(n, (int, float)) and n > 0 and "num_frames_sampled" in data:
            return int(n)            # step-2 format: num_frames is the native (claimed) count
    return 0


def build_timeline(video_dir: Optional[Path], *, video_id: str = "", kind: str = "original",
                   seg_meta: Optional[Dict[str, Any]] = None, fps: Optional[float] = None,
                   decoded: Optional[int] = None, pnr_frame: Optional[int] = None,
                   tools: Sequence[str] = EXTENT_TOOLS,
                   dir_for: Optional[Callable[[str], Optional[Path]]] = None) -> Timeline:
    """One authoritative timeline for a cached video.

    ``decoded`` is the sequentially decoded frame count (``scripts/build_timeline_records.py``);
    when it is given it WINS, because it is the only measurement of the file itself.  Otherwise
    the caches' own extent is used, and only if there is none does the claimed count survive —
    flagged, and ``trusted`` is then False.

    ``dir_for`` resolves ONE tool to the directory holding it, for the case where a segment's
    caches are spread across several roots.  The timeline has to agree with what the reader will
    actually load: a tool resolved from an overlay root but given no timeline here has no
    processed frames, and every rule needing it stays ``unobservable`` however complete the
    overlay is.  Defaults to ``video_dir`` for every tool.
    """
    seg_meta = dict(seg_meta or {})
    tl = Timeline(video_id=video_id or (Path(video_dir).name if video_dir else ""), kind=kind)
    tl.fps = float(fps if fps is not None else (seg_meta.get("fps") or 0.0)) or 0.0
    tl.claimed_frames = claimed_frames(video_dir, seg_meta, dir_for)
    tl.decoded_frames = int(decoded) if isinstance(decoded, (int, float)) and decoded > 0 else None
    if pnr_frame is not None:
        tl.pnr_frame = int(pnr_frame)
    elif isinstance(seg_meta.get("pnr_frame_relative"), (int, float)):
        tl.pnr_frame = int(seg_meta["pnr_frame_relative"])

    for tool in tools:
        d = dir_for(tool) if dir_for is not None else video_dir
        if d is None:
            continue
        t = build_tool_timeline(Path(d), tool, tl.claimed_frames or None)
        if t.present:
            tl.tools[tool] = t
            if t.error:
                tl.warnings.append(f"{tool}: {t.error}")
    tl.cache_extent = max((t.extent for t in tl.tools.values() if not t.error), default=0)

    if tl.decoded_frames:
        tl.n_frames, tl.source = tl.decoded_frames, SOURCE_DECODED
        if tl.cache_extent and tl.cache_extent > tl.decoded_frames:
            tl.warnings.append(f"caches describe {tl.cache_extent} frames but only {tl.decoded_frames} decode")
    elif tl.cache_extent:
        tl.n_frames, tl.source = tl.cache_extent, SOURCE_CACHE
        if tl.claimed_frames and tl.cache_extent < TRUNCATION_TOLERANCE * tl.claimed_frames:
            tl.warnings.append(f"metadata claims {tl.claimed_frames} frames, the caches hold {tl.cache_extent}")
    elif tl.claimed_frames:
        tl.n_frames, tl.source = tl.claimed_frames, SOURCE_CLAIMED
        tl.warnings.append("no decoded count and no cache evidence: the length is the metadata's claim")
    else:
        tl.warnings.append("no frame count from any source")
    if tl.pnr_beyond_end:
        tl.warnings.append(f"PNR {tl.pnr_frame} is at or past the real end ({tl.n_frames}): unscorable")
    return tl


# --------------------------------------------------------------------------
# the pair
# --------------------------------------------------------------------------


@dataclass
class TimelinePair:
    """The two timelines of one scored pair plus the cross-checks between them."""

    orig: Timeline
    gen: Timeline
    issues: List[str] = field(default_factory=list)
    clipped: Dict[str, Any] = field(default_factory=dict)
    # §5a.1: eligibility is decided for BOTH sides — an anchor or a candidate whose timeline is
    # unverified or whose real future is a fraction of a second is not a thing to score over
    eligible: bool = True
    ineligible_reasons: List[str] = field(default_factory=list)

    @property
    def scorable(self) -> bool:
        return bool(self.orig.n_frames and self.gen.n_frames and not self.orig.pnr_beyond_end)

    def to_dict(self) -> Dict[str, Any]:
        return {"version": TIMELINE_VERSION, "orig": self.orig.to_dict(), "gen": self.gen.to_dict(),
                "issues": list(self.issues), "clipped": dict(self.clipped), "scorable": self.scorable,
                "eligible": self.eligible, "ineligible_reasons": list(self.ineligible_reasons)}


def validate_pair(orig: Timeline, gen: Timeline, tools: Sequence[str] = EXTENT_TOOLS) -> List[str]:
    """Cross-checks that must hold before either side's numbers mean anything."""
    issues: List[str] = []
    for tl, side in ((orig, "orig"), (gen, "gen")):
        if not tl.n_frames:
            issues.append(f"{side}: no authoritative frame count")
        if tl.source == SOURCE_CLAIMED:
            issues.append(f"{side}: length is unverified metadata ({tl.claimed_frames})")
        if tl.pnr_beyond_end:
            issues.append(f"{side}: PNR past the end of the clip")
        for tool in tools:
            t = tl.tools.get(tool)
            if t is None or not t.present:
                continue
            if t.error:
                issues.append(f"{side}:{tool}: {t.error}")
            elif tl.n_frames and t.extent > tl.n_frames * 1.05:
                issues.append(f"{side}:{tool}: describes {t.extent} frames of a {tl.n_frames}-frame clip")
    return issues


def clip_alignment(align: Any, orig: Timeline, gen: Timeline) -> Dict[str, Any]:
    """Point an ``AlignmentSpec`` at the REAL clips (§5a.1).

    The spec is mutated in place: its frame counts become the authoritative ones, never larger
    than what the evidence supports.  The record of what changed goes into the report, because a
    shortened window changes published coverage.
    """
    before = {"orig_num_frames": int(getattr(align, "orig_num_frames", 0) or 0),
              "gen_num_frames": int(getattr(align, "gen_num_frames", 0) or 0)}
    after = dict(before)
    if orig.n_frames:
        after["orig_num_frames"] = min(before["orig_num_frames"] or orig.n_frames, orig.n_frames)
        align.orig_num_frames = after["orig_num_frames"]
    if gen.n_frames:
        after["gen_num_frames"] = min(before["gen_num_frames"] or gen.n_frames, gen.n_frames)
        align.gen_num_frames = after["gen_num_frames"]
    return {"before": before, "after": after,
            "orig_source": orig.source, "gen_source": gen.source,
            "changed": before != after}


# --------------------------------------------------------------------------
# dataset-level records (written by scripts/build_timeline_records.py)
# --------------------------------------------------------------------------


def load_records(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """``{stem: {"decoded": int, "fps": float, "pnr_frame_relative": int, ...}}`` or ``{}``.

    Accepts the output of ``scripts/build_timeline_records.py`` and, for convenience, the raw
    report of ``scripts/audit_decodable_frames.py`` (whose rows carry the same fields).
    """
    if path is None or not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f) or {}
    rows: Iterable[Dict[str, Any]]
    if isinstance(data, dict) and isinstance(data.get("videos"), list):
        rows = data["videos"]
    elif isinstance(data, dict) and isinstance(data.get("timelines"), dict):
        return {str(k): dict(v) for k, v in data["timelines"].items()}
    elif isinstance(data, list):
        rows = data
    else:
        return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        stem = str(r.get("stem") or r.get("video_id") or "")
        if stem:
            out[stem] = dict(r)
    return out


def decoded_for(records: Dict[str, Dict[str, Any]], stem: str) -> Optional[int]:
    row = records.get(stem)
    if not row:
        return None
    for key in ("decoded", "decoded_frames", "n_frames"):
        v = row.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    return None
