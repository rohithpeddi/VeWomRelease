"""
``VideoView`` — one video's caches, timeline and regions (§3.1).

Layers L1-L4 run on **each video independently** (the original and every generation), so PRO
needs a per-video view where r4.0 had a per-pair one.  That is what makes L5 a comparison of two
explanations rather than a similarity, and what makes the original's own annotation rate the
paired baseline (§0.3 rule 10).

Three things this view is strict about:

* **The timeline is authoritative** (§0.2 rule 5).  Windows and exposure are laid over
  ``Timeline.n_frames``, never over ``metadata.total_frames``; ``frame_status`` — not the
  presence of a record — decides what was processed.  Deleting a cache therefore raises unknown
  mass without any record existing, which is what makes the missing-evidence invariant hold.
* **Frame keys are native.**  Every cache is read through ``scoring.cache_keys`` normalisation
  (the repo's frame-keyed caches key entries at ``index x frame_interval``; a reader that does
  not repair that reads the wrong quarter of every clip).
* **Regions are assigned once.**  Every annotated frame belongs to exactly one of ``context``,
  ``seam``, ``future`` and — on a generation — ``not_reached``, and context and seam annotations
  are reported as their own rows, never subtracted from one another.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.agentic_pro.records import (
    REGION_CONTEXT, REGION_FUTURE, REGION_NOT_REACHED, REGION_SEAM,
)
from evaluation.scoring import cache_io, cache_keys
from evaluation.scoring.timeline import (
    EXTENT_TOOLS, STATUS_NOT_PROCESSED, STATUS_PAST_END, STATUS_PROCESSED, Timeline,
    build_timeline,
)

logger = logging.getLogger(__name__)

VIDEO_VIEW_VERSION = "agentic_pro_video_v1"

KIND_ORIGINAL = "original"
KIND_GENERATED = "generated"

#: every cache a PRO rule, window or pre-check may READ.
#:
#: `timeline.EXTENT_TOOLS` covers the eight caches the r4 evaluator reads, and `build_timeline`
#: builds a per-tool extent only for the tools it is given.  PRO's rules additionally require
#: `motion_estimator`, `vitpose_poses`, `optical_flow_estimator` and the windowed material
#: classifier — and a tool with no timeline has no processed frames, so every rule needing one was
#: permanently `unobservable` and its category's coverage was pinned at zero whatever the caches
#: held.  The timeline has to be asked about every channel the evaluator actually reads.
PRO_TOOLS: Tuple[str, ...] = tuple(sorted(set(EXTENT_TOOLS) | {
    "motion_estimator", "point_tracker", "vitpose_poses", "optical_flow_estimator",
    "material_classifier_windows", "clip_extractor", "vbench_consistency",
}))


@dataclass
class VideoView:
    """Everything L1-L4 may read about ONE video."""

    stem: str
    video_id: str
    cache_dir: Path
    kind: str = KIND_ORIGINAL
    fps: float = 30.0
    pnr_frame: int = 0
    seam_s: float = 0.5
    video_path: Optional[Path] = None
    timeline: Optional[Timeline] = None
    #: further roots holding THIS video's caches, searched after `cache_dir`, in order.
    overlay_dirs: Tuple[Path, ...] = ()
    _cache: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _meta: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)
    _tool_dir: Dict[str, Optional[Path]] = field(default_factory=dict, repr=False)
    frame_keys_report: Dict[str, Dict[str, Any]] = field(default_factory=dict, repr=False)

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def build(cls, stem: str, video_id: str, cache_dir: Path, *, kind: str = KIND_ORIGINAL,
              fps: float = 30.0, pnr_frame: int = 0, seam_s: float = 0.5,
              video_path: Optional[Path] = None,
              timeline_records: Optional[Dict[str, Dict[str, Any]]] = None,
              seg_meta: Optional[Dict[str, Any]] = None,
              overlay_dirs: Sequence[Path] = ()) -> "VideoView":
        view = cls(stem=stem, video_id=video_id, cache_dir=Path(cache_dir), kind=kind, fps=float(fps),
                   pnr_frame=int(pnr_frame), seam_s=float(seam_s), video_path=video_path,
                   overlay_dirs=tuple(Path(d) for d in (overlay_dirs or ())))
        decoded = None
        if timeline_records:
            rec = timeline_records.get(video_id) or timeline_records.get(str(video_id))
            if isinstance(rec, dict):
                decoded = rec.get("decoded_frames") or rec.get("frames")
        # the timeline is built through the SAME resolution the readers use: a tool found only in
        # an overlay but given no timeline here would have no processed frames, and every rule
        # needing it would stay `unobservable` with the cache sitting right there.
        view.timeline = build_timeline(Path(cache_dir), video_id=video_id, kind=kind,
                                       decoded=decoded, seg_meta=seg_meta, fps=float(fps),
                                       pnr_frame=int(pnr_frame), tools=PRO_TOOLS,
                                       dir_for=view.dir_for)
        return view

    # -- caches -------------------------------------------------------------------------------
    def dir_for(self, tool: str) -> Optional[Path]:
        """Which directory holds ``tool`` for this video: ``cache_dir`` first, then the overlays.

        A segment's caches are spread across roots on this project — the core tools were written
        by one run and `frame_captioner` / `material_classifier` / `scene_graph_builder_vlm` by
        another, while `vjepa2_extractor` and the `vbench_*` family exist only in the first.
        Resolution is therefore a UNION per tool and not a choice of root; picking one root
        wholesale drops whatever the other one holds.

        Returns ``cache_dir`` when no root has the tool, so a missing cache still reports against
        the primary rather than vanishing.
        """
        if tool in self._tool_dir:
            return self._tool_dir[tool]
        found: Optional[Path] = None
        for d in (self.cache_dir,) + tuple(self.overlay_dirs):
            if d is not None and (Path(d) / f"{tool}.json").exists():
                found = Path(d)
                break
        self._tool_dir[tool] = found if found is not None else self.cache_dir
        return self._tool_dir[tool]

    def cache_sources(self) -> Dict[str, str]:
        """Per tool, the root it was actually read from — provenance for the report.

        Only tools that resolved somewhere are listed, and only when overlays are in play; with a
        single root there is nothing to disambiguate.
        """
        if not self.overlay_dirs:
            return {}
        out: Dict[str, str] = {}
        for tool in PRO_TOOLS:
            d = self.dir_for(tool)
            if d is not None and (Path(d) / f"{tool}.json").exists():
                out[tool] = str(d)
        return out

    def meta(self, tool: str) -> Dict[str, Any]:
        if tool not in self._meta:
            self._meta[tool] = cache_io.load_tool_metadata(self.dir_for(tool), tool)
        return self._meta[tool]

    def interval(self, tool: str) -> int:
        try:
            return max(1, int(self.meta(tool).get("frame_interval", 1)))
        except (TypeError, ValueError):
            return 1

    def cache(self, tool: str) -> Dict[str, Any]:
        """A tool cache with NATIVE frame keys, or ``{}`` when it is missing.

        A cache whose key convention cannot be recognised is returned as an ``error`` dict rather
        than read verbatim: mis-keyed evidence must not be scored as if it were measured.
        """
        if tool in self._cache:
            return self._cache[tool]
        data = cache_io.load_tool_data(self.dir_for(tool), tool)
        if isinstance(data, dict) and data:
            native = self.n_frames or None
            convention, scale = cache_keys.detect_convention(data, self.interval(tool), native)
            self.frame_keys_report[tool] = {"convention": convention, "scale": scale}
            if convention == cache_keys.CONVENTION_UNKNOWN:
                data = {"error": f"frame_keys_unrecognised: cannot map {tool} keys onto native frames"}
            else:
                data = cache_keys.remap(data, convention, scale)
        self._cache[tool] = data or {}
        return self._cache[tool]

    def has(self, tool: str) -> bool:
        d = self.cache(tool)
        return bool(d) and not d.get("error")

    # -- timeline -----------------------------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return int(getattr(self.timeline, "n_frames", 0) or 0)

    def frame_status(self, tool: str, frame: int) -> str:
        if self.timeline is None:
            return STATUS_PROCESSED
        return self.timeline.frame_status(tool, int(frame))

    def processed(self, tool: str, frame: int) -> bool:
        return self.frame_status(tool, frame) == STATUS_PROCESSED

    def keyed(self, tool: str) -> bool:
        """Does the timeline have PER-FRAME keys for this tool?

        `vitpose_poses`, `motion_estimator`, `optical_flow_estimator` and `clip_extractor` write
        payloads that are not frame-indexed maps, so `build_tool_timeline` records them as
        ``no_frame_keys`` and they have no extent to test a span against.
        """
        tt = getattr(self.timeline, "tools", {}).get(tool) if self.timeline else None
        return bool(tt and tt.frames)

    def span_processed(self, tool: str, lo: int, hi: int, min_fraction: float = 0.9) -> bool:
        """Did ``tool`` look at (this fraction of) ``[lo, hi]``?  A rule's ``requires`` asks this,
        and an unmet requirement makes the instance ``unobservable`` — never ``implausible``.

        ``min_fraction`` is below 1.0 on purpose.  ``Timeline.n_frames`` is the maximum over every
        tool and ``ToolTimeline.extent`` rounds up by one sampling stride, so a coarse cache can
        push the clip's length a few frames past a fine one's last key; demanding EVERY frame then
        turned 1.3% of missing tail into a rule that could not look at all.  The uncovered cells
        remain unknown mass in the exposure, which is where that penalty belongs.

        A cache the timeline cannot key has no extent to measure: its PRESENCE is the only signal
        available, and the per-instance uncertainty is carried by the rule's own findings.
        """
        frames = [f for f in range(int(lo), int(hi) + 1)]
        if not frames:
            return False
        if not self.keyed(tool):
            return self.has(tool)
        ok = sum(1 for f in frames if self.processed(tool, f))
        return (ok / len(frames)) >= min_fraction

    def coverage(self, tool: str, lo: int, hi: int) -> float:
        frames = list(range(int(lo), int(hi) + 1))
        if not frames:
            return 0.0
        return sum(1 for f in frames if self.processed(tool, f)) / len(frames)

    # -- regions ------------------------------------------------------------------------------
    @property
    def seam_frames(self) -> int:
        return int(round(self.seam_s * max(self.fps, 1e-6)))

    def region_of(self, frame: int, *, gen_end_frame: Optional[int] = None) -> str:
        """Exactly one region per annotated frame (§3.1).

        ``not_reached`` exists on the ORIGINAL side only: it is the part of the reference horizon
        the generation never reached, and everything the original does there is something the
        generation observably did not do.
        """
        f = int(frame)
        if gen_end_frame is not None and f > int(gen_end_frame):
            return REGION_NOT_REACHED
        if f < self.pnr_frame:
            return REGION_CONTEXT
        if self.kind == KIND_GENERATED and f < self.pnr_frame + self.seam_frames:
            return REGION_SEAM
        return REGION_FUTURE

    def region_span(self, region: str) -> Tuple[int, int]:
        """``(lo, hi)`` inclusive on this video's own clock; ``(0, -1)`` when the region is empty."""
        last = max(0, self.n_frames - 1)
        if region == REGION_CONTEXT:
            return (0, self.pnr_frame - 1) if self.pnr_frame > 0 else (0, -1)
        if region == REGION_SEAM:
            if self.kind != KIND_GENERATED:
                return (0, -1)
            return (self.pnr_frame, min(last, self.pnr_frame + self.seam_frames - 1))
        if region == REGION_FUTURE:
            lo = self.pnr_frame + (self.seam_frames if self.kind == KIND_GENERATED else 0)
            return (lo, last) if lo <= last else (0, -1)
        return (0, -1)

    @property
    def annotatable(self) -> Tuple[int, int]:
        """The span L1 and L2 may look at: seam + future on a generation, future on an original."""
        lo = self.pnr_frame + (self.seam_frames if self.kind == KIND_GENERATED else 0)
        return (lo, max(lo - 1, self.n_frames - 1))

    def t(self, frame: int) -> float:
        return float(frame) / max(self.fps, 1e-6)

    def f(self, seconds: float) -> int:
        return int(round(float(seconds) * max(self.fps, 1e-6)))

    # -- geometry -----------------------------------------------------------------------------
    def geometry(self) -> Tuple[float, float]:
        for tool in ("object_tracker", "object_detector", "spatial_relation"):
            m = self.meta(tool)
            w, h = m.get("width"), m.get("height")
            if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
                return float(w), float(h)
        return 1920.0, 1080.0

    def describe(self) -> Dict[str, Any]:
        return {"stem": self.stem, "video_id": self.video_id, "kind": self.kind,
                "fps": self.fps, "pnr_frame": self.pnr_frame, "n_frames": self.n_frames,
                "annotatable": list(self.annotatable),
                "timeline": self.timeline.to_dict() if self.timeline is not None else None,
                "frame_keys": dict(self.frame_keys_report), "version": VIDEO_VIEW_VERSION}


def sampled_frames(view: VideoView, lo: int, hi: int, stride: int = 1) -> List[int]:
    """The frames the EXPOSURE is laid over: every sampled frame of the region on the timeline,
    processed or not (§8.1).  Reading these from the caches instead would make the exposure shrink
    whenever a cache went missing, and a rate whose denominator shrinks with the evidence is not a
    rate."""
    lo, hi = int(lo), int(hi)
    if hi < lo:
        return []
    return list(range(lo, min(hi, max(0, view.n_frames - 1)) + 1, max(1, int(stride))))


def horizon_frames(orig: VideoView, orig_future_s: float) -> Tuple[int, int]:
    """``H_ref`` — the original's real future on its own clock (§3.1).

    ``[pnr + seam_s, pnr + orig_future_s]``.  The generation is judged against everything the
    original did here, including the part it never reached.
    """
    lo = orig.pnr_frame + orig.f(orig.seam_s)
    hi = min(max(0, orig.n_frames - 1), orig.pnr_frame + orig.f(orig_future_s))
    return (lo, hi)
