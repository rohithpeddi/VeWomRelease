"""
Focal-actor identity (setup/AGENTIC_EVALUATION.md §5a.2, r4.0).

The fifteenth review measured the cost of not having this.  ``end_pose_agreement`` compares the
posture the focal actor ENDS in; on OOPS 8714 the original and the original RE-ENCODED select
different members of the crowd (``man_18`` vs ``man_22``), so the check's own ceiling is 0.32 and
a real difference — a crash versus an upright landing — cannot be distinguished from a tracker
coin-flip.  Every outcome metric that names an actor inherits that ceiling.

So identity is resolved ONCE, in Phase A, on the original, and frozen:

``select_actor``  builds an :class:`ActorSpec` from the original's tracks: the track, the labels
                  it may be called by, a reference frame and box, a small vector of grounded cues
                  (size, aspect, position, motion energy, contact partners, colour when the
                  ``instance_appearance`` cache exists) and — the part that matters — the MARGIN
                  between the best candidate and the runner-up.  Below ``min_margin`` the spec is
                  ``ambiguous``: the segment says so instead of picking.

``match_actor``   matches that spec into another video (the ceiling, a floor, a candidate) by the
                  same cues rather than by track id or by "largest track", and reports its own
                  margin.  An ambiguous match is missing evidence, never a score.

Both are deterministic functions of caches; ``IDENTITY_VERSION`` enters ``evaluator_version``.

The acceptance criterion this module exists to satisfy (§5a.2): the same actor is selected across
re-encoding, resizing and sampling changes.  ``evaluation/tests/test_agentic_v4.py`` asserts it on
perturbed caches.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.scoring.common import canonical_label, norm_label

logger = logging.getLogger(__name__)

IDENTITY_VERSION = "actor_identity_v1"

ACTOR_RESOLVED = "resolved"
ACTOR_AMBIGUOUS = "ambiguous"
ACTOR_ABSENT = "absent"

MATCH_MATCHED = "matched"
MATCH_AMBIGUOUS = "ambiguous"
MATCH_ABSENT = "absent"

#: default focal classes, used when the Planner named no reference-fidelity subject
DEFAULT_FOCAL = ("person", "hand")

#: how much more an actor's MOVEMENT counts than its size when selecting it (see ``salience``)
MOTION_WEIGHT = 2.0

DEFAULTS: Dict[str, Any] = {
    "actor_min_track_frames": 3,
    "actor_min_margin": 0.15,        # (best - second) / best below this -> ambiguous
    "actor_min_match_score": 0.45,   # a best candidate below this is no match at all
    "actor_cue_weights": {           # must sum to 1 (normalised anyway)
        "label": 0.20, "size": 0.20, "aspect": 0.15, "position": 0.15,
        "motion": 0.15, "partners": 0.10, "colour": 0.05,
    },
    "actor_size_scale": 0.60,        # |log area ratio| that costs one e-fold of similarity
    "actor_aspect_scale": 0.50,
    "actor_position_scale": 0.35,    # distance in frame widths
    "actor_motion_scale": 0.50,
    "end_pose_tail_s": 0.2,          # §5a.6: "how it ended" is a moment, measured in seconds
    "actor_end_min_samples": 3,      # fewer boxes in the tail = not enough endpoint evidence
}


def _cfg(cfg: Optional[Dict[str, Any]], key: str) -> Any:
    return (cfg or {}).get(key, DEFAULTS[key])


# --------------------------------------------------------------------------
# tracks
# --------------------------------------------------------------------------


@dataclass
class TrackView:
    """One tracker trajectory reduced to what identity needs."""

    tid: str
    label: str
    cls: str
    frames: List[int] = field(default_factory=list)
    boxes: List[List[float]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.frames)

    def centre(self, i: int) -> Tuple[float, float]:
        b = self.boxes[i]
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    def mean_area(self) -> float:
        return sum((b[2] - b[0]) * (b[3] - b[1]) for b in self.boxes) / max(1, self.n)

    def displacement(self) -> float:
        if self.n < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.centre(0), self.centre(self.n - 1)
        return math.hypot(x1 - x0, y1 - y0)

    def path_length(self) -> float:
        total = 0.0
        for i in range(1, self.n):
            (x0, y0), (x1, y1) = self.centre(i - 1), self.centre(i)
            total += math.hypot(x1 - x0, y1 - y0)
        return total


def extract_tracks(tracker_data: Dict[str, Any], lo: int, hi: int,
                   min_frames: int = 3) -> List[TrackView]:
    """Tracks with at least ``min_frames`` visible boxes inside ``[lo, hi)``, longest first."""
    out: List[TrackView] = []
    for tid, tr in ((tracker_data or {}).get("tracks") or {}).items():
        if not isinstance(tr, dict):
            continue
        label = str(tr.get("label") or tid)
        t = TrackView(tid=str(tid), label=label, cls=canonical_label(norm_label(label)))
        pts = []
        for pt in tr.get("trajectory") or []:
            if not isinstance(pt, dict) or pt.get("bbox") is None or not pt.get("visible", True):
                continue
            f = pt.get("frame")
            if not isinstance(f, (int, float)) or not (lo <= int(f) < hi):
                continue
            b = [float(v) for v in pt["bbox"][:4]]
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            pts.append((int(f), b))
        if len(pts) < max(1, int(min_frames)):
            continue
        pts.sort(key=lambda p: p[0])
        t.frames = [p[0] for p in pts]
        t.boxes = [p[1] for p in pts]
        out.append(t)
    out.sort(key=lambda t: (-t.mean_area(), t.tid))
    return out


def frame_size(tracks: Sequence[TrackView], meta: Optional[Dict[str, Any]] = None) -> Tuple[float, float]:
    w, h = (meta or {}).get("width"), (meta or {}).get("height")
    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        return float(w), float(h)
    xs = [b[2] for t in tracks for b in t.boxes] or [1.0]
    ys = [b[3] for t in tracks for b in t.boxes] or [1.0]
    return float(max(xs)), float(max(ys))


# --------------------------------------------------------------------------
# cues
# --------------------------------------------------------------------------


@dataclass
class ActorCues:
    """Scale-free description of a track: everything is normalised by the frame."""

    cls: str = ""
    area_frac: float = 0.0            # mean box area / frame area
    log_aspect: float = 0.0           # median log(w/h)
    centre_x: float = 0.5             # mean, in frame widths
    centre_y: float = 0.5
    bottom: float = 1.0               # mean y1 / H
    motion: float = 0.0               # path length in frame widths
    net_motion: float = 0.0           # first-to-last displacement in frame widths
    partners: List[str] = field(default_factory=list)   # canonical classes it touches
    colour: Optional[List[float]] = None                # mean CIE L*a*b*, when available
    span_frac: float = 0.0            # fraction of the window the track is visible in

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("area_frac", "log_aspect", "centre_x", "centre_y", "bottom", "motion", "net_motion", "span_frac"):
            d[k] = round(float(d[k]), 4)
        return d

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ActorCues":
        d = dict(d or {})
        colour = d.get("colour")
        return cls(cls=str(d.get("cls", "")), area_frac=float(d.get("area_frac") or 0.0),
                   log_aspect=float(d.get("log_aspect") or 0.0), centre_x=float(d.get("centre_x") or 0.5),
                   centre_y=float(d.get("centre_y") or 0.5), bottom=float(d.get("bottom") or 1.0),
                   motion=float(d.get("motion") or 0.0), net_motion=float(d.get("net_motion") or 0.0),
                   partners=[str(p) for p in (d.get("partners") or [])],
                   colour=[float(v) for v in colour] if colour else None,
                   span_frac=float(d.get("span_frac") or 0.0))


def _median(xs: Sequence[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


#: parsed contact pairs per contacts dict: id -> (the dict itself, its event list, parsed).  The
#: dict is held so its id cannot be reused while the entry lives; a changed event list re-parses.
_PAIRS_CACHE: Dict[int, Tuple[Any, Any, List[Tuple[frozenset, Tuple[str, ...]]]]] = {}
_PAIRS_CACHE_MAX = 64
_PAIRS_LOCK = threading.Lock()


def _parsed_pairs(contacts: Dict[str, Any]) -> List[Tuple[frozenset, Tuple[str, ...]]]:
    """[(keys = raw names | canonical classes, canonical classes in pair order)] per event."""
    events = contacts.get("contact_events") or []
    hit = _PAIRS_CACHE.get(id(contacts))
    if hit is not None and hit[0] is contacts and hit[1] is events:
        return hit[2]
    parsed: List[Tuple[frozenset, Tuple[str, ...]]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        pair = ev.get("pair") or ev.get("objects") or []
        if isinstance(pair, str):
            pair = pair.split("__")
        pair = [str(p) for p in pair]
        canon = tuple(canonical_label(norm_label(p)) for p in pair)
        parsed.append((frozenset(pair) | frozenset(canon), canon))
    with _PAIRS_LOCK:
        while len(_PAIRS_CACHE) >= _PAIRS_CACHE_MAX:
            _PAIRS_CACHE.pop(next(iter(_PAIRS_CACHE)), None)
        _PAIRS_CACHE[id(contacts)] = (contacts, events, parsed)
    return parsed


def contact_partners(contacts: Optional[Dict[str, Any]], track: TrackView) -> List[str]:
    """Canonical classes the track is recorded in contact with (order-free, de-duplicated)."""
    if not isinstance(contacts, dict):
        return []
    names = {track.tid, track.label, track.cls}
    out = set()
    for keys, canon in _parsed_pairs(contacts):
        if names.isdisjoint(keys):
            continue
        for c in canon:
            if c and c not in names and c != track.cls:
                out.add(c)
    return sorted(out)


def appearance_colour(appearance: Optional[Dict[str, Any]], tid: str) -> Optional[List[float]]:
    rows = (appearance or {}).get("tracks")
    row = rows.get(tid) if isinstance(rows, dict) else None
    lab = (row or {}).get("lab_mean") if isinstance(row, dict) else None
    if not lab:
        return None
    n = len(lab)
    return [sum(float(v[i]) for v in lab) / n for i in range(3)] if n else None


def terminal_posture(track: TrackView, w: float, h: float, *, fps: float = 0.0, tail_s: float = 0.2,
                     min_samples: int = 3) -> Tuple[str, Dict[str, Any]]:
    """The posture the track ENDS in, from its last ``tail_s`` seconds (§5a.6 finding).

    ``ActorCues.log_aspect`` is the median over the WHOLE compared window, so a fall in the last
    fifth of a clip is averaged away by the four fifths that came before it — eight upright frames
    followed by two flat ones "end upright", which is the opposite of what the predicate asks.
    "How it ended" is a moment, so the tail is in SECONDS, and it needs ``min_samples`` boxes
    inside it: fewer is not enough endpoint evidence and the answer is ``unknown``, which makes
    the predicate unknown rather than false.
    """
    from evaluation.scoring.axis_e_relational import posture as posture_of

    detail: Dict[str, Any] = {"tail_s": tail_s, "min_samples": min_samples}
    if track.n == 0 or h <= 0:
        detail["reason"] = "no boxes"
        return "unknown", detail
    last = track.frames[-1]
    span = max(1, int(round(float(tail_s) * float(fps)))) if fps > 0 else max(1, min_samples)
    idx = [i for i, f in enumerate(track.frames) if f > last - span]
    if len(idx) < min_samples:
        # widen to the last `min_samples` boxes, but only when they still sit near the end
        idx = list(range(max(0, track.n - min_samples), track.n))
        detail["widened"] = True
    if len(idx) < min_samples:
        detail["reason"] = f"only {len(idx)} box(es) in the end window"
        return "unknown", detail
    aspects = [math.log(max(1e-6, (track.boxes[i][2] - track.boxes[i][0]))
                        / max(1e-6, (track.boxes[i][3] - track.boxes[i][1]))) for i in idx]
    bottoms = [track.boxes[i][3] / h for i in idx]
    heights = [(track.boxes[i][3] - track.boxes[i][1]) / h for i in idx]
    descriptor = {"log_aspect": _median(aspects), "bottom_frac": _median(bottoms),
                  "height_frac": _median(heights)}
    detail.update({"n_samples": len(idx), "frames": [track.frames[i] for i in idx],
                   **{k: round(v, 4) for k, v in descriptor.items()}})
    return posture_of(descriptor), detail


def cues_of(track: TrackView, w: float, h: float, window: Tuple[int, int],
            contacts: Optional[Dict[str, Any]] = None,
            appearance: Optional[Dict[str, Any]] = None) -> ActorCues:
    area = max(1.0, w * h)
    lo, hi = window
    span = max(1, hi - lo)
    return ActorCues(
        cls=track.cls,
        area_frac=track.mean_area() / area,
        log_aspect=_median([math.log(max(1e-6, (b[2] - b[0])) / max(1e-6, (b[3] - b[1]))) for b in track.boxes]),
        centre_x=sum(track.centre(i)[0] for i in range(track.n)) / max(1, track.n) / max(1.0, w),
        centre_y=sum(track.centre(i)[1] for i in range(track.n)) / max(1, track.n) / max(1.0, h),
        bottom=sum(b[3] for b in track.boxes) / max(1, track.n) / max(1.0, h),
        motion=track.path_length() / max(1.0, w),
        net_motion=track.displacement() / max(1.0, w),
        partners=contact_partners(contacts, track),
        colour=appearance_colour(appearance, track.tid),
        span_frac=min(1.0, track.n * max(1, (track.frames[-1] - track.frames[0]) // max(1, track.n - 1) if track.n > 1 else 1) / span),
    )


# --------------------------------------------------------------------------
# the spec and the match
# --------------------------------------------------------------------------


@dataclass
class ActorSpec:
    """The frozen answer to "which object is the actor of this segment?"."""

    segment: str = ""
    status: str = ACTOR_ABSENT
    track_id: str = ""
    label: str = ""
    labels: List[str] = field(default_factory=list)      # canonical classes accepted as this actor
    reference_frame: Optional[int] = None
    box: Optional[List[float]] = None                    # the reference crop, in the original's pixels
    cues: ActorCues = field(default_factory=ActorCues)
    window: Tuple[int, int] = (0, 0)
    margin: float = 0.0
    salience: float = 0.0
    candidates: List[Dict[str, Any]] = field(default_factory=list)   # the runners-up, for the record
    reason: str = ""
    # §5a.6 finding: the posture the actor ENDS in, over a tail in seconds — never the median of
    # the whole window, which averages the ending away
    end_posture: str = "unknown"
    end_posture_detail: Dict[str, Any] = field(default_factory=dict)
    version: str = IDENTITY_VERSION

    @property
    def resolved(self) -> bool:
        return self.status == ACTOR_RESOLVED

    def digest(self) -> Dict[str, Any]:
        """The part that rides in a check's ``params`` (and therefore in the agenda hash)."""
        return {"status": self.status, "track_id": self.track_id, "labels": list(self.labels),
                "cls": self.cues.cls, "end_posture": self.end_posture, "version": self.version}

    def to_dict(self) -> Dict[str, Any]:
        return {"segment": self.segment, "status": self.status, "track_id": self.track_id,
                "label": self.label, "labels": list(self.labels), "reference_frame": self.reference_frame,
                "box": list(self.box) if self.box else None, "cues": self.cues.to_dict(),
                "window": list(self.window), "margin": round(float(self.margin), 4),
                "salience": round(float(self.salience), 4), "candidates": self.candidates[:5],
                "reason": self.reason, "end_posture": self.end_posture,
                "end_posture_detail": dict(self.end_posture_detail), "version": self.version}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ActorSpec":
        d = dict(d or {})
        win = d.get("window") or (0, 0)
        return cls(segment=str(d.get("segment", "")), status=str(d.get("status", ACTOR_ABSENT)),
                   track_id=str(d.get("track_id", "")), label=str(d.get("label", "")),
                   labels=[str(x) for x in (d.get("labels") or [])],
                   reference_frame=(int(d["reference_frame"]) if d.get("reference_frame") is not None else None),
                   box=[float(v) for v in d["box"]] if d.get("box") else None,
                   cues=ActorCues.from_dict(d.get("cues")), window=(int(win[0]), int(win[1])),
                   margin=float(d.get("margin") or 0.0), salience=float(d.get("salience") or 0.0),
                   candidates=list(d.get("candidates") or []), reason=str(d.get("reason", "")),
                   end_posture=str(d.get("end_posture", "unknown")),
                   end_posture_detail=dict(d.get("end_posture_detail") or {}),
                   version=str(d.get("version", IDENTITY_VERSION)))


@dataclass
class ActorMatch:
    """The actor of the spec, found (or not) in another video."""

    status: str = MATCH_ABSENT
    track_id: str = ""
    label: str = ""
    score: float = 0.0
    margin: float = 0.0
    per_cue: Dict[str, float] = field(default_factory=dict)
    runner_up: str = ""
    reason: str = ""
    version: str = IDENTITY_VERSION

    @property
    def matched(self) -> bool:
        return self.status == MATCH_MATCHED

    def to_dict(self) -> Dict[str, Any]:
        return {"status": self.status, "track_id": self.track_id, "label": self.label,
                "score": round(float(self.score), 4), "margin": round(float(self.margin), 4),
                "per_cue": {k: round(float(v), 3) for k, v in self.per_cue.items()},
                "runner_up": self.runner_up, "reason": self.reason, "version": self.version}


def _exp_sim(delta: float, scale: float) -> float:
    return math.exp(-abs(float(delta)) / max(1e-6, float(scale)))


def label_similarity(a: str, b: str) -> float:
    """1 for the same canonical class, 0.5 when one class's tokens contain the other's, else 0."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    return 0.5 if (ta & tb) else 0.0


def salience(cues: ActorCues, focal: Sequence[str]) -> float:
    """How much this track behaves like the ACTOR of the clip.

    Area alone picks the bystander nearest the camera — the 8714 failure, where the largest
    ``person`` track is a spectator at the bottom of the frame.  Size enters as a FOURTH root
    (as it does for the axis-M track weights: a large object matters more, but not proportionally
    more), motion enters with weight ``motion_weight`` (2.0), and a track that is visible for only
    part of the window is discounted.  A static object therefore has to be far larger than a
    moving one to win, and two tracks that are alike in both come out ambiguous rather than
    arbitrarily ordered.
    """
    lbl = max((label_similarity(cues.cls, f) for f in focal), default=0.0) if focal else 0.5
    return float(lbl * max(0.0, cues.area_frac) ** 0.25
                 * (1.0 + MOTION_WEIGHT * cues.motion) * (0.5 + 0.5 * cues.span_frac))


def select_actor(tracker_data: Dict[str, Any], window: Tuple[int, int], focal_labels: Sequence[str],
                 *, segment: str = "", meta: Optional[Dict[str, Any]] = None,
                 contacts: Optional[Dict[str, Any]] = None, appearance: Optional[Dict[str, Any]] = None,
                 cfg: Optional[Dict[str, Any]] = None, fps: float = 0.0,
                 tail_s: float = 0.2) -> ActorSpec:
    """Freeze the focal actor of a segment from the original's own evidence (§5a.2)."""
    lo, hi = int(window[0]), int(window[1])
    focal = [canonical_label(norm_label(f)) for f in (focal_labels or DEFAULT_FOCAL) if f]
    spec = ActorSpec(segment=segment, window=(lo, hi), labels=sorted({f for f in focal if f}))
    tracks = extract_tracks(tracker_data, lo, hi, int(_cfg(cfg, "actor_min_track_frames")))
    if not tracks:
        spec.reason = "no tracks in the window"
        return spec
    w, h = frame_size(tracks, meta)
    from evaluation.scoring.axis_m_artefacts import is_background

    scored: List[Tuple[float, TrackView, ActorCues]] = []
    skipped_background: List[str] = []
    for t in tracks:
        # a surface is never the actor, however focal the Planner's subject list makes it: on a
        # kitchen segment `counter` and `cutting board` are named subjects, and the ground fills
        # most of an OOPS frame. They are what the actor acts ON.
        if is_background(t.label):
            skipped_background.append(t.tid)
            continue
        c = cues_of(t, w, h, (lo, hi), contacts, appearance)
        s = salience(c, focal)
        if s > 0:
            scored.append((s, t, c))
    if not scored:
        spec.reason = (f"no track of the focal classes {focal} in the window"
                       + (f" (skipped {len(skipped_background)} background surfaces)" if skipped_background else ""))
        return spec
    scored.sort(key=lambda x: (-x[0], x[1].tid))
    best_s, best_t, best_c = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    spec.track_id, spec.label, spec.cues, spec.salience = best_t.tid, best_t.label, best_c, best_s
    spec.reference_frame = best_t.frames[best_t.n // 2]
    spec.box = list(best_t.boxes[best_t.n // 2])
    spec.labels = sorted(set(spec.labels) | {best_c.cls})
    spec.margin = (best_s - second) / best_s if best_s > 0 else 0.0
    spec.candidates = [{"track": t.tid, "label": t.label, "salience": round(s, 4),
                        "area_frac": round(c.area_frac, 4), "motion": round(c.motion, 4)}
                       for s, t, c in scored[:5]]
    spec.end_posture, spec.end_posture_detail = terminal_posture(
        best_t, w, h, fps=fps, tail_s=tail_s, min_samples=int(_cfg(cfg, "actor_end_min_samples")))
    if spec.margin < float(_cfg(cfg, "actor_min_margin")):
        spec.status = ACTOR_AMBIGUOUS
        spec.reason = (f"two tracks are equally actor-like (margin {spec.margin:.2f} < "
                       f"{float(_cfg(cfg, 'actor_min_margin')):.2f}): {spec.candidates[:2]}")
    else:
        spec.status = ACTOR_RESOLVED
        spec.reason = f"salience {best_s:.3f}, margin {spec.margin:.2f}"
    return spec


def _cue_scores(spec_cues: ActorCues, other: ActorCues, cfg: Optional[Dict[str, Any]]) -> Dict[str, float]:
    partners_a, partners_b = set(spec_cues.partners), set(other.partners)
    if partners_a or partners_b:
        partners = len(partners_a & partners_b) / max(1, len(partners_a | partners_b))
    else:
        partners = 0.5                                 # neither side has contact evidence: neutral
    if spec_cues.colour and other.colour:
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(spec_cues.colour, other.colour)))
        colour = _exp_sim(d, 25.0)
    else:
        colour = 0.5
    return {
        "label": label_similarity(spec_cues.cls, other.cls),
        "size": _exp_sim(math.log(max(1e-6, other.area_frac) / max(1e-6, spec_cues.area_frac)),
                         float(_cfg(cfg, "actor_size_scale"))),
        "aspect": _exp_sim(other.log_aspect - spec_cues.log_aspect, float(_cfg(cfg, "actor_aspect_scale"))),
        "position": _exp_sim(math.hypot(other.centre_x - spec_cues.centre_x, other.centre_y - spec_cues.centre_y),
                             float(_cfg(cfg, "actor_position_scale"))),
        "motion": _exp_sim(other.motion - spec_cues.motion, float(_cfg(cfg, "actor_motion_scale"))),
        "partners": partners,
        "colour": colour,
    }


def match_actor(spec: ActorSpec, tracker_data: Dict[str, Any], window: Tuple[int, int], *,
                meta: Optional[Dict[str, Any]] = None, contacts: Optional[Dict[str, Any]] = None,
                appearance: Optional[Dict[str, Any]] = None,
                cfg: Optional[Dict[str, Any]] = None) -> ActorMatch:
    """Find the spec's actor in another video by cues, with an explicit ambiguity verdict."""
    m = ActorMatch()
    if not spec.resolved:
        m.reason = f"actor spec is {spec.status}"
        return m
    lo, hi = int(window[0]), int(window[1])
    from evaluation.scoring.axis_m_artefacts import is_background

    tracks = [t for t in extract_tracks(tracker_data, lo, hi, int(_cfg(cfg, "actor_min_track_frames")))
              if not is_background(t.label)]
    if not tracks:
        m.reason = "no tracks in the window"
        return m
    w, h = frame_size(tracks, meta)
    weights = dict(_cfg(cfg, "actor_cue_weights"))
    wsum = sum(float(v) for v in weights.values()) or 1.0
    ranked: List[Tuple[float, TrackView, Dict[str, float]]] = []
    for t in tracks:
        c = cues_of(t, w, h, (lo, hi), contacts, appearance)
        per = _cue_scores(spec.cues, c, cfg)
        if per["label"] <= 0.0:
            continue                                   # a different class is never the same actor
        score = sum(float(weights.get(k, 0.0)) * v for k, v in per.items()) / wsum
        ranked.append((score, t, per))
    if not ranked:
        m.reason = f"no track of class {spec.cues.cls} in the window"
        return m
    ranked.sort(key=lambda x: (-x[0], x[1].tid))
    best, t_best, per_best = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    m.track_id, m.label, m.score, m.per_cue = t_best.tid, t_best.label, best, per_best
    m.runner_up = ranked[1][1].tid if len(ranked) > 1 else ""
    m.margin = (best - second) / best if best > 0 else 1.0
    if best < float(_cfg(cfg, "actor_min_match_score")):
        m.status, m.reason = MATCH_ABSENT, f"best candidate scores {best:.2f}, below the match floor"
    elif m.margin < float(_cfg(cfg, "actor_min_margin")):
        m.status, m.reason = MATCH_AMBIGUOUS, (
            f"{t_best.tid} and {m.runner_up} are equally close (margin {m.margin:.2f})")
    else:
        m.status, m.reason = MATCH_MATCHED, f"score {best:.2f}, margin {m.margin:.2f}"
    return m


def required_labels(spec: ActorSpec) -> List[str]:
    """Classes a detection vocabulary must contain for this actor to be findable (§5a.2).

    Handed to ``run_tools --discovery-union-root`` / the step-2 prompts so the generated side is
    detected with the actor's own vocabulary; the union of a video's OWN discovery cannot recover
    a class the original's discovery never named.
    """
    out = set(spec.labels) | ({spec.cues.cls} if spec.cues.cls else set())
    out.update(spec.cues.partners)
    return sorted(x for x in out if x)
