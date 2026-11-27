"""
Axis M — generation artefacts (physical plausibility, reference-free).

The failure modes every video generator shows and no other axis measured directly: objects that
appear from nowhere, objects that vanish, objects that deform, objects that change colour, and
motion that is not smooth. Each metric reads the CANDIDATE only (``sides: candidate``) and is
anchored per segment against the re-encoded original (the tracker's own churn on real footage is
the noise floor) and cache-edited floors (`scripts/build_artefact_floors.py`); see
setup/AGENTIC_EVALUATION.md §5.7.

Every metric is a weighted pass fraction over the tracks inside the scored window: a track's
weight is the fourth root of its mean bbox area as a fraction of the frame, so a large object
popping in matters most and a two-pixel fragment barely counts. Fragments of one object that the tracker
split (same class, one ends where the next begins) are merged first, otherwise every id switch
would read as an exit followed by an entry.

Metrics
-------
- ``unexplained_entry_rate``  1 − weighted fraction of tracks that BEGIN inside the window away
  from the frame border, not overlapping any other object at their first frame (nothing could
  have hidden them) and not inside the warm-up frames after the window start.
- ``unexplained_exit_rate``   the mirror: tracks that END inside the window while interior and
  unoccluded, before the cool-down frames at the window end.
- ``shape_stability``         1 − weighted fraction of consecutive steps on which a track's
  aspect ratio or area (mask area when the tracker stored one) jumps by more than a class-tier
  threshold: rigid classes tight, people / animals / cloth loose, unknown labels in between.
- ``colour_stability``        the same construction on the ``instance_appearance`` cache: CIE
  L*a*b* distance between consecutive frames of one object (global luma change removed) and the
  hue-histogram L1 distance; a slow drift from the object's first appearance halves the track's
  score. Missing evidence — not a score — when the cache is absent.
- ``motion_smoothness``       1 − weighted fraction of steps whose velocity change (bbox
  diagonals per frame, between consecutive sampled steps) exceeds a bound while one of the steps
  is fast — a teleport — or that reverse direction at speed; steps within two frames of a contact
  ONSET involving the track are exempt (an impact may be abrupt; a whole contact span is not).

Every result carries ``num_objects`` (tracks considered) so the executor's sample gate counts
objects, plus the flagged track ids for the Verifier.

r4.0 (§5a.5) adds **corroboration**: each candidate violation is classed ``confirmed`` (positive
corroborating evidence — the rest of the scene continues past a vanishing object, a size jump
survives the camera's own scale change), ``suspected`` (nothing either way) or ``explained`` (a
counter-explanation exists: a shot cut, a camera pan, an occlusion).  ``explained`` violations are
never counted; ``suspected`` ones are counted under the default strictness and excluded under
``confirmed_only``, and BOTH numbers are reported
(``score`` and ``score_confirmed_only``) so a reader can see how much of a result rests on
uncorroborated firing.  Per-step bounds also scale with the sampling stride.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from evaluation.scoring import artefact_corroboration as corr
from evaluation.scoring.common import bbox_iou, canonical_label, norm_label
from evaluation.scoring.context import VideoPairContext

# ---- class tiers -----------------------------------------------------------------------------
_RIGID = frozenset({
    "ball", "box", "bottle", "cup", "mug", "glass", "can", "jar", "plate", "bowl", "pan", "pot", "knife",
    "spoon", "fork", "phone", "laptop", "book", "car", "truck", "bus", "bicycle", "bike", "motorcycle",
    "skateboard", "surfboard", "helmet", "chair", "table", "desk", "door", "window", "tv", "monitor",
    "cooler", "bucket", "barrel", "tire", "wheel", "brick", "stone", "rock", "board", "plank", "ladder",
    "trampoline", "bench", "sign", "pole", "fence", "railing", "wall", "cabinet", "shelf", "bed", "sofa",
    "couch", "frisbee", "racket", "bat", "stick", "club", "hammer", "tool", "cone", "basket", "cart",
})
_DEFORMABLE = frozenset({
    "person", "dog", "cat", "horse", "bird", "animal", "hand", "arm", "leg", "foot", "head", "hair",
    "face", "shirt", "t shirt", "jacket", "dress", "shorts", "pants", "cloth", "towel", "bag", "rope",
    "flag", "water", "liquid", "smoke", "fire", "shadow", "hat", "cap", "scarf", "blanket", "sheet",
    "paper", "curtain", "tree", "leaf", "plant", "grass", "snow", "dough", "food", "meat", "batter",
})

# surfaces an object stands on or in front of: they never hide anything, so they are not occluders
_BACKGROUND = frozenset({
    "ground", "floor", "wall", "sky", "grass", "field", "road", "street", "water", "sea", "snow", "sand",
    "ceiling", "background", "room", "court", "pavement", "sidewalk", "lawn", "carpet", "mat", "rug",
    "ice", "beach", "hill", "mountain", "pitch", "ring", "stage", "screen", "surface", "path", "trail",
    "counter", "countertop", "worktop", "tabletop", "cutting board", "chopping board", "tray", "cloth",
})
_MAX_OCCLUDER_FRACTION = 0.6            # a box covering more of the frame than this is scenery, not an occluder

_DEFAULTS: Dict[str, Any] = {
    "art_min_track_frames": 3,          # shorter tracks are tracker noise, ignored everywhere
    "art_merge_gap_s": 0.25,            # fragments this close (same class, overlapping) are one object
    "art_merge_iou": 0.20,
    "art_border_margin": 0.03,          # bbox within this fraction of W/H of an edge = at the border
    "art_warmup_s": 0.15,               # births this soon after the window start are not entries
    "art_cooldown_s": 0.15,             # deaths this close to the window end are not exits
    "art_occluder_min_overlap": 0.25,   # fraction of the track's bbox covered by another object ...
    "art_occluder_tol_frames": 2,       # ... at the entry / exit frame or within this many frames of it
    "art_aspect_jump": {"rigid": 0.30, "unknown": 0.45, "deformable": 0.70},   # |log ratio| per step
    "art_area_jump": {"rigid": 0.45, "unknown": 0.60, "deformable": 0.90},
    "art_colour_de": {"rigid": 10.0, "unknown": 14.0, "deformable": 18.0},     # ΔE*ab per step
    "art_colour_hue_l1": 0.60,
    "art_colour_drift_de": 20.0,        # first-to-last ΔE*ab that halves the track score
    "art_accel_bound": 0.50,            # |Δv| between consecutive sampled steps, in bbox diagonals / frame ...
    "art_teleport_speed": 0.35,         # ... with one of the two steps faster than this = a teleport
    "art_reversal_speed": 0.12,         # both steps faster than this (diag / frame) ...
    "art_reversal_angle_deg": 120.0,    # ... and turning by more than this = a reversal
    "art_contact_exempt_frames": 2,     # steps this close to a contact ONSET involving the track are exempt
    "art_contact_min_frames": 3,        # a contact span shorter than this is detector flicker, not an impact
    "art_max_tracks": 400,
    **corr.DEFAULTS,                    # r4.0 §5a.5: corroboration, strictness, sampling awareness
}


def _p(ctx: VideoPairContext, key: str) -> Any:
    return ctx.param(key, _DEFAULTS[key])


def tier_of(label: str) -> str:
    lbl = canonical_label(label)
    tokens = set(lbl.split())
    if lbl in _DEFORMABLE or tokens & _DEFORMABLE:
        return "deformable"
    if lbl in _RIGID or tokens & _RIGID:
        return "rigid"
    return "unknown"


# ---- tracks in the window --------------------------------------------------------------------


class _Track:
    __slots__ = ("tid", "label", "cls", "tier", "frames", "boxes", "areas", "ids")

    def __init__(self, tid: str, label: str):
        self.tid, self.label = tid, label
        self.cls = canonical_label(label)
        self.tier = tier_of(label)
        self.frames: List[int] = []
        self.boxes: List[List[float]] = []
        self.areas: List[float] = []
        self.ids: List[str] = [tid]

    @property
    def first(self) -> int:
        return self.frames[0]

    @property
    def last(self) -> int:
        return self.frames[-1]

    def bbox_at(self, f: int) -> Optional[List[float]]:
        for fr, b in zip(self.frames, self.boxes):
            if fr == f:
                return b
        return None

    def mean_area(self) -> float:
        return float(np.mean([(b[2] - b[0]) * (b[3] - b[1]) for b in self.boxes])) if self.boxes else 0.0


def _window(ctx: VideoPairContext) -> Tuple[int, int]:
    lo, hi = ctx.align.frame_bounds("gen")
    lo = int(lo or 0)
    if hi is None:
        data = ctx.gen("object_tracker")
        hi = int(data.get("num_frames") or 0)
        if not hi:
            hi = 1 + max((int(pt["frame"]) for tr in (data.get("tracks") or {}).values()
                          for pt in (tr.get("trajectory") or []) if isinstance(pt, dict) and "frame" in pt),
                         default=lo)
    return lo, int(hi)


def _frame_size(ctx: VideoPairContext, tracks: Sequence[_Track]) -> Tuple[float, float]:
    meta = ctx.gen_meta("object_tracker")
    w, h = meta.get("width"), meta.get("height")
    if w and h:
        return float(w), float(h)
    xs = [b[2] for t in tracks for b in t.boxes] or [1.0]
    ys = [b[3] for t in tracks for b in t.boxes] or [1.0]
    return float(max(xs)), float(max(ys))


def _load_tracks(ctx: VideoPairContext, lo: int, hi: int) -> List[_Track]:
    data = ctx.gen("object_tracker")
    out: List[_Track] = []
    min_len = int(_p(ctx, "art_min_track_frames"))
    for tid, tr in (data.get("tracks") or {}).items():
        if not isinstance(tr, dict):
            continue
        t = _Track(str(tid), str(tr.get("label") or tid))
        for pt in tr.get("trajectory") or []:
            if not isinstance(pt, dict) or not pt.get("visible", True) or pt.get("bbox") is None:
                continue
            f = pt.get("frame")
            if not isinstance(f, (int, float)) or not (lo <= int(f) < hi):
                continue
            b = [float(v) for v in pt["bbox"][:4]]
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            t.frames.append(int(f))
            t.boxes.append(b)
            area = pt.get("mask_area_px")
            t.areas.append(float(area) if isinstance(area, (int, float)) and area > 0 else (b[2] - b[0]) * (b[3] - b[1]))
        if len(t.frames) >= min_len:
            order = np.argsort(t.frames)
            t.frames = [t.frames[i] for i in order]
            t.boxes = [t.boxes[i] for i in order]
            t.areas = [t.areas[i] for i in order]
            out.append(t)
    out.sort(key=lambda t: -t.mean_area())
    return out[: int(_p(ctx, "art_max_tracks"))]


def _merge_fragments(tracks: List[_Track], gap: int, iou_min: float) -> List[_Track]:
    """Same-class tracks where one ends and the next begins within ``gap`` frames at an
    overlapping position are one object the tracker lost and re-found."""
    by_start = sorted(tracks, key=lambda t: t.first)
    merged: List[_Track] = []
    consumed: Set[str] = set()
    for t in by_start:
        if t.tid in consumed:
            continue
        cur = t
        changed = True
        while changed:
            changed = False
            best, best_iou = None, iou_min
            for u in by_start:
                if u.tid in consumed or u is cur or u.tid in cur.ids or u.cls != cur.cls:
                    continue
                if u.first <= cur.last or u.first - cur.last > gap:
                    continue
                iou = bbox_iou(cur.boxes[-1], u.boxes[0])
                if iou >= best_iou:
                    best, best_iou = u, iou
            if best is not None:
                consumed.add(best.tid)
                cur.frames += best.frames
                cur.boxes += best.boxes
                cur.areas += best.areas
                cur.ids += best.ids
                changed = True
        merged.append(cur)
    return merged


def _weights(tracks: Sequence[_Track], w: float, h: float) -> Dict[str, float]:
    """Fourth root of the track's mean bbox area as a fraction of the frame: a small object still
    counts (a morphing ball is a visible artefact) but a two-pixel fragment barely does."""
    area = max(1.0, w * h)
    return {t.tid: min(1.0, max(0.001, t.mean_area() / area)) ** 0.25 for t in tracks}


def _at_border(b: Sequence[float], w: float, h: float, margin: float) -> bool:
    mx, my = margin * w, margin * h
    return b[0] <= mx or b[1] <= my or b[2] >= w - mx or b[3] >= h - my


def _covered_fraction(b: Sequence[float], other: Sequence[float]) -> float:
    ix = max(0.0, min(b[2], other[2]) - max(b[0], other[0]))
    iy = max(0.0, min(b[3], other[3]) - max(b[1], other[1]))
    a = (b[2] - b[0]) * (b[3] - b[1])
    return (ix * iy) / a if a > 0 else 0.0


def is_background(label: str) -> bool:
    lbl = canonical_label(label)
    return lbl in _BACKGROUND or bool(set(lbl.split()) & _BACKGROUND)


def _occluded_at(t: _Track, f: int, b: Sequence[float], others: Sequence[_Track], min_overlap: float,
                 tol: int, frame_area: float) -> Optional[str]:
    """Another object whose box covers enough of ``b`` at frame ``f`` (± ``tol`` frames). Background
    surfaces and boxes that cover most of the frame are scenery, not occluders."""
    for u in others:
        if u is t or set(u.ids) & set(t.ids) or is_background(u.label):
            continue
        for fr, ub in zip(u.frames, u.boxes):
            if abs(fr - f) > tol:
                continue
            if (ub[2] - ub[0]) * (ub[3] - ub[1]) > _MAX_OCCLUDER_FRACTION * frame_area:
                continue
            if _covered_fraction(b, ub) >= min_overlap:
                return u.tid
    return None


def _pass_fraction(scores: Dict[str, float], weights: Dict[str, float]) -> Optional[float]:
    if not scores:
        return None
    num = sum(weights[t] * s for t, s in scores.items())
    den = sum(weights[t] for t in scores)
    return float(num / den) if den > 0 else None


# ---- corroboration context (§5a.5) ------------------------------------------------------------


def _corr_params(ctx: VideoPairContext) -> Dict[str, Any]:
    """The corroboration knobs, resolved once from the metric parameters."""
    return {k: _p(ctx, k) for k in corr.DEFAULTS}


def _camera(ctx: VideoPairContext) -> corr.CameraTrack:
    """Global camera motion of the CANDIDATE, in comparable units (empty = unknown).

    The flow series is in pixels and indexed by SAMPLED pair, so it needs both the frame diagonal
    and the flow cache's own ``frame_interval`` to become a per-native-frame displacement in
    diagonals.
    """
    if not corr.param(_corr_params(ctx), "art_corroboration"):
        return corr.CameraTrack()
    return corr.camera_track(None, ctx.gen("optical_flow_estimator"), ctx.gen("depth_estimator"),
                             flow_interval=ctx.tool_interval("gen", "optical_flow_estimator"),
                             diagonal=ctx.image_diagonal("gen"))


def _stride(ctx: VideoPairContext) -> int:
    return max(1, int(ctx.tool_interval("gen", "object_tracker")))


# ---- metrics ---------------------------------------------------------------------------------


def _entries_exits(ctx: VideoPairContext, tracks: List[_Track], weights: Dict[str, float], lo: int, hi: int,
                   w: float, h: float, fps: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    margin = float(_p(ctx, "art_border_margin"))
    warm = max(1, int(round(float(_p(ctx, "art_warmup_s")) * fps)))
    cool = max(1, int(round(float(_p(ctx, "art_cooldown_s")) * fps)))
    min_ov = float(_p(ctx, "art_occluder_min_overlap"))
    gap = max(1, int(_p(ctx, "art_occluder_tol_frames")))
    params = _corr_params(ctx)
    strict = str(corr.param(params, "art_strictness"))
    # the rest of the scene is the witness an entry / exit claim needs (§5a.5)
    witness = corr.scene_witness([(t.first, t.last) for t in tracks])
    ent: Dict[str, float] = {}
    ext: Dict[str, float] = {}
    ent_c: Dict[str, float] = {}
    ext_c: Dict[str, float] = {}
    flagged_e: List[Dict[str, Any]] = []
    flagged_x: List[Dict[str, Any]] = []
    classes_e: List[str] = []
    classes_x: List[str] = []
    n_entries = n_exits = 0
    for t in tracks:
        ent[t.tid] = ent_c[t.tid] = 1.0
        ext[t.tid] = ext_c[t.tid] = 1.0
        if t.first > lo + warm:
            n_entries += 1
            b = t.boxes[0]
            border = _at_border(b, w, h, margin)
            occ = None if border else _occluded_at(t, t.first, b, tracks, min_ov, gap, w * h)
            if not border and occ is None:
                c = corr.corroborate_entry(t.first, witness, occluded=False, params=params)
                classes_e.append(c.cls)
                if corr.counted(c.cls, strict):
                    ent[t.tid] = 0.0
                if c.cls == corr.CONFIRMED:
                    ent_c[t.tid] = 0.0
                flagged_e.append({"track": t.tid, "label": t.label, "frame": t.first,
                                  "corroboration": c.cls, "why": c.reason})
        if t.last < hi - 1 - cool:
            n_exits += 1
            b = t.boxes[-1]
            border = _at_border(b, w, h, margin)
            occ = None if border else _occluded_at(t, t.last, b, tracks, min_ov, gap, w * h)
            if not border and occ is None:
                c = corr.corroborate_exit(t.last, witness, occluded=False, params=params)
                classes_x.append(c.cls)
                if corr.counted(c.cls, strict):
                    ext[t.tid] = 0.0
                if c.cls == corr.CONFIRMED:
                    ext_c[t.tid] = 0.0
                flagged_x.append({"track": t.tid, "label": t.label, "frame": t.last,
                                  "corroboration": c.cls, "why": c.reason})
    entry = {"score": _pass_fraction(ent, weights), "score_confirmed_only": _pass_fraction(ent_c, weights),
             "num_objects": len(tracks), "num_entries": n_entries, "corroboration": corr.tally(classes_e),
             "num_flagged": len(flagged_e), "flagged": flagged_e[:8]}
    exit_ = {"score": _pass_fraction(ext, weights), "score_confirmed_only": _pass_fraction(ext_c, weights),
             "num_objects": len(tracks), "num_exits": n_exits, "corroboration": corr.tally(classes_x),
             "num_flagged": len(flagged_x), "flagged": flagged_x[:8]}
    return entry, exit_


def _shape(ctx: VideoPairContext, tracks: List[_Track], weights: Dict[str, float],
           camera: corr.CameraTrack) -> Dict[str, Any]:
    t_ar = dict(_p(ctx, "art_aspect_jump"))
    t_area = dict(_p(ctx, "art_area_jump"))
    params = _corr_params(ctx)
    strict = str(corr.param(params, "art_strictness"))
    k = corr.sampling_scale(_stride(ctx), params)       # a stride-4 step holds four frames of motion
    scores: Dict[str, float] = {}
    scores_c: Dict[str, float] = {}
    flagged: List[Dict[str, Any]] = []
    classes: List[str] = []
    steps_total = 0
    for t in tracks:
        if len(t.frames) < 2:
            continue
        viol = viol_c = steps = 0
        worst = 0.0
        for i in range(1, len(t.frames)):
            b0, b1 = t.boxes[i - 1], t.boxes[i]
            ar0 = (b0[2] - b0[0]) / max(1e-6, b0[3] - b0[1])
            ar1 = (b1[2] - b1[0]) / max(1e-6, b1[3] - b1[1])
            d_ar = abs(math.log(max(1e-6, ar1) / max(1e-6, ar0)))
            d_area = math.log(max(1e-6, t.areas[i]) / max(1e-6, t.areas[i - 1]))
            steps += 1
            if d_ar > k * float(t_ar.get(t.tier, t_ar["unknown"])) or \
                    abs(d_area) > k * float(t_area.get(t.tier, t_area["unknown"])):
                c = corr.corroborate_shape(d_area, t.frames[i - 1], t.frames[i], camera, params)
                classes.append(c.cls)
                if corr.counted(c.cls, strict):
                    viol += 1
                if c.cls == corr.CONFIRMED:
                    viol_c += 1
                worst = max(worst, d_ar, abs(d_area))
        if steps:
            scores[t.tid] = 1.0 - viol / steps
            scores_c[t.tid] = 1.0 - viol_c / steps
            steps_total += steps
            if viol or viol_c:
                flagged.append({"track": t.tid, "label": t.label, "tier": t.tier, "violations": viol,
                                "confirmed": viol_c, "steps": steps, "worst_log_jump": round(worst, 3)})
    flagged.sort(key=lambda d: -d["violations"] / max(1, d["steps"]))
    return {"score": _pass_fraction(scores, weights), "score_confirmed_only": _pass_fraction(scores_c, weights),
            "num_objects": len(scores), "num_steps": steps_total, "corroboration": corr.tally(classes),
            "camera": camera.to_dict(), "num_flagged": len(flagged), "flagged": flagged[:8]}


def _colour(ctx: VideoPairContext, tracks: List[_Track], weights: Dict[str, float], lo: int, hi: int) -> Dict[str, Any]:
    app = ctx.gen("instance_appearance")
    if not app or app.get("error") or not isinstance(app.get("tracks"), dict):
        return {"score": None, "status": "missing", "reason": "instance_appearance cache missing"}
    t_de = dict(_p(ctx, "art_colour_de"))
    t_hue = float(_p(ctx, "art_colour_hue_l1"))
    t_drift = float(_p(ctx, "art_colour_drift_de"))
    luma = {int(k): float(v) for k, v in (app.get("frame_luma") or {}).items() if str(k).lstrip("-").isdigit()}
    rows = app["tracks"]
    params = _corr_params(ctx)
    strict = str(corr.param(params, "art_strictness"))
    scores: Dict[str, float] = {}
    scores_c: Dict[str, float] = {}
    flagged: List[Dict[str, Any]] = []
    classes: List[str] = []
    steps_total = 0
    for t in tracks:
        # a merged object is scored over its fragments' rows in frame order
        fr: List[int] = []
        lab: List[List[float]] = []
        hue: List[List[float]] = []
        for tid in t.ids:
            r = rows.get(tid)
            if not isinstance(r, dict):
                continue
            for f, l, hh in zip(r.get("frames") or [], r.get("lab_mean") or [], r.get("hue_hist") or []):
                if lo <= int(f) < hi:
                    fr.append(int(f)); lab.append([float(v) for v in l]); hue.append([float(v) for v in hh])
        if len(fr) < 2:
            continue
        order = np.argsort(fr)
        fr = [fr[i] for i in order]; lab = [lab[i] for i in order]; hue = [hue[i] for i in order]
        viol = viol_c = steps = 0
        worst = 0.0
        thr = float(t_de.get(t.tier, t_de["unknown"]))
        for i in range(1, len(fr)):
            dl = (lab[i][0] - lab[i - 1][0]) - (luma.get(fr[i], 0.0) - luma.get(fr[i - 1], 0.0))
            de = math.sqrt(dl * dl + (lab[i][1] - lab[i - 1][1]) ** 2 + (lab[i][2] - lab[i - 1][2]) ** 2)
            chromatic = sum(hue[i]) > 0 and sum(hue[i - 1]) > 0
            h_l1 = float(np.abs(np.asarray(hue[i]) - np.asarray(hue[i - 1])).sum()) if chromatic else 0.0
            steps += 1
            if de > thr or h_l1 > t_hue:
                # a HUE change survives an illumination change; a bare ΔE on an achromatic mask
                # may be lighting the global luma term did not capture (§5a.5)
                c = corr.corroborate_colour(occluded=False, luma_compensated=chromatic, params=params)
                classes.append(c.cls)
                if corr.counted(c.cls, strict):
                    viol += 1
                if c.cls == corr.CONFIRMED:
                    viol_c += 1
                worst = max(worst, de)
        drift = math.sqrt((lab[-1][1] - lab[0][1]) ** 2 + (lab[-1][2] - lab[0][2]) ** 2
                          + ((lab[-1][0] - lab[0][0]) - (luma.get(fr[-1], 0.0) - luma.get(fr[0], 0.0))) ** 2)
        s = 1.0 - viol / steps
        s_c = 1.0 - viol_c / steps
        if drift > t_drift:
            s *= 0.5
            s_c *= 0.5
        scores[t.tid] = s
        scores_c[t.tid] = s_c
        steps_total += steps
        if viol or viol_c or drift > t_drift:
            flagged.append({"track": t.tid, "label": t.label, "tier": t.tier, "violations": viol,
                            "confirmed": viol_c, "steps": steps,
                            "worst_delta_e": round(worst, 2), "drift_delta_e": round(drift, 2)})
    if not scores:
        return {"score": None, "status": "missing", "reason": "no appearance rows for the window's tracks",
                "num_objects": 0}
    flagged.sort(key=lambda d: -(d["violations"] / max(1, d["steps"]) + (0.5 if d["drift_delta_e"] > t_drift else 0)))
    return {"score": _pass_fraction(scores, weights), "score_confirmed_only": _pass_fraction(scores_c, weights),
            "num_objects": len(scores), "num_steps": steps_total, "corroboration": corr.tally(classes),
            "num_flagged": len(flagged), "flagged": flagged[:8]}


def _contact_frames(ctx: VideoPairContext, tracks: Sequence[_Track], tol: int) -> Dict[str, Set[int]]:
    """Frames within ``tol`` of a contact ONSET involving the track (an impact may be abrupt). The
    whole contact span is not exempt: a man riding a truck is in contact for the entire clip, and a
    span-wide exemption would make the check blind on exactly the objects that matter."""
    data = ctx.gen("contact_detector") or {}
    out: Dict[str, Set[int]] = {}
    events = data.get("contact_events") or []
    if not isinstance(events, list):
        return out
    ids = {i: t.tid for t in tracks for i in t.ids}
    labels: Dict[str, List[str]] = {}
    for t in tracks:
        labels.setdefault(t.cls, []).append(t.tid)
    # per pair, every frame in contact (the caches store one entry per frame); frames are merged
    # into spans, spans shorter than `min_frames` are flicker, and an onset is a span's first frame
    min_frames = int(ctx.param("art_contact_min_frames", _DEFAULTS["art_contact_min_frames"]))
    per_pair: Dict[Tuple[str, ...], Set[int]] = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        pair = ev.get("pair") or ev.get("objects") or []
        if isinstance(pair, str):
            pair = pair.split("__")
        s, e = ev.get("start_frame", ev.get("frame")), ev.get("end_frame")
        if not isinstance(s, (int, float)):
            continue
        e = int(e) if isinstance(e, (int, float)) else int(s)
        per_pair.setdefault(tuple(str(x) for x in pair), set()).update(range(int(s), e + 1))
    for pair, frames in per_pair.items():
        onsets: List[int] = []
        run_start = run_last = None
        for f in sorted(frames) + [None]:
            if run_start is not None and (f is None or f - run_last > tol + 1):
                if run_last - run_start + 1 >= min_frames:
                    onsets.append(run_start)
                run_start = None
            if f is None:
                break
            if run_start is None:
                run_start = f
            run_last = f
        span = {f + d for f in onsets for d in range(-tol, tol + 1)}
        for name in pair:
            hits = [ids[name]] if name in ids else labels.get(canonical_label(norm_label(name)), [])
            for tid in hits:
                out.setdefault(tid, set()).update(span)
    return out


def _motion(ctx: VideoPairContext, tracks: List[_Track], weights: Dict[str, float],
            camera: corr.CameraTrack) -> Dict[str, Any]:
    params = _corr_params(ctx)
    strict = str(corr.param(params, "art_strictness"))
    k = corr.sampling_scale(_stride(ctx), params)
    a_bound = k * float(_p(ctx, "art_accel_bound"))
    v_tele = k * float(_p(ctx, "art_teleport_speed"))
    v_min = float(_p(ctx, "art_reversal_speed"))
    ang = math.radians(float(_p(ctx, "art_reversal_angle_deg")))
    exempt = _contact_frames(ctx, tracks, max(0, int(_p(ctx, "art_contact_exempt_frames"))))
    scores: Dict[str, float] = {}
    scores_c: Dict[str, float] = {}
    flagged: List[Dict[str, Any]] = []
    classes: List[str] = []
    steps_total = 0
    for t in tracks:
        if len(t.frames) < 3:
            continue
        c = np.asarray([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in t.boxes], dtype=float)
        diag = np.asarray([math.hypot(b[2] - b[0], b[3] - b[1]) for b in t.boxes], dtype=float)
        f = np.asarray(t.frames, dtype=float)
        dt = np.maximum(1.0, np.diff(f))
        v = np.diff(c, axis=0) / dt[:, None]                       # px / frame
        d = np.maximum(1.0, (diag[:-1] + diag[1:]) / 2)
        vn = v / d[:, None]                                        # diagonals / frame
        viol = viol_c = steps = 0
        worst = 0.0
        ex = exempt.get(t.tid, set())
        for i in range(1, len(vn)):
            frame = t.frames[i]
            steps += 1
            if frame in ex or t.frames[i + 1] in ex:
                continue
            # per sampled step, not per frame: a teleport between two sampled frames is the same
            # jump whatever the stride, and dividing by the gap would hide it at stride 4
            acc = float(np.linalg.norm(vn[i] - vn[i - 1]))
            s0, s1 = float(np.linalg.norm(vn[i - 1])), float(np.linalg.norm(vn[i]))
            reversal = False
            if s0 > v_min and s1 > v_min:
                cosang = float(np.dot(vn[i - 1], vn[i]) / (s0 * s1))
                reversal = math.acos(max(-1.0, min(1.0, cosang))) > ang
            teleport = acc > a_bound and max(s0, s1) > v_tele
            if teleport or reversal:
                # a pan moves every box: the displacement must exceed the camera's own (§5a.5)
                c = corr.corroborate_motion(float(np.linalg.norm(vn[i])), t.frames[i - 1], t.frames[i],
                                            camera, params)
                classes.append(c.cls)
                if corr.counted(c.cls, strict):
                    viol += 1
                if c.cls == corr.CONFIRMED:
                    viol_c += 1
                worst = max(worst, acc)
        if steps:
            scores[t.tid] = 1.0 - viol / steps
            scores_c[t.tid] = 1.0 - viol_c / steps
            steps_total += steps
            if viol or viol_c:
                flagged.append({"track": t.tid, "label": t.label, "violations": viol, "confirmed": viol_c,
                                "steps": steps, "worst_accel_diag": round(worst, 3)})
    flagged.sort(key=lambda d: -d["violations"] / max(1, d["steps"]))
    return {"score": _pass_fraction(scores, weights), "score_confirmed_only": _pass_fraction(scores_c, weights),
            "num_objects": len(scores), "num_steps": steps_total, "corroboration": corr.tally(classes),
            "camera": camera.to_dict(), "num_flagged": len(flagged), "flagged": flagged[:8]}


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    lo, hi = _window(ctx)
    fps = float(ctx.align.gen_fps or 0.0) or 30.0
    raw = _load_tracks(ctx, lo, hi)
    tracks = _merge_fragments(raw, max(1, int(round(float(_p(ctx, "art_merge_gap_s")) * fps))),
                              float(_p(ctx, "art_merge_iou")))
    w, h = _frame_size(ctx, tracks)
    weights = _weights(tracks, w, h)
    common = {"window_gen": [lo, hi], "num_raw_tracks": len(raw), "num_merged_tracks": len(tracks)}
    if not tracks:
        none = {"score": None, "status": "missing", "reason": "no tracks inside the scored window", **common}
        for k in ("unexplained_entry_rate", "unexplained_exit_rate", "shape_stability", "motion_smoothness"):
            metrics[k] = dict(none)
        metrics["colour_stability"] = dict(none)
        return metrics
    camera = _camera(ctx)
    common["corroboration_policy"] = corr.describe(_corr_params(ctx))
    common["sampling_stride"] = _stride(ctx)
    entry, exit_ = _entries_exits(ctx, tracks, weights, lo, hi, w, h, fps)
    metrics["unexplained_entry_rate"] = {**entry, **common}
    metrics["unexplained_exit_rate"] = {**exit_, **common}
    metrics["shape_stability"] = {**_shape(ctx, tracks, weights, camera), **common}
    metrics["colour_stability"] = {**_colour(ctx, tracks, weights, lo, hi), **common}
    metrics["motion_smoothness"] = {**_motion(ctx, tracks, weights, camera), **common}
    return metrics
