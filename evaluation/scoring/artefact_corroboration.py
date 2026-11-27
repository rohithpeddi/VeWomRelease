"""
Corroboration for axis M (setup/AGENTIC_EVALUATION.md §5a.5, r4.0).

Axis M's five checks measure the tracker, not the world.  A tracker that drops an object looks
exactly like an object that was deleted; a perspective change looks like deformation; two boxes
overlapping look like occlusion; a camera pan looks like a teleport.  r3.17 listed those caveats
and left them as caveats.  r4.0 makes the distinction part of the measurement:

Every candidate violation is put in one of three classes.

``confirmed``   positive corroborating evidence exists — for an exit: the track stops while the
                REST of the scene continues (other tracks persist across the same frames) and the
                object was interior and uncovered; for shape: the jump survives the camera's own
                scale change; for motion: the jump survives the camera's translation.
``suspected``   no corroboration, no counter-explanation: the check fired and nothing either way.
``explained``   a counter-explanation exists — the whole scene's tracks end at that frame (a shot
                cut or a total tracking loss), the camera scale explains the area change, the pan
                explains the displacement, or the object was occluded.  Never counted.

``strictness`` decides what enters the score: ``confirmed_and_suspected`` (default; the cache-edited
floors of §5.7 remain detectable, since a cache edit leaves the rest of the scene intact and is
therefore *confirmed* anyway) or ``confirmed_only``, which the validation suite uses to measure
how much of a cell's artefact score rests on uncorroborated firing.  Both numbers are reported.

Camera compensation reads whatever the caches offer — ``motion_estimator`` camera motion, the
``optical_flow_estimator`` global flow, ``depth_estimator`` medians — and returns ``None`` when
none of them is present, in which case a size or motion violation can only ever be ``suspected``,
which is the honest answer rather than a confident one.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

CORROBORATION_VERSION = "artefact_corroboration_v1"

CONFIRMED = "confirmed"
SUSPECTED = "suspected"
EXPLAINED = "explained"
CLASSES = (CONFIRMED, SUSPECTED, EXPLAINED)

STRICT_CONFIRMED_ONLY = "confirmed_only"
STRICT_BOTH = "confirmed_and_suspected"

DEFAULTS: Dict[str, Any] = {
    "art_corroboration": True,
    "art_strictness": STRICT_BOTH,
    "art_min_witness_tracks": 2,        # other tracks that must persist for an exit to be confirmed
    "art_scene_loss_fraction": 0.6,     # this share of tracks ending together = a cut / tracking loss
    "art_scene_loss_window": 2,         # frames
    "art_camera_scale_tolerance": 0.10, # |log| camera scale change that can explain an area jump
    "art_camera_shift_tolerance": 0.25, # camera displacement in diagonals that can explain a jump
    "art_sampling_aware": True,         # per-step bounds scale with the sampling stride
}


def param(params: Optional[Dict[str, Any]], key: str) -> Any:
    return (params or {}).get(key, DEFAULTS[key])


# --------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------


@dataclass
class CameraTrack:
    """Per-frame global motion of the camera, in frame-relative units (empty = unknown).

    ``scale`` is a **log LINEAR** scale step (an object 2x nearer contributes ``log 2``), so a
    comparison against a log AREA change must double it — ``corroborate_shape`` does.
    ``shift`` is image displacement in frame DIAGONALS over the step.  Both are keyed by the
    NATIVE frame at the end of the step they describe, so ``*_between(f0, f1)`` sums the steps
    that fall inside ``(f0, f1]`` whatever stride the producing tool sampled at.
    """

    scale: Dict[int, float] = field(default_factory=dict)   # log LINEAR scale step
    shift: Dict[int, float] = field(default_factory=dict)   # displacement in frame diagonals
    source: str = "none"
    notes: List[str] = field(default_factory=list)

    @property
    def known(self) -> bool:
        return bool(self.scale or self.shift)

    def scale_between(self, f0: int, f1: int) -> Optional[float]:
        """Log LINEAR scale change over ``(f0, f1]`` (None when no scale evidence exists)."""
        if not self.scale:
            return None
        return sum(v for f, v in self.scale.items() if f0 < f <= f1) or 0.0

    def shift_between(self, f0: int, f1: int) -> Optional[float]:
        if not self.shift:
            return None
        return sum(v for f, v in self.shift.items() if f0 < f <= f1) or 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "known": self.known, "n_scale": len(self.scale),
                "n_shift": len(self.shift), "notes": list(self.notes)}


# ---- adapters for the REAL producer schemas ---------------------------------------------------
# These are written against what the tools actually write (evaluation/tools/*.py), not against a
# plausible shape. An earlier draft read `motion_estimator.frames[*].camera_zoom`,
# `optical_flow_estimator.frame_flows` and a frame-level `median_depth`; none of the three exists.
# `motion_estimator` in particular records no camera motion at all — only per-object motion — so
# it is not a camera source and is no longer consulted.


def _poses_to_camera(poses: Dict[str, Any], diagonal: Optional[float]) -> CameraTrack:
    """``depth_estimator.camera_poses`` — ``{frame: 4x4 row-major matrix}`` (axis D reads the same).

    Translation gives the shift; the component along the optical axis gives the scale, because an
    object's apparent size scales inversely with its distance to the camera.  Both need a length
    unit: translations are in the depth model's own units, so they are normalised by the median
    step length and by the scene's own depth scale where available.  Without that normalisation a
    pose track cannot be compared with a bbox displacement, so it is reported as scale-only.
    """
    import numpy as np

    cam = CameraTrack(source="depth_estimator.camera_poses")
    frames = sorted(int(k) for k in poses if str(k).lstrip("-").isdigit())
    mats: Dict[int, Any] = {}
    for f in frames:
        try:
            m = np.asarray(poses[str(f)], dtype=float)
        except (TypeError, ValueError):
            continue
        if m.shape == (4, 4):
            mats[f] = m
    if len(mats) < 2:
        return CameraTrack()
    keys = sorted(mats)
    depths: List[float] = []
    for a, b in zip(keys, keys[1:]):
        t = mats[b][:3, 3] - mats[a][:3, 3]
        depths.append(float(abs(t[2])))
    # the optical-axis step relative to the scene's own working distance: without intrinsics the
    # only honest scale is a RELATIVE one, so the reference distance is the median |z| offset of
    # the trajectory from its first pose (a stand-in for "how far away the scene is")
    z0 = mats[keys[0]][2, 3]
    ref = float(np.median([abs(mats[f][2, 3] - z0) for f in keys]) or 0.0)
    if ref <= 1e-9:
        ref = float(np.median([d for d in depths if d > 0]) or 0.0)
    for a, b in zip(keys, keys[1:]):
        t = mats[b][:3, 3] - mats[a][:3, 3]
        if ref > 1e-9:
            # moving `dz` closer over a working distance `ref` scales apparent size by ref/(ref-dz)
            dz = float(t[2])
            denom = ref - dz
            if denom > 1e-9:
                cam.scale[b] = float(math.log(max(1e-6, ref / denom)))
        if diagonal and diagonal > 0 and ref > 1e-9:
            # lateral translation as a fraction of the working distance ~ fraction of the frame
            cam.shift[b] = float(math.hypot(float(t[0]), float(t[1])) / ref)
    if not cam.shift:
        cam.notes.append("camera poses give scale only: no length unit for the lateral shift")
    return cam if cam.known else CameraTrack()


def _flow_to_camera(flow: Dict[str, Any], interval: int, diagonal: Optional[float]) -> CameraTrack:
    """``optical_flow_estimator.global_flow_time_series`` — ``[{pair_idx, mean_magnitude}]``.

    ``pair_idx`` i is the flow between SAMPLED frames i and i+1, i.e. native frames
    ``i*interval`` and ``(i+1)*interval``; ``mean_magnitude`` is in PIXELS, so it becomes a
    fraction of the frame diagonal.  Without a known diagonal there is no comparable unit and the
    series is not used — a raw pixel count would silently "explain" every displacement on a large
    frame and none on a small one.
    """
    series = flow.get("global_flow_time_series")
    if not isinstance(series, list) or not series:
        return CameraTrack()
    if not diagonal or diagonal <= 0:
        cam = CameraTrack(source="optical_flow_estimator")
        cam.notes.append("global flow present but the frame geometry is unknown: unusable as a unit")
        return cam
    k = max(1, int(interval or 1))
    cam = CameraTrack(source="optical_flow_estimator.global_flow_time_series")
    for row in series:
        if not isinstance(row, dict):
            continue
        idx, mag = row.get("pair_idx"), row.get("mean_magnitude")
        if not isinstance(idx, (int, float)) or not isinstance(mag, (int, float)):
            continue
        cam.shift[int((int(idx) + 1) * k)] = abs(float(mag)) / float(diagonal)
    return cam if cam.known else CameraTrack()


def _depth_to_camera(depth: Dict[str, Any]) -> CameraTrack:
    """``depth_estimator.frame_depths`` — ``{frame: {depth_range: [min, max], object_depths: {...}}}``.

    The per-frame scene depth is the median of the frame's per-object ``median_depth`` (the
    producer nests it under ``object_depths``; there is no frame-level ``median_depth``), falling
    back to the midpoint of ``depth_range``.  A scene that moves from depth d0 to d1 scales
    apparent size by ``d0/d1``, so the LOG LINEAR step is ``log(d0/d1)``.
    """
    import numpy as np

    frames = depth.get("frame_depths")
    if not isinstance(frames, dict) or len(frames) < 2:
        return CameraTrack()
    per_frame: Dict[int, float] = {}
    for k, v in frames.items():
        if not str(k).lstrip("-").isdigit() or not isinstance(v, dict):
            continue
        meds = [float(o["median_depth"]) for o in (v.get("object_depths") or {}).values()
                if isinstance(o, dict) and isinstance(o.get("median_depth"), (int, float))
                and float(o["median_depth"]) > 0]
        if meds:
            per_frame[int(k)] = float(np.median(meds))
            continue
        rng = v.get("depth_range")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            try:
                lo, hi = float(rng[0]), float(rng[1])
            except (TypeError, ValueError):
                continue
            if hi > 0:
                per_frame[int(k)] = 0.5 * (lo + hi)
    if len(per_frame) < 2:
        return CameraTrack()
    cam = CameraTrack(source="depth_estimator.frame_depths")
    keys = sorted(per_frame)
    for a, b in zip(keys, keys[1:]):
        d0, d1 = per_frame[a], per_frame[b]
        if d0 > 1e-9 and d1 > 1e-9:
            cam.scale[b] = float(math.log(d0 / d1))          # log LINEAR
    return cam if cam.known else CameraTrack()


def camera_track(motion: Optional[Dict[str, Any]] = None, flow: Optional[Dict[str, Any]] = None,
                 depth: Optional[Dict[str, Any]] = None, *, flow_interval: int = 1,
                 diagonal: Optional[float] = None) -> CameraTrack:
    """Global camera motion from whichever caches carry it, in comparable units (§5a.5).

    Sources are merged rather than ranked, because they carry different quantities: the flow
    series is the only one with a directly comparable IMAGE displacement, and depth / poses are
    the only ones with a scale.  ``motion`` is accepted for signature compatibility and ignored:
    ``motion_estimator`` records per-object motion only.
    """
    cam = CameraTrack()
    sources: List[str] = []
    fl = _flow_to_camera(flow or {}, flow_interval, diagonal)
    if fl.shift:
        cam.shift.update(fl.shift)
        sources.append(fl.source)
    cam.notes.extend(fl.notes)

    dp = _depth_to_camera(depth or {})
    if dp.scale:
        cam.scale.update(dp.scale)
        sources.append(dp.source)

    if not cam.scale or not cam.shift:
        po = _poses_to_camera((depth or {}).get("camera_poses") or {}, diagonal)
        if po.scale and not cam.scale:
            cam.scale.update(po.scale)
            sources.append(po.source + ":scale")
        if po.shift and not cam.shift:
            cam.shift.update(po.shift)
            sources.append(po.source + ":shift")
        cam.notes.extend(po.notes)
    if motion:
        cam.notes.append("motion_estimator carries no camera motion (per-object only): ignored")
    cam.source = "+".join(sources) if sources else "none"
    return cam


def sampling_scale(interval: int, params: Optional[Dict[str, Any]] = None) -> float:
    """Multiplier for per-step bounds at a sampling stride (§5a.5).

    A per-step bound calibrated at stride 1 is too tight at stride 4: four frames of legitimate
    motion arrive as one step.  The scale is sub-linear (sqrt) because real motion is correlated,
    not a random walk, and because a teleport must still be a teleport at stride 4.
    """
    if not param(params, "art_sampling_aware"):
        return 1.0
    return float(max(1.0, math.sqrt(max(1, int(interval or 1)))))


# --------------------------------------------------------------------------
# scene continuity
# --------------------------------------------------------------------------


@dataclass
class SceneWitness:
    """Which frames the rest of the scene survives — the context an exit claim needs."""

    ends: Dict[int, int] = field(default_factory=dict)     # frame -> how many tracks end there
    starts: Dict[int, int] = field(default_factory=dict)
    alive: Dict[int, int] = field(default_factory=dict)    # frame -> tracks visible
    n_tracks: int = 0

    def witnesses(self, frame: int, exclude: int = 1) -> int:
        """Tracks alive across ``frame`` other than the one in question."""
        return max(0, int(self.alive.get(int(frame), 0)) - int(exclude))

    def scene_loss(self, frame: int, window: int, fraction: float) -> bool:
        """Do enough tracks end within ``window`` frames of this one to mean a cut / tracking loss?"""
        if not self.n_tracks:
            return False
        near = sum(n for f, n in self.ends.items() if abs(int(f) - int(frame)) <= window)
        return near >= max(2, fraction * self.n_tracks)

    def scene_appearance(self, frame: int, window: int, fraction: float) -> bool:
        if not self.n_tracks:
            return False
        near = sum(n for f, n in self.starts.items() if abs(int(f) - int(frame)) <= window)
        return near >= max(2, fraction * self.n_tracks)


def scene_witness(spans: Sequence[Tuple[int, int]]) -> SceneWitness:
    """``spans`` = (first_frame, last_frame) of every track considered in the window."""
    w = SceneWitness(n_tracks=len(spans))
    for first, last in spans:
        w.starts[int(first)] = w.starts.get(int(first), 0) + 1
        w.ends[int(last)] = w.ends.get(int(last), 0) + 1
    if spans:
        lo = min(int(a) for a, _ in spans)
        hi = max(int(b) for _, b in spans)
        for f in range(lo, hi + 1):
            w.alive[f] = sum(1 for a, b in spans if int(a) <= f <= int(b))
    return w


# --------------------------------------------------------------------------
# the verdicts
# --------------------------------------------------------------------------


@dataclass
class Corroboration:
    cls: str = SUSPECTED
    reason: str = ""

    @property
    def counts(self) -> bool:
        return self.cls in (CONFIRMED, SUSPECTED)

    def to_dict(self) -> Dict[str, Any]:
        return {"class": self.cls, "reason": self.reason}


def corroborate_exit(frame: int, witness: SceneWitness, occluded: bool,
                     params: Optional[Dict[str, Any]] = None) -> Corroboration:
    if occluded:
        return Corroboration(EXPLAINED, "the object was covered at its last frame")
    if witness.scene_loss(frame, int(param(params, "art_scene_loss_window")),
                          float(param(params, "art_scene_loss_fraction"))):
        return Corroboration(EXPLAINED, "most of the scene's tracks end here: a cut or a tracking loss")
    if witness.witnesses(frame) >= int(param(params, "art_min_witness_tracks")):
        return Corroboration(CONFIRMED, f"{witness.witnesses(frame)} other tracks continue past this frame")
    return Corroboration(SUSPECTED, "no other track witnesses the frame")


def corroborate_entry(frame: int, witness: SceneWitness, occluded: bool,
                      params: Optional[Dict[str, Any]] = None) -> Corroboration:
    if occluded:
        return Corroboration(EXPLAINED, "the object was covered at its first frame")
    if witness.scene_appearance(frame, int(param(params, "art_scene_loss_window")),
                                float(param(params, "art_scene_loss_fraction"))):
        return Corroboration(EXPLAINED, "most of the scene's tracks begin here: a cut or a re-detection")
    if witness.witnesses(frame) >= int(param(params, "art_min_witness_tracks")):
        return Corroboration(CONFIRMED, f"{witness.witnesses(frame)} other tracks already exist at this frame")
    return Corroboration(SUSPECTED, "no other track witnesses the frame")


def corroborate_shape(log_area_jump: float, f0: int, f1: int, camera: CameraTrack,
                      params: Optional[Dict[str, Any]] = None) -> Corroboration:
    """``log_area_jump`` is a log AREA change; the camera's is a log LINEAR scale.

    Area goes as the square of linear scale, so a benign 2x zoom is ``log 2`` of camera scale and
    ``log 4`` of object area.  Comparing the two directly (as the first draft did) classes that
    zoom as a CONFIRMED deformation — a false positive on exactly the footage the compensation
    exists for.  The tolerance is likewise on the linear scale and is doubled with it.
    """
    cam_scale = camera.scale_between(f0, f1)
    if cam_scale is None:
        return Corroboration(SUSPECTED, "no camera / depth evidence: the jump is uncompensated")
    expected_area = 2.0 * float(cam_scale)              # linear -> area
    tol = 2.0 * float(param(params, "art_camera_scale_tolerance"))
    residual = float(log_area_jump) - expected_area
    if abs(residual) <= tol:
        return Corroboration(EXPLAINED,
                             f"the camera's own scale change ({cam_scale:+.2f} linear, "
                             f"{expected_area:+.2f} in area) accounts for it")
    return Corroboration(CONFIRMED,
                         f"survives camera compensation (camera {expected_area:+.2f} in area, "
                         f"residual {residual:+.2f})")


def corroborate_motion(step_diag: float, f0: int, f1: int, camera: CameraTrack,
                       params: Optional[Dict[str, Any]] = None) -> Corroboration:
    shift = camera.shift_between(f0, f1)
    if shift is None:
        return Corroboration(SUSPECTED, "no camera motion evidence: the jump is uncompensated")
    tol = float(param(params, "art_camera_shift_tolerance"))
    if abs(float(step_diag)) <= abs(shift) + tol:
        return Corroboration(EXPLAINED, f"the camera moved {shift:.2f} diagonals across the step")
    return Corroboration(CONFIRMED, f"exceeds the camera's own motion ({shift:.2f} diagonals)")


def corroborate_colour(occluded: bool, luma_compensated: bool,
                       params: Optional[Dict[str, Any]] = None) -> Corroboration:
    if occluded:
        return Corroboration(EXPLAINED, "the object was partly covered: the mask samples something else")
    if luma_compensated:
        return Corroboration(CONFIRMED, "chromatic change with the global illumination removed")
    return Corroboration(SUSPECTED, "illumination change could not be removed")


# --------------------------------------------------------------------------
# folding corroboration into a metric's score
# --------------------------------------------------------------------------


def tally(classes: Iterable[str]) -> Dict[str, int]:
    out = {c: 0 for c in CLASSES}
    for c in classes:
        if c in out:
            out[c] += 1
    return out


def counted(cls: str, strictness: str) -> bool:
    """Does a violation of this class enter the score under ``strictness``?"""
    if cls == EXPLAINED:
        return False
    if strictness == STRICT_CONFIRMED_ONLY:
        return cls == CONFIRMED
    return True


def describe(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"version": CORROBORATION_VERSION, "enabled": bool(param(params, "art_corroboration")),
            "strictness": str(param(params, "art_strictness")),
            "sampling_aware": bool(param(params, "art_sampling_aware"))}
