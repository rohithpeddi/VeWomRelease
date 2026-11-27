"""
P1 — the participant set: identity beyond the focal actor (§4.2, §14 P1).

The r4.0 evaluator freezes ONE identity, the focal actor.  PRO needs identities for tools,
patients and destinations too, because an object-sensitive match — "the same cup" — cannot be
made on class alone: **two cups are not interchangeable**, and a comparison that treats them as
the same object will report a generation that poured into the wrong cup as a match.

So ``identity.match_actor`` is generalised to a participant SET: the focal actor plus every
object that a *preliminary, code-only* pass over the original names as a partner (§9.1 B0.2 —
contact partners of the actor, relation partners, hand-proximate objects; no MLLM, no thresholds,
because the thresholds are not derived yet and the annotations they gate do not exist).  The set
is frozen in Phase 0 BEFORE any L1 or L2 call and hashed into the agenda, and it is matched into
every other video by the same multi-cue matcher.

Two consequences the rest of the package depends on:

* **The final L2 pass may name an object outside the frozen set.**  It is recorded as a
  ``non_participant`` with class identity only and is never promoted within the run: a set change
  is a Phase 0 change and a re-run of the segment.  Otherwise the participant set would depend on
  the candidate, and §0.2 rule 1 would be gone.
* **Class agreement and instance agreement are recorded separately** everywhere a participant is
  compared (``match_level: instance | class | none``).  §7.1 says which level each match requires;
  a pair whose primary object is only class-matched can never be ``matched``, only ``substituted``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic.identity import (
    ACTOR_RESOLVED, MATCH_ABSENT, MATCH_AMBIGUOUS, MATCH_MATCHED, ActorMatch, ActorSpec,
    TrackView, cues_of, extract_tracks, frame_size, match_actor, select_actor,
)
from evaluation.agentic_pro.records import (
    IDENTITY_ABSENT, IDENTITY_AMBIGUOUS, IDENTITY_CLASS, IDENTITY_MATCHED, KIND_TRACK, EntityRef,
)
from evaluation.agentic_pro.taxonomy import TrackInventory, tier_of
from evaluation.scoring.common import canonical_label, norm_label

logger = logging.getLogger(__name__)

PARTICIPANTS_VERSION = "agentic_pro_participants_v1"

ROLE_ACTOR = "actor"
ROLE_PARTNER = "partner"

MATCH_LEVEL_INSTANCE = "instance"
MATCH_LEVEL_CLASS = "class"
MATCH_LEVEL_NONE = "none"

# -- P1b: tracker-split duplicate resolution (§3.3, §8.1) ------------------------------------
#
# Defaults, all in units that do not depend on the resolution: IoU, a fraction of the frame
# DIAGONAL, an area RATIO, and a frame gap in samples.  Overridable through ``rule_params``.
DUP_IOU_MIN = 0.3               #: co-visible boxes at this IoU or above are the same object
DUP_IOA_MIN = 0.6               #: ... or the smaller box is this far inside the larger one
DUP_GAP_FRAC = 0.02             #: ... or their centres are this close (frame diagonals)
DUP_AREA_RATIO_MAX = 4.0        #: and neither is this many times the area of the other
DUP_COVIS_FRAC = 0.5            #: on at least this fraction of the frames they share
DUP_REID_GAP_FRAMES = 15        #: a track that ends and one that starts within this many frames
DUP_REID_DIST_FRAC = 0.05       #: ... at this centre distance is one object the tracker split
DUP_REID_AREA_RATIO_MAX = 2.0

MERGE_COVISIBLE = "covisible_overlap"
MERGE_ADJACENT = "covisible_adjacent"
MERGE_REID = "reid_split"


@dataclass
class Participant:
    """One frozen identity.  ``spec`` is an ``ActorSpec`` so the r4.0 matcher applies unchanged."""

    pid: str                            # "P1", "P2", ...
    role: str = ROLE_PARTNER
    label: str = ""
    spec: ActorSpec = field(default_factory=ActorSpec)
    discovered_by: List[str] = field(default_factory=list)   # contact | relation | hand | actor
    tier: str = "unknown"

    @property
    def cls(self) -> str:
        return self.spec.cues.cls or canonical_label(norm_label(self.label))

    def to_dict(self) -> Dict[str, Any]:
        return {"pid": self.pid, "role": self.role, "label": self.label, "tier": self.tier,
                "discovered_by": list(self.discovered_by), "spec": self.spec.to_dict()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Participant":
        return cls(str(d.get("pid", "")), str(d.get("role", ROLE_PARTNER)), str(d.get("label", "")),
                   ActorSpec.from_dict(d.get("spec")), [str(x) for x in d.get("discovered_by") or []],
                   str(d.get("tier", "unknown")))


@dataclass
class ParticipantMatch:
    """How one participant resolved in one video.  ``absent`` is a real answer: the participant
    is outside this video's detection vocabulary, and every entry that needs it is
    ``unobservable`` — bounds, not erasure (G4)."""

    pid: str
    identity: str = IDENTITY_ABSENT
    track_id: str = ""
    label: str = ""
    score: float = 0.0
    margin: float = 0.0
    reason: str = ""
    in_vocabulary: bool = True

    @property
    def matched(self) -> bool:
        return self.identity == IDENTITY_MATCHED

    def to_dict(self) -> Dict[str, Any]:
        return {"pid": self.pid, "identity": self.identity, "track_id": self.track_id,
                "label": self.label, "score": round(float(self.score), 4),
                "margin": round(float(self.margin), 4), "reason": self.reason,
                "in_vocabulary": self.in_vocabulary}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParticipantMatch":
        return cls(str(d.get("pid", "")), str(d.get("identity", IDENTITY_ABSENT)),
                   str(d.get("track_id", "")), str(d.get("label", "")), float(d.get("score") or 0.0),
                   float(d.get("margin") or 0.0), str(d.get("reason", "")),
                   bool(d.get("in_vocabulary", True)))


@dataclass
class ParticipantSet:
    """The frozen set.  Its hash goes into ``agenda_sha256``: changing it is a Phase 0 change."""

    segment: str = ""
    participants: List[Participant] = field(default_factory=list)
    window: Tuple[int, int] = (0, 0)
    version: str = PARTICIPANTS_VERSION

    def __iter__(self):
        return iter(self.participants)

    def __len__(self) -> int:
        return len(self.participants)

    def by_pid(self, pid: str) -> Optional[Participant]:
        return next((p for p in self.participants if p.pid == pid), None)

    @property
    def actor(self) -> Optional[Participant]:
        return next((p for p in self.participants if p.role == ROLE_ACTOR), None)

    def required_labels(self) -> List[str]:
        """Classes the generated side's detection vocabulary must contain (``--discovery-union-root``).
        A participant whose class is missing there is ``absent``, and PRO says so rather than
        matching it to whatever else was detected."""
        return sorted({p.cls for p in self.participants if p.cls})

    def sha256(self) -> str:
        payload = json.dumps([{"pid": p.pid, "cls": p.cls, "role": p.role,
                               "cues": p.spec.cues.to_dict()} for p in self.participants],
                             sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {"segment": self.segment, "window": list(self.window), "version": self.version,
                "sha256": self.sha256(), "required_labels": self.required_labels(),
                "participants": [p.to_dict() for p in self.participants]}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ParticipantSet":
        d = dict(d or {})
        win = d.get("window") or (0, 0)
        return cls(str(d.get("segment", "")),
                   [Participant.from_dict(p) for p in d.get("participants") or []],
                   (int(win[0]), int(win[1])), str(d.get("version", PARTICIPANTS_VERSION)))


# ------------------------------------------------------------------------------------------
# B0.2 — preliminary, code-only participant discovery
# ------------------------------------------------------------------------------------------


def _contact_partner_ids(contacts: Optional[Dict[str, Any]], actor_track: str,
                         lo: int, hi: int) -> Set[str]:
    out: Set[str] = set()
    for ev in ((contacts or {}).get("contact_events") or []):
        if not isinstance(ev, dict):
            continue
        f = ev.get("start_frame", ev.get("frame"))
        if f is None or not (lo <= int(f) < hi):
            continue
        pair = [str(x) for x in (ev.get("pair") or [])]
        if len(pair) == 2 and actor_track in pair:
            out.add(pair[0] if pair[1] == actor_track else pair[1])
    return out


def _relation_partner_labels(relations: Optional[Dict[str, Any]], actor_label: str,
                             lo: int, hi: int) -> Set[str]:
    out: Set[str] = set()
    want = canonical_label(norm_label(actor_label))
    fr = (relations or {}).get("frame_relations") or {}
    for key, rows in fr.items():
        try:
            f = int(key)
        except (TypeError, ValueError):
            continue
        if not (lo <= f < hi):
            continue
        for e in rows or []:
            if not isinstance(e, dict):
                continue
            s = canonical_label(norm_label(str(e.get("source_label") or e.get("source") or "")))
            t = canonical_label(norm_label(str(e.get("target_label") or e.get("target") or "")))
            if s == want and t:
                out.add(t)
            elif t == want and s:
                out.add(s)
    return out


def _hand_proximate_ids(poses: Optional[Dict[str, Any]], tracks: Sequence[TrackView],
                        lo: int, hi: int, grasp_px: float, kp_conf: float) -> Set[str]:
    """Objects a wrist keypoint sits inside or within ``grasp_px`` of.  A hand-held object is a
    participant even when the contact detector never fired on it."""
    out: Set[str] = set()
    per_frame = (poses or {}).get("poses") or {}
    wrists: Dict[int, List[Tuple[float, float]]] = {}
    for key, persons in per_frame.items():
        try:
            f = int(key)
        except (TypeError, ValueError):
            continue
        if not (lo <= f < hi):
            continue
        pts: List[Tuple[float, float]] = []
        for p in persons or []:
            for kp in (p or {}).get("keypoints") or []:
                if isinstance(kp, (list, tuple)) and len(kp) >= 3 and float(kp[2]) >= kp_conf:
                    pts.append((float(kp[0]), float(kp[1])))
        if pts:
            wrists[f] = pts
    if not wrists:
        return out
    for t in tracks:
        for f, b in zip(t.frames, t.boxes):
            for (x, y) in wrists.get(f, ()):
                if (b[0] - grasp_px) <= x <= (b[2] + grasp_px) and (b[1] - grasp_px) <= y <= (b[3] + grasp_px):
                    out.add(t.tid)
                    break
            if t.tid in out:
                break
    return out


def discover_participants(tracker: Dict[str, Any], window: Tuple[int, int], *, segment: str = "",
                          focal_labels: Sequence[str] = ("person", "hand"),
                          meta: Optional[Dict[str, Any]] = None,
                          contacts: Optional[Dict[str, Any]] = None,
                          relations: Optional[Dict[str, Any]] = None,
                          poses: Optional[Dict[str, Any]] = None,
                          appearance: Optional[Dict[str, Any]] = None,
                          cfg: Optional[Dict[str, Any]] = None,
                          fps: float = 0.0, max_participants: int = 8,
                          grasp_px: float = 24.0, kp_conf: float = 0.3) -> ParticipantSet:
    """§9.1 B0.2 -> B0.3.  Code only: no MLLM call, and no threshold read.

    The preliminary pass must not read a threshold because the thresholds are derived from bank
    statistics that are collected with the participant set already frozen (B0.5 depends on B0.3).
    Discovery therefore uses only structural facts: who the actor touches, who stands in a
    relation to it, and what a hand is holding.
    """
    lo, hi = int(window[0]), int(window[1])
    actor_spec = select_actor(tracker, (lo, hi), focal_labels, segment=segment, meta=meta,
                              contacts=contacts, appearance=appearance, cfg=cfg, fps=fps)
    tracks = extract_tracks(tracker, lo, hi)
    by_id = {t.tid: t for t in tracks}
    w, h = frame_size(tracks, meta)

    out = ParticipantSet(segment=segment, window=(lo, hi))
    if actor_spec.status == ACTOR_RESOLVED and actor_spec.track_id:
        out.participants.append(Participant("P1", ROLE_ACTOR, actor_spec.label, actor_spec,
                                            ["actor"], tier_of(actor_spec.label)))
    else:
        logger.warning("segment %s: focal actor is %s (%s); the participant set has no actor",
                       segment, actor_spec.status, actor_spec.reason)

    found: Dict[str, List[str]] = {}
    if actor_spec.track_id:
        for tid in _contact_partner_ids(contacts, actor_spec.track_id, lo, hi):
            found.setdefault(tid, []).append("contact")
    rel_labels = _relation_partner_labels(relations, actor_spec.label, lo, hi)
    for t in tracks:
        if t.cls in rel_labels:
            found.setdefault(t.tid, []).append("relation")
    for tid in _hand_proximate_ids(poses, tracks, lo, hi, grasp_px, kp_conf):
        found.setdefault(tid, []).append("hand")
    found.pop(actor_spec.track_id, None)

    # largest first: a partner that fills more of the frame is the one a comparison turns on
    ranked = sorted(found.items(), key=lambda kv: (-(by_id[kv[0]].mean_area() if kv[0] in by_id else 0.0), kv[0]))
    for tid, how in ranked[: max(0, max_participants - len(out.participants))]:
        t = by_id.get(tid)
        if t is None:
            continue
        cues = cues_of(t, w, h, (lo, hi), contacts, appearance)
        spec = ActorSpec(segment=segment, status=ACTOR_RESOLVED, track_id=t.tid, label=t.label,
                         labels=[t.cls], reference_frame=t.frames[t.n // 2],
                         box=list(t.boxes[t.n // 2]), cues=cues, window=(lo, hi),
                         margin=1.0, salience=cues.area_frac,
                         reason=f"partner of the actor by {'+'.join(sorted(set(how)))}")
        out.participants.append(Participant(f"P{len(out.participants) + 1}", ROLE_PARTNER, t.label,
                                            spec, sorted(set(how)), tier_of(t.label)))
    logger.info("segment %s: froze %d participants (%s)", segment, len(out),
                ", ".join(f"{p.pid}={p.label}" for p in out))
    return out


# ------------------------------------------------------------------------------------------
# Matching the frozen set into another video
# ------------------------------------------------------------------------------------------


def _vocabulary_of(tracker: Dict[str, Any]) -> Set[str]:
    return {canonical_label(norm_label(str((tr or {}).get("label") or "")))
            for tr in ((tracker or {}).get("tracks") or {}).values()}


def match_participants(pset: ParticipantSet, tracker: Dict[str, Any], window: Tuple[int, int], *,
                       meta: Optional[Dict[str, Any]] = None,
                       contacts: Optional[Dict[str, Any]] = None,
                       appearance: Optional[Dict[str, Any]] = None,
                       cfg: Optional[Dict[str, Any]] = None) -> Dict[str, ParticipantMatch]:
    """Every participant's identity in one video: ``matched`` | ``ambiguous`` | ``absent``.

    A participant whose CLASS is not in this video's detection vocabulary is ``absent`` with
    ``in_vocabulary: False`` — the distinction matters because "the generation did not do it" and
    "the tools could not have seen it" are different facts and only the second is unknown mass.
    """
    vocab = _vocabulary_of(tracker)
    out: Dict[str, ParticipantMatch] = {}
    for p in pset:
        if p.cls and p.cls not in vocab:
            out[p.pid] = ParticipantMatch(p.pid, IDENTITY_ABSENT, "", p.label, 0.0, 0.0,
                                          f"class {p.cls!r} outside this video's detection vocabulary",
                                          in_vocabulary=False)
            continue
        m: ActorMatch = match_actor(p.spec, tracker, window, meta=meta, contacts=contacts,
                                    appearance=appearance, cfg=cfg)
        identity = {MATCH_MATCHED: IDENTITY_MATCHED, MATCH_AMBIGUOUS: IDENTITY_AMBIGUOUS,
                    MATCH_ABSENT: IDENTITY_ABSENT}.get(m.status, IDENTITY_ABSENT)
        out[p.pid] = ParticipantMatch(p.pid, identity, m.track_id, m.label or p.label,
                                      m.score, m.margin, m.reason, in_vocabulary=True)
    return out


def match_level(a: Optional[EntityRef], b: Optional[EntityRef]) -> str:
    """``instance`` | ``class`` | ``none`` (§4.2, §7.1).

    ``instance`` requires participant correspondence on BOTH sides: the same frozen participant,
    matched in each video.  Same canonical label with an unmatched or ambiguous instance is
    ``class`` and scores only ``class_credit`` — which is what stops two cups being silently the
    same cup.
    """
    if a is None and b is None:
        return MATCH_LEVEL_NONE
    if a is None or b is None:
        return MATCH_LEVEL_NONE
    if (a.participant and a.participant == b.participant
            and a.identity == IDENTITY_MATCHED and b.identity == IDENTITY_MATCHED):
        return MATCH_LEVEL_INSTANCE
    la = canonical_label(norm_label(a.label))
    lb = canonical_label(norm_label(b.label))
    if la and la == lb:
        return MATCH_LEVEL_CLASS
    return MATCH_LEVEL_NONE


def build_inventory(tracker: Dict[str, Any], window: Tuple[int, int],
                    matches: Optional[Dict[str, ParticipantMatch]] = None,
                    max_tracks: int = 40) -> TrackInventory:
    """The track inventory the prompts show and the parser grounds against (§3.4)."""
    lo, hi = int(window[0]), int(window[1])
    inv = TrackInventory()
    by_track_pid = {m.track_id: pid for pid, m in (matches or {}).items() if m.track_id}
    for t in extract_tracks(tracker, lo, hi)[:max_tracks]:
        inv.labels[t.tid] = t.label
        inv.boxes[t.tid] = {f: list(b) for f, b in zip(t.frames, t.boxes)}
        inv.first_frame[t.tid] = t.frames[0]
        if t.tid in by_track_pid:
            inv.participants[t.tid] = by_track_pid[t.tid]
    return inv


def entity_for(pid: str, pset: ParticipantSet, matches: Dict[str, ParticipantMatch],
               role: str = "subject") -> Optional[EntityRef]:
    """A frozen participant as a grounded :class:`EntityRef` in one video."""
    p = pset.by_pid(pid)
    m = matches.get(pid)
    if p is None or m is None:
        return None
    if not m.track_id:
        return EntityRef(KIND_TRACK, "", p.label, role, m.identity, pid)
    return EntityRef(KIND_TRACK, m.track_id, m.label or p.label, role, m.identity, pid)


def non_participant(entity: EntityRef) -> EntityRef:
    """An object the final L2 pass named that the frozen set does not hold (§4.2).

    It is recorded with class identity only and is NEVER promoted within the run: promoting it
    would make the participant set depend on the candidate, which is exactly what §0.2 rule 1
    forbids.  A set change is a Phase 0 change and a re-run of the segment.
    """
    entity.participant = ""
    entity.identity = IDENTITY_CLASS
    return entity


# ------------------------------------------------------------------------------------------
# P1b — tracker-split duplicate resolution: one PHYSICAL object, one rule subject
# ------------------------------------------------------------------------------------------
#
# The frozen entity universe of a 22 s CaptainCook clip held 133 identities, most of them one
# physical object the tracker had split across many ids: `other:bottle#0..#14`,
# `other:knife#0..#6`, `other:object#0..#33`.  Every rule of §3.3 takes an entity as its SUBJECT,
# and the pairwise rules (`depth.overlap_order_conflict`, `topology.cng_illegal_transition`,
# `contact.stationary_gap`) take a PAIR, so a factor of k in the entity count is a factor of k to
# k^2 in the candidate count.  That is how one clip raised 1831 candidates for a cap of 24: the
# cap, not the evidence, decided what got measured, and the 1735 `omitted` candidates each put
# their full mass in the gap between the bounds, so the interval collapsed to [0, 1].
#
# Merging duplicates is the one reduction that removes NO evidence.  The physical object is still
# a rule subject, still carries every member's exposure cells (the merged candidate names every
# member as an entity, so `Exposure.cells_of` covers all of them), and its boxes are the union of
# the members' — so a defect on any fragment is still a defect on the object.  Nothing has to be
# recorded `unobservable`, because nothing stopped being looked at.  Contrast the weight floor in
# `taxonomy.subject_policy`, which DOES stop looking and therefore DOES need that bookkeeping.
#
# Two frozen participants are never merged into each other.  The participant set is instance
# identity (§4.2: "two cups are not interchangeable"), and merging P2 into P3 would make a
# generation that poured into the wrong cup look like a match.  A non-participant fragment MAY
# merge into a participant, and the participant is then the group's representative, so P2 keeps
# its id and absorbs its own fragments.


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def _box_ioa(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over the SMALLER area: a part of an object sits inside the whole at a low IoU."""
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    smaller = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
    return inter / smaller if smaller > 0 else 0.0


def _centre(b: Sequence[float]) -> Tuple[float, float]:
    return ((float(b[0]) + float(b[2])) / 2.0, (float(b[1]) + float(b[3])) / 2.0)


def _ratio(x: float, y: float) -> float:
    lo, hi = min(abs(x), abs(y)), max(abs(x), abs(y))
    return (hi / lo) if lo > 1e-9 else float("inf")


@dataclass
class EntityGroup:
    """One physical object, as the set of tracker ids for it.

    ``gid`` is the representative's track id — a participant when the group holds one, otherwise
    the largest member — so a group is always named by something that exists in the tracker cache
    and the canonical-identity map of §8.1 keeps working unchanged.
    """

    gid: str
    cls: str = ""
    label: str = ""
    members: List[str] = field(default_factory=list)      # representative first
    participant: str = ""                                 # "P2" when the group holds one
    reasons: List[str] = field(default_factory=list)      # why the members were joined

    @property
    def split(self) -> bool:
        return len(self.members) > 1

    def to_dict(self) -> Dict[str, Any]:
        return {"gid": self.gid, "cls": self.cls, "label": self.label,
                "members": list(self.members), "participant": self.participant,
                "reasons": sorted(set(self.reasons))}


@dataclass
class EntityGroups:
    """The whole partition, plus the reverse map every consumer needs.

    ``of_track`` is total over the tracks it was built from: an unmerged track is its own group,
    so a caller can rewrite any track id to its canonical subject without a membership test.
    """

    groups: List[EntityGroup] = field(default_factory=list)
    of_track: Dict[str, str] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    version: str = PARTICIPANTS_VERSION

    def __iter__(self):
        return iter(self.groups)

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def n_tracks(self) -> int:
        return len(self.of_track)

    @property
    def n_merged_away(self) -> int:
        """How many track ids stopped being subjects of their own — the reduction, stated."""
        return max(0, self.n_tracks - len(self.groups))

    def by_gid(self, gid: str) -> Optional[EntityGroup]:
        return next((g for g in self.groups if g.gid == gid), None)

    def members_of(self, gid: str) -> List[str]:
        g = self.by_gid(gid)
        return list(g.members) if g is not None else ([gid] if gid in self.of_track else [])

    def canonical(self, track_id: str) -> str:
        return self.of_track.get(str(track_id), str(track_id))

    def to_dict(self) -> Dict[str, Any]:
        return {"n_tracks": self.n_tracks, "n_groups": len(self.groups),
                "n_merged_away": self.n_merged_away, "params": dict(self.params),
                "version": self.version,
                "split_groups": [g.to_dict() for g in self.groups if g.split]}


def _same_object(a: TrackView, b: TrackView, diag: float, p: Dict[str, Any]) -> str:
    """The MERGE_* reason that joins these two tracks, or the empty string: they are two objects.

    Three deterministic tests, one per tracker failure mode:

    * **co-visible overlap** — both boxes exist on the frames the tracks share and coincide there.
      A detector that fires twice on one bottle gives two boxes at a high IoU on every frame.
    * **co-visible adjacency / containment** — the boxes abut, or the smaller sits inside the
      larger (a handle tracked apart from its pan).  IoU is low for a part inside a whole, so
      intersection-over-smaller-area carries that case.
    * **re-id split** — the tracks are temporally disjoint and the later starts where the earlier
      stopped, within a few frames.  That is one trajectory with a new id, not a second object
      appearing exactly where the first vanished.

    Every test also bounds the AREA RATIO, because two boxes of wildly different size are not one
    object however much they overlap: a bowl inside a frame-filling `object` blob stays separate.
    """
    if a.cls != b.cls or not a.cls:
        return ""
    ia = {f: i for i, f in enumerate(a.frames)}
    shared = [f for f in b.frames if f in ia]
    ratio_max = float(p.get("dup_area_ratio_max", DUP_AREA_RATIO_MAX))
    if shared:
        if _ratio(a.mean_area(), b.mean_area()) > ratio_max:
            return ""
        ib = {f: i for i, f in enumerate(b.frames)}
        gap = float(p.get("dup_gap_frac", DUP_GAP_FRAC)) * diag
        n_iou = n_near = 0
        for f in shared:
            ba, bb = a.boxes[ia[f]], b.boxes[ib[f]]
            if _box_iou(ba, bb) >= float(p.get("dup_iou_min", DUP_IOU_MIN)):
                n_iou += 1
            elif _box_ioa(ba, bb) >= float(p.get("dup_ioa_min", DUP_IOA_MIN)):
                n_near += 1
            else:
                (x0, y0), (x1, y1) = _centre(ba), _centre(bb)
                if math.hypot(x1 - x0, y1 - y0) <= gap:
                    n_near += 1
        need = float(p.get("dup_covis_frac", DUP_COVIS_FRAC)) * len(shared)
        if n_iou >= need:
            return MERGE_COVISIBLE
        if (n_iou + n_near) >= need:
            return MERGE_ADJACENT
        return ""
    # temporally disjoint: a re-id split, or two objects never seen together
    first, second = (a, b) if a.frames[-1] <= b.frames[0] else (b, a)
    n_gap = second.frames[0] - first.frames[-1]
    if n_gap < 0 or n_gap > int(p.get("dup_reid_gap_frames", DUP_REID_GAP_FRAMES)):
        return ""
    if _ratio(first.mean_area(), second.mean_area()) > float(
            p.get("dup_reid_area_ratio_max", DUP_REID_AREA_RATIO_MAX)):
        return ""
    (x0, y0), (x1, y1) = _centre(first.boxes[-1]), _centre(second.boxes[0])
    if math.hypot(x1 - x0, y1 - y0) <= float(p.get("dup_reid_dist_frac", DUP_REID_DIST_FRAC)) * diag:
        return MERGE_REID
    return ""


def resolve_duplicates(tracks: Sequence[TrackView], width: float, height: float, *,
                       participants: Optional[Dict[str, str]] = None,
                       params: Optional[Dict[str, Any]] = None) -> EntityGroups:
    """Partition ``tracks`` into physical objects (the flood fix; §3.3, §8.1).

    Deterministic union-find over :func:`_same_object`.  Given the same tracker cache it returns
    the same partition, so it never makes the evaluation depend on the run.

    ``participants`` is the ``{track_id: pid}`` map the rules already carry.  Two tracks that are
    both frozen participants are never joined — that would erase an instance distinction the whole
    comparison rests on — and a group holding a participant is represented BY the participant.
    """
    p = {k: v for k, v in (params or {}).items()}
    pids = dict(participants or {})
    diag = math.hypot(max(1.0, float(width)), max(1.0, float(height)))
    order = [t for t in tracks if t.n]
    parent = {t.tid: t.tid for t in order}
    reasons: Dict[Tuple[str, str], str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    # group by class first: `_same_object` rejects cross-class pairs anyway, and this turns an
    # O(n^2) sweep over 133 tracks into O(sum_c n_c^2) over the classes
    by_cls: Dict[str, List[TrackView]] = {}
    for t in order:
        by_cls.setdefault(t.cls, []).append(t)
    for cls, group in by_cls.items():
        if not cls or len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a.tid in pids and b.tid in pids:
                    continue                         # two frozen identities are two objects
                why = _same_object(a, b, diag, p)
                if why:
                    reasons[(a.tid, b.tid)] = why
                    union(a.tid, b.tid)

    by_root: Dict[str, List[TrackView]] = {}
    for t in order:
        by_root.setdefault(find(t.tid), []).append(t)

    out = EntityGroups(params={
        "dup_iou_min": float(p.get("dup_iou_min", DUP_IOU_MIN)),
        "dup_ioa_min": float(p.get("dup_ioa_min", DUP_IOA_MIN)),
        "dup_gap_frac": float(p.get("dup_gap_frac", DUP_GAP_FRAC)),
        "dup_covis_frac": float(p.get("dup_covis_frac", DUP_COVIS_FRAC)),
        "dup_area_ratio_max": float(p.get("dup_area_ratio_max", DUP_AREA_RATIO_MAX)),
        "dup_reid_gap_frames": int(p.get("dup_reid_gap_frames", DUP_REID_GAP_FRAMES))})
    for members in by_root.values():
        # the representative is the participant when there is one, else the largest member; ties
        # break on the track id so the choice never depends on dict order
        ranked = sorted(members, key=lambda t: (0 if t.tid in pids else 1, -t.mean_area(), t.tid))
        rep = ranked[0]
        ids = [t.tid for t in ranked]
        why = sorted({r for (x, y), r in reasons.items() if x in ids and y in ids})
        out.groups.append(EntityGroup(rep.tid, rep.cls, rep.label, ids, pids.get(rep.tid, ""), why))
    out.groups.sort(key=lambda g: g.gid)
    for g in out.groups:
        for m in g.members:
            out.of_track[m] = g.gid
    if out.n_merged_away:
        logger.info("duplicate resolution: %d tracks -> %d physical objects (%d ids absorbed)",
                    out.n_tracks, len(out.groups), out.n_merged_away)
    return out


def merged_view(group: EntityGroup, by_id: Dict[str, TrackView]) -> TrackView:
    """One :class:`TrackView` per group: the UNION box per frame, under the representative's id.

    The union is the honest extent of the physical object the tracker split, and it is what makes
    the merge lossless for the geometry rules — a fragment that hovers is inside an object that
    hovers.  The members' own ids are not discarded: the caller attaches them to the candidate as
    entities, so every member's exposure cells still carry the defect's mass (§8.1).
    """
    rep = by_id.get(group.gid) or TrackView(tid=group.gid, label=group.label, cls=group.cls)
    if len(group.members) < 2:
        return rep
    boxes: Dict[int, List[float]] = {}
    for m in group.members:
        t = by_id.get(m)
        if t is None:
            continue
        for f, b in zip(t.frames, t.boxes):
            cur = boxes.get(f)
            boxes[f] = [min(cur[0], b[0]), min(cur[1], b[1]),
                        max(cur[2], b[2]), max(cur[3], b[3])] if cur else list(b)
    frames = sorted(boxes)
    return TrackView(tid=group.gid, label=rep.label or group.label, cls=rep.cls or group.cls,
                     frames=frames, boxes=[boxes[f] for f in frames])
