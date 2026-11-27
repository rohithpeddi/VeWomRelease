"""
The anomaly taxonomy: precedence, defect identity, extent, grounding (§2, §3.4).

Four jobs, all of them code's and none of them the model's:

1. **mechanism -> category.**  The L1 scan is asked for the MECHANISM; this module maps it onto
   the taxonomy through the closed list.  The model's own category is recorded for the agreement
   study and never used (§3.4).
2. **Precedence** (§2.2).  The first matching rule decides the category of ONE defect, so the
   C1/C2, C4/C7 and C4/C5/C6 boundaries are decided identically every time rather than by
   whichever channel spoke first.
3. **Defect identity** (§2.2).  Two records are the same defect iff they share a mechanism, share
   a participant and their evidence overlaps.  Category and span overlap alone never merge them:
   a cup that both hovers and flickers in the same second is TWO defects.
4. **Grounding** (§0.3 rule 8).  Concreteness is enforced by the PARSER, not requested in the
   prompt.  An annotation without a category, a frame span inside the timeline, at least one
   grounded entity, a mechanism from the closed list and at least one cited eid is rejected and
   re-asked once; a second failure is ``ungrounded`` and excluded.  "The motion looks unnatural"
   is not an annotation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

from evaluation.agentic_pro.records import (
    IMPACT_NONE, KIND_TRACK, KIND_VISUAL, NOT_APPLICABLE, PROPOSER_BOTH, UNOBSERVABLE,
    AnomalyAnnotation, EntityRef, Span, merge_lineage,
)

logger = logging.getLogger(__name__)

TAXONOMY_VERSION = "agentic_pro_taxonomy_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "evaluation"
TAXONOMY_FILE = "agentic_pro_taxonomy.yaml"
VOCABULARY_FILE = "agentic_pro_vocabulary.yaml"
MECHANISMS_FILE = "agentic_pro_mechanisms.yaml"
RUBRICS_FILE = "agentic_pro_rubrics.yaml"
CONFIG_FILE = "agentic_pro.yaml"

CATEGORIES: Tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")


def _load(name: str, config_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(config_dir or CONFIG_DIR) / name
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class Taxonomy:
    """The frozen annotation vocabulary, loaded once per run and hashed into ``evaluator_version``."""

    categories: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    precedence: List[Dict[str, Any]] = field(default_factory=list)
    defect_identity: Dict[str, Any] = field(default_factory=dict)
    extent_cfg: Dict[str, Any] = field(default_factory=dict)
    w_extent: Dict[Any, float] = field(default_factory=dict)
    w_impact: Dict[str, float] = field(default_factory=dict)
    rubric_mechanism_to_category: Dict[str, Dict[str, str]] = field(default_factory=dict)
    precheck_to_anomaly: Dict[str, Dict[str, str]] = field(default_factory=dict)
    vocabulary: Dict[str, Any] = field(default_factory=dict)

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def load(cls, config_dir: Optional[Path] = None) -> "Taxonomy":
        tax = _load(TAXONOMY_FILE, config_dir)
        vocab = _load(VOCABULARY_FILE, config_dir)
        return cls(categories=dict(tax.get("categories") or {}),
                   precedence=list(tax.get("precedence") or []),
                   defect_identity=dict(tax.get("defect_identity") or {}),
                   extent_cfg=dict(tax.get("extent") or {}),
                   w_extent={int(k) if str(k).isdigit() else k: float(v)
                             for k, v in (tax.get("w_extent") or {}).items()},
                   w_impact={str(k): float(v) for k, v in (tax.get("w_impact") or {}).items()},
                   rubric_mechanism_to_category=dict(tax.get("rubric_mechanism_to_category") or {}),
                   precheck_to_anomaly=dict(tax.get("precheck_to_anomaly") or {}),
                   vocabulary=vocab)

    # -- mechanism <-> category ---------------------------------------------------------------
    @property
    def mechanism_index(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for cid, spec in self.categories.items():
            for m in spec.get("mechanisms") or []:
                out.setdefault(str(m), cid)
        return out

    def category_of_mechanism(self, mechanism: str) -> Optional[str]:
        """Closed-list lookup.  An unknown mechanism is C8 with the free text kept (§2.1)."""
        return self.mechanism_index.get(str(mechanism or "").strip().lower())

    def mechanisms_of(self, category: str) -> List[str]:
        return [str(m) for m in (self.categories.get(category) or {}).get("mechanisms") or []]

    def mechanism_family(self, mechanism: str) -> str:
        """The family two looks must agree on (§3.5): the mechanism's own category."""
        return self.category_of_mechanism(mechanism) or "C8"

    def may_propose(self, category: str, proposer: str) -> bool:
        allowed = (self.categories.get(category) or {}).get("proposers") or []
        kind = "mllm" if "mllm" in proposer else "tool"
        return kind in allowed

    def render_table(self) -> str:
        """The taxonomy as the L1 scan prompt shows it (definition + mechanisms, no scores)."""
        rows = []
        for cid in CATEGORIES:
            spec = self.categories.get(cid) or {}
            mechs = ", ".join(self.mechanisms_of(cid)) or "(free text, at most 12 words)"
            rows.append(f"{cid} {spec.get('name', '')}: {spec.get('definition', '').strip()}\n"
                        f"    not: {spec.get('exclusion', '-')}\n    mechanisms: {mechs}")
        return "\n".join(rows)

    # -- extent -------------------------------------------------------------------------------
    def extent_of(self, duration_s: float, weight: float) -> int:
        """§2.3.  1 = brief AND small; 3 = long OR large; 2 otherwise.  Code decides, never the MLLM."""
        small = self.extent_cfg.get("small") or {}
        large = self.extent_cfg.get("large") or {}
        if duration_s >= float(large.get("min_span_s", 1.0)) or weight >= float(large.get("min_weight", 0.5)):
            return 3
        if duration_s <= float(small.get("max_span_s", 0.3)) and weight < float(small.get("max_weight", 0.15)):
            return 1
        return 2


@lru_cache(maxsize=4)
def load_taxonomy(config_dir: Optional[str] = None) -> Taxonomy:
    return Taxonomy.load(Path(config_dir) if config_dir else None)


@lru_cache(maxsize=4)
def load_vocabulary(config_dir: Optional[str] = None) -> Dict[str, Any]:
    return _load(VOCABULARY_FILE, Path(config_dir) if config_dir else None)


@lru_cache(maxsize=4)
def load_mechanisms(config_dir: Optional[str] = None) -> Dict[str, Any]:
    return _load(MECHANISMS_FILE, Path(config_dir) if config_dir else None)


@lru_cache(maxsize=4)
def load_rubrics(config_dir: Optional[str] = None) -> Dict[str, Any]:
    return _load(RUBRICS_FILE, Path(config_dir) if config_dir else None)


@lru_cache(maxsize=4)
def load_config(config_dir: Optional[str] = None) -> Dict[str, Any]:
    return _load(CONFIG_FILE, Path(config_dir) if config_dir else None)


# ------------------------------------------------------------------------------------------
# Class tiers (§3.3, §6.2)
# ------------------------------------------------------------------------------------------


def tier_of(label: str, vocab: Optional[Dict[str, Any]] = None) -> str:
    """rigid | deformable | liquid | granular | immovable | person | unknown.

    The tier decides whether a rule may fire at all: ``no_response`` does not apply to an
    immovable patient, ``implausible_deformation`` applies only to a rigid one, and a
    ``deform/*`` rubric applies only to a deformable, granular or liquid one.
    """
    v = vocab if vocab is not None else load_vocabulary()
    name = str(label or "").strip().lower().replace(" ", "_")
    for tier, labels in (v.get("tiers") or {}).items():
        if name in {str(x).lower() for x in labels or []}:
            return str(tier)
    return "unknown"


def is_support_class(label: str, vocab: Optional[Dict[str, Any]] = None) -> bool:
    v = vocab if vocab is not None else load_vocabulary()
    return str(label or "").strip().lower() in {str(x).lower() for x in v.get("support_classes") or []}


def is_undetected_support(label: str, vocab: Optional[Dict[str, Any]] = None) -> bool:
    """A surface the detector vocabulary does not contain: the `support` rule is ``unobservable``,
    never ``implausible`` (§6.2, G2)."""
    v = vocab if vocab is not None else load_vocabulary()
    return str(label or "").strip().lower() in {str(x).lower() for x in v.get("support_classes_undetected") or []}


def is_transparent(label: str, vocab: Optional[Dict[str, Any]] = None) -> bool:
    v = vocab if vocab is not None else load_vocabulary()
    return str(label or "").strip().lower() in {str(x).lower() for x in v.get("transparent_classes") or []}


def canonical_verb(raw: str, vocab: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """``(canonical_verb, state_change_type)``; ``("", "")`` when the verb is out of vocabulary.

    An out-of-vocabulary verb is NOT guessed at here: the caller keeps it under ``verb_raw`` and
    asks the model for its family in a one-token follow-up, then records a vocabulary proposal.
    """
    v = vocab if vocab is not None else load_vocabulary()
    lemma = str(raw or "").strip().lower().replace("-", "_")
    verb = (v.get("verb_lemmas") or {}).get(lemma) or (v.get("verb_lemmas") or {}).get(lemma.replace("_", " "))
    if not verb:
        return "", ""
    return str(verb), str((v.get("verb_state_change") or {}).get(verb, ""))


# ------------------------------------------------------------------------------------------
# §2.2 Precedence
# ------------------------------------------------------------------------------------------


@dataclass
class DefectFeatures:
    """What the precedence rules test.  Every field is a CODE observation, not a model claim;
    an unknown field is ``None`` and a rule that needs it simply does not match."""

    existence_change: bool = False          # ceases to exist, comes into existence, doubles, swaps
    depth_order_conflict: bool = False      # overlap the depth order forbids
    unsupported: Optional[bool] = None
    stationary: Optional[bool] = None
    accelerating_wrongly: Optional[bool] = None
    response_present: Optional[bool] = None
    response_timing_wrong: Optional[bool] = None
    response_dynamics_wrong: Optional[bool] = None
    shape_change: Optional[bool] = None
    material_class: Optional[bool] = None   # cloth, liquid, dough...
    rigid_class: Optional[bool] = None
    fine_detail_only: Optional[bool] = None

    def test(self, name: str) -> bool:
        return {
            "existence_or_identity_change": lambda: bool(self.existence_change),
            "depth_order_forbidden_overlap": lambda: bool(self.depth_order_conflict),
            "unsupported_and_stationary": lambda: bool(self.unsupported) and bool(self.stationary),
            "unsupported_and_accelerating": lambda: bool(self.unsupported) and bool(self.accelerating_wrongly),
            "response_present_wrong_time": lambda: bool(self.response_present) and bool(self.response_timing_wrong),
            "response_present_wrong_dynamics": lambda: (bool(self.response_present)
                                                        and not bool(self.response_timing_wrong)
                                                        and bool(self.response_dynamics_wrong)),
            "response_absent": lambda: self.response_present is False,
            "material_shape_change": lambda: bool(self.shape_change) and bool(self.material_class),
            "rigid_geometry_change": lambda: (bool(self.shape_change) and bool(self.rigid_class)
                                              and not bool(self.fine_detail_only)),
            "fine_detail_change": lambda: bool(self.fine_detail_only),
            "fallback": lambda: True,
        }.get(name, lambda: False)()


def apply_precedence(mechanism: str, features: Optional[DefectFeatures] = None,
                     taxonomy: Optional[Taxonomy] = None) -> Tuple[str, str]:
    """``(category, mechanism)`` for ONE defect (§2.2).

    The mechanism's own closed-list category is the default; the precedence rules override it
    only when their test matches, which is what keeps the C1/C2, C4/C7 and C4/C5/C6 boundaries
    from depending on which channel proposed the defect.
    """
    tax = taxonomy or load_taxonomy()
    mech = str(mechanism or "").strip().lower()
    default = tax.category_of_mechanism(mech)
    if features is not None:
        for rule in tax.precedence:
            name = str(rule.get("test", ""))
            if name == "fallback":
                break                                  # only reached below, when nothing else matched
            if features.test(name):
                cat = str(rule.get("category"))
                out_mech = str(rule.get("mechanism") or mech)
                if out_mech not in tax.mechanisms_of(cat):
                    out_mech = (tax.mechanisms_of(cat) or ["other"])[0]
                return cat, out_mech
    if default:
        return default, mech
    return "C8", "other"


# ------------------------------------------------------------------------------------------
# §2.2 Defect identity
# ------------------------------------------------------------------------------------------


def same_defect(a: AnomalyAnnotation, b: AnomalyAnnotation,
                taxonomy: Optional[Taxonomy] = None) -> bool:
    """Are these two records ONE defect?  All three conditions, never two of them.

    Same mechanism (after precedence) AND a shared participant AND overlapping evidence
    (span IoU >= 0.3 and a common eid or a common proposer check).  Two records with the same
    category and overlapping spans but different mechanisms, or different participants, remain
    two annotations.
    """
    tax = taxonomy or load_taxonomy()
    ident = tax.defect_identity or {}
    if a.mechanism != b.mechanism:
        return False
    if not (a.participants & b.participants):
        return False
    ev = ident.get("evidence_overlap") or {}
    if a.span.iou(b.span) < float(ev.get("span_iou_min", 0.3)):
        return False
    common_eid = bool(set(a.evidence) & set(b.evidence))
    common_check = bool(a.proposer_check and a.proposer_check == b.proposer_check)
    return common_eid or common_check


def merge_defect(first: AnomalyAnnotation, later: AnomalyAnnotation) -> AnomalyAnnotation:
    """Fold ``later`` into ``first``: evidence and looks appended, ``proposer: both`` when they
    differ, the span widened to the union.  The earlier record keeps its id."""
    first.evidence = sorted(set(first.evidence) | set(later.evidence))
    first.lineage = merge_lineage(first.lineage, later.lineage)
    first.looks = list(first.looks) + list(later.looks)
    seen = {e.key() for e in first.entities}
    first.entities.extend(e for e in later.entities if e.key() not in seen)
    if first.proposer != later.proposer:
        first.proposer = PROPOSER_BOTH
    if not first.proposer_check:
        first.proposer_check = later.proposer_check
    first.span = Span(min(first.span.start_frame, later.span.start_frame),
                      max(first.span.end_frame, later.span.end_frame),
                      min(first.span.start_s, later.span.start_s),
                      max(first.span.end_s, later.span.end_s))
    if not first.description:
        first.description = later.description
    return first


def dedup(annotations: Sequence[AnomalyAnnotation],
          taxonomy: Optional[Taxonomy] = None) -> List[AnomalyAnnotation]:
    """One defect, one annotation (§0.3 rule 9).  Order is preserved; later records merge back."""
    tax = taxonomy or load_taxonomy()
    out: List[AnomalyAnnotation] = []
    for cand in annotations:
        for kept in out:
            if same_defect(kept, cand, tax):
                merge_defect(kept, cand)
                break
        else:
            out.append(cand)
    return out


# ------------------------------------------------------------------------------------------
# §3.4 Grounding and provisional entities
# ------------------------------------------------------------------------------------------


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a[:4])
    bx0, by0, bx1, by1 = (float(v) for v in b[:4])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackInventory:
    """The tracks a video holds, as the prompts show them and the parser grounds against."""

    labels: Dict[str, str] = field(default_factory=dict)              # track id -> label
    boxes: Dict[str, Dict[int, List[float]]] = field(default_factory=dict)   # track id -> {frame: box}
    participants: Dict[str, str] = field(default_factory=dict)        # track id -> "P1"..
    first_frame: Dict[str, int] = field(default_factory=dict)

    def render(self, frames: Optional[Sequence[int]] = None) -> str:
        rows = []
        for tid, label in sorted(self.labels.items()):
            p = f" [{self.participants[tid]}]" if tid in self.participants else ""
            rows.append(f"{tid}: {label}{p}")
        return "\n".join(rows) or "(no tracked objects in this window)"

    def box_at(self, tid: str, frame: int, tol: int = 3) -> Optional[List[float]]:
        boxes = self.boxes.get(tid) or {}
        if frame in boxes:
            return boxes[frame]
        near = [f for f in boxes if abs(f - frame) <= tol]
        return boxes[min(near, key=lambda f: abs(f - frame))] if near else None

    def match_box(self, label: str, box: Sequence[float], frame: int,
                  iou_min: float = 0.3) -> Optional[str]:
        """A label + box the parser can match to a track at IoU >= ``iou_min`` is that track."""
        want = str(label or "").strip().lower()
        best, best_iou = None, iou_min
        for tid, lab in self.labels.items():
            if want and lab.lower() != want:
                continue
            b = self.box_at(tid, frame)
            if b is None:
                continue
            v = _iou(b, box)
            if v >= best_iou:
                best, best_iou = tid, v
        return best


class GroundingError(ValueError):
    """An annotation the parser refuses: no category, no span, no entity, no mechanism, no eid."""


def ground_entity(raw: Dict[str, Any], inventory: TrackInventory, *, role: str = "subject",
                  iou_min: float = 0.3) -> Optional[EntityRef]:
    """One entity of a model proposal -> a grounded :class:`EntityRef`, or ``None``.

    Two kinds are admitted (§3.4): a ``track`` (a track id from the window's inventory, or a
    label + box that matches a track at IoU >= 0.3) and a PROVISIONAL ``visual`` entity (a label
    + box on a named grid frame with no track within IoU 0.3).  The provisional kind exists
    because the object most likely to appear from nowhere is precisely the one the detector never
    tracked; folding it into "no entity" would hide a detector blind spot inside the headline.
    """
    if not isinstance(raw, dict):
        return None
    tid = str(raw.get("track") or raw.get("id") or "").strip()
    if tid and tid in inventory.labels:
        return EntityRef(KIND_TRACK, tid, inventory.labels[tid], role, "matched",
                         inventory.participants.get(tid, ""), inventory.box_at(tid, raw.get("frame") or 0))
    label = str(raw.get("label") or "").strip()
    box = raw.get("box")
    frame = raw.get("frame")
    if label and isinstance(box, (list, tuple)) and len(box) >= 4 and frame is not None:
        boxf = [float(v) for v in box[:4]]
        hit = inventory.match_box(label, boxf, int(frame), iou_min)
        if hit:
            return EntityRef(KIND_TRACK, hit, inventory.labels[hit], role, "matched",
                             inventory.participants.get(hit, ""), inventory.box_at(hit, int(frame)))
        return EntityRef(KIND_VISUAL, f"visual:{label}@{int(frame)}", label, role, "provisional",
                         "", boxf, int(frame))
    if tid:                                    # a track id the inventory does not hold is not grounded
        logger.debug("ungrounded track id %r", tid)
    return None


def parse_scan_proposal(raw: Dict[str, Any], inventory: TrackInventory, *, video_id: str,
                        index: int, region: str, fps: float, timeline_span: Tuple[int, int],
                        shown_eids: Set[str], taxonomy: Optional[Taxonomy] = None,
                        iou_min: float = 0.3) -> AnomalyAnnotation:
    """One L1 scan proposal -> an :class:`AnomalyAnnotation`, or raise :class:`GroundingError`.

    The five concreteness requirements of §0.3 rule 8 are enforced HERE, not asked for in the
    prompt: a category (via the mechanism), a frame span inside the timeline, at least one
    grounded entity, a mechanism (closed list, or C8 free text within its word budget), and at
    least one cited eid that was actually shown.
    """
    tax = taxonomy or load_taxonomy()
    mech_raw = str(raw.get("mechanism") or "").strip()
    if not mech_raw:
        raise GroundingError("no mechanism")
    mech = mech_raw.lower().replace(" ", "_")
    category = tax.category_of_mechanism(mech)
    free_text = ""
    if category is None:                       # C8: a free-text mechanism within its word budget
        limit = int((tax.categories.get("C8") or {}).get("free_text_max_words", 12))
        if len(mech_raw.split()) > limit:
            raise GroundingError(f"free-text mechanism over {limit} words")
        category, free_text, mech = "C8", mech_raw, "other"

    lo, hi = int(timeline_span[0]), int(timeline_span[1])
    try:
        f0, f1 = int(raw.get("first_frame")), int(raw.get("last_frame"))
    except (TypeError, ValueError) as e:
        raise GroundingError("no frame span") from e
    f0, f1 = min(f0, f1), max(f0, f1)
    if f1 < lo or f0 > hi:
        raise GroundingError("span outside the timeline")
    f0, f1 = max(f0, lo), min(f1, hi)

    entities: List[EntityRef] = []
    for i, e in enumerate(raw.get("entities") or []):
        ref = ground_entity(e, inventory, role="subject" if i == 0 else "reference", iou_min=iou_min)
        if ref is not None:
            entities.append(ref)
    if not entities:
        raise GroundingError("no grounded entity")

    cites = [str(c) for c in raw.get("cites") or [] if str(c) in shown_eids]
    if not cites:
        raise GroundingError("no cited eid that was shown")

    desc = str(raw.get("description") or "").strip()
    if not desc:
        raise GroundingError("no description")

    fps = max(float(fps), 1e-6)
    return AnomalyAnnotation(
        anomaly_id=f"A-{video_id}-{index:03d}", category=category, mechanism=mech, region=region,
        span=Span(f0, f1, f0 / fps, f1 / fps), entities=entities, description=desc,
        evidence=cites, lineage=merge_lineage(["mllm"]), proposer="mllm_proposed",
        mllm_category=str(raw.get("category") or ""), mechanism_raw=free_text,
    )


def reconcile_provisional(annotations: Sequence[AnomalyAnnotation], inventory: TrackInventory,
                          *, merge_iou: float = 0.5, track_iou: float = 0.3) -> List[AnomalyAnnotation]:
    """§3.4.  A visual entity that overlaps a track starting LATER is that track (a late
    detection); two visual entities in adjacent windows with the same label and box IoU >= 0.5
    are one entity.  What stays unreconciled is counted under ``rate_provisional[c]``, so a
    detector blind spot is visible as such rather than folded into the headline.
    """
    canon: Dict[str, EntityRef] = {}
    for ann in annotations:
        for ent in ann.entities:
            if ent.kind != KIND_VISUAL or ent.box_at_start is None or ent.frame is None:
                continue
            # (a) a late detection: a track whose own first frame is at or after this sighting
            hit = None
            for tid, lab in inventory.labels.items():
                if lab.lower() != ent.label.lower():
                    continue
                if inventory.first_frame.get(tid, 0) < ent.frame:
                    continue
                b = inventory.box_at(tid, inventory.first_frame.get(tid, ent.frame))
                if b is not None and _iou(b, ent.box_at_start) >= track_iou:
                    hit = tid
                    break
            if hit:
                ent.kind, ent.id, ent.identity = KIND_TRACK, hit, "matched"
                ent.participant = inventory.participants.get(hit, "")
                continue
            # (b) the same provisional entity seen again
            for key, other in canon.items():
                if (other.label.lower() == ent.label.lower() and other.box_at_start is not None
                        and _iou(other.box_at_start, ent.box_at_start) >= merge_iou):
                    ent.id = key
                    break
            else:
                canon[ent.id] = ent
    return list(annotations)


def stamp_extent(annotations: Sequence[AnomalyAnnotation], weights: Dict[str, float],
                 taxonomy: Optional[Taxonomy] = None, default_weight: float = 0.2) -> None:
    """Fill ``extent`` from the record (§2.3).  The MLLM proposes neither extent nor impact."""
    tax = taxonomy or load_taxonomy()
    for ann in annotations:
        w = max((weights.get(e.id, default_weight) for e in ann.entities), default=default_weight)
        ann.extent = tax.extent_of(ann.span.duration_s, float(w))
        if ann.impact is None:
            ann.impact = IMPACT_NONE


# ------------------------------------------------------------------------------------------
# Who may be a rule SUBJECT (§3.3 rule-12 headers, §8.1 exposure)
# ------------------------------------------------------------------------------------------
#
# A §3.3 rule states a physical expectation about a SUBJECT.  Not every tracked box can carry one.
# A wall does not rest on a support, so `contact.stationary_gap` has no expectation to violate on
# it; a wall spans a range of depths, so `size.constancy_break` has no single depth to normalise
# by.  Those are ``applies_when`` failures — ``not_applicable``, carrying no mass in either
# direction (§0.3 rule 12).  A two-hundred-pixel fragment, by contrast, CAN hold a real defect;
# declining to look at one is a budget decision, so it is ``unobservable`` — unknown mass, and it
# has to reach the exposure or the fragment's cells read as clean footage.
#
# The distinction is the whole point of this module's half of the fix:
#
#   scene class in a dynamics rule   ->  not_applicable   no mass either way, nothing to plumb
#   below the weight / length floor  ->  unobservable     UNKNOWN mass, MUST reach the exposure
#
# so the floors are FAIL-CLOSED: :func:`subject_policy` refuses to apply one unless the caller
# says, by passing ``accounted=True``, that it will feed :meth:`SubjectLedger.unobservable_entities`
# into ``scores.build_exposures(unmatched=...)``.  A floor that silences an entity without that
# wiring is exactly the connection defect this codebase keeps rediscovering: an ABSENCE recorded
# as a clean OBSERVATION.  Refusing is the conservative failure: more candidates, wider bounds.
#
# Suppression applies to the SUBJECT role only.  An object is never removed from the reference
# set, because references are what make a rule's expectation checkable: drop the table from under
# a cup and `contact.stationary_gap` invents a hover.  Suppression may only ever remove candidates,
# never create one.

#: the rule families a subject may be declined for, independently
SUBJECT_EXISTENCE = "existence"      #: C1 — appear / vanish / duplicate / identity_swap
SUBJECT_APPEARANCE = "appearance"    #: C2, C3 material — how a persistent entity is rendered
SUBJECT_DYNAMICS = "dynamics"        #: C4, C6, C3 deformation, C7 size / topology
SUBJECT_GEOMETRY = "geometry"        #: C7 interpenetration, impossible pose
SUBJECT_REFERENCE = "reference"      #: not a subject: the partner in someone else's rule
SUBJECT_ROLES: Tuple[str, ...] = (SUBJECT_EXISTENCE, SUBJECT_APPEARANCE, SUBJECT_DYNAMICS,
                                  SUBJECT_GEOMETRY, SUBJECT_REFERENCE)

#: roles a scene-background class is NOT a subject of.  Only `dynamics`: a building that flickers
#: is a real C2 defect and a wall that vanishes is a real C1 defect, so those families keep it.
SCENE_EXEMPT_ROLES: Tuple[str, ...] = (SUBJECT_DYNAMICS,)

#: Fixed architecture, fixed fittings and outdoor backdrop — things a person does not manipulate
#: and that therefore have no support relation, no free-body dynamics and no single depth.  The
#: list is code-side rather than config-side so it ships with the rules that read it; a
#: `scene_classes:` key in `agentic_pro_vocabulary.yaml` overrides it wholesale when one exists.
SCENE_CLASSES: Tuple[str, ...] = (
    "sky", "cloud", "sun", "moon", "horizon",
    "grass", "lawn", "ground", "soil", "dirt", "gravel", "field", "hill", "mountain",
    "road", "pavement", "sidewalk", "street", "driveway",
    "building", "house", "roof", "wall", "ceiling", "pillar", "column", "staircase", "stairs",
    "tree", "bush", "hedge", "plant_bed", "fence", "railing",
    "air_conditioner", "radiator", "vent", "ceiling_fan", "duct", "pipe",
    "lamp", "light", "chandelier", "spotlight",
    "curtain_rail", "blind", "poster", "picture", "painting", "wallpaper", "backsplash",
    "tile", "tiles", "floor_tile", "carpet", "rug", "mat_floor",
    "background", "scene", "room",
)

#: default floors: BOTH OFF.  A floor is a decision about what the evaluator declines to measure,
#: so it belongs in `rule_params` beside the runner change that accounts for it — not in a default.
MIN_SUBJECT_WEIGHT = 0.0
MIN_SUBJECT_FRAMES = 0

SUPPRESS_SCENE = "scene_background_class"
SUPPRESS_WEIGHT = "below_min_subject_weight"
SUPPRESS_FRAMES = "below_min_subject_frames"


def scene_class_set(vocab: Optional[Dict[str, Any]] = None) -> Set[str]:
    v = vocab if vocab is not None else load_vocabulary()
    cfg = v.get("scene_classes")
    raw = cfg if cfg else SCENE_CLASSES
    return {str(x).strip().lower().replace(" ", "_") for x in raw}


def is_scene_class(label: str, vocab: Optional[Dict[str, Any]] = None) -> bool:
    """Is this class scene background rather than a manipulable object?"""
    return str(label or "").strip().lower().replace(" ", "_") in scene_class_set(vocab)


@dataclass
class SubjectSuppression:
    """One entity the rules declined, with the status that decides where its mass goes."""

    entity_id: str                                        # the group's representative track id
    members: List[str] = field(default_factory=list)      # every tracker id the group absorbed
    label: str = ""
    weight: float = 0.0
    status: str = NOT_APPLICABLE                          # NOT_APPLICABLE | UNOBSERVABLE
    reason: str = ""
    roles: List[str] = field(default_factory=list)        # the rule families that declined it

    @property
    def unknown_mass(self) -> bool:
        """Does this suppression owe the exposure unknown mass?  ``not_applicable`` does not."""
        return self.status == UNOBSERVABLE

    def to_dict(self) -> Dict[str, Any]:
        return {"entity_id": self.entity_id, "members": list(self.members), "label": self.label,
                "weight": round(float(self.weight), 6), "status": self.status,
                "reason": self.reason, "roles": sorted(set(self.roles)),
                "unknown_mass": self.unknown_mass}


@dataclass
class SubjectLedger:
    """The audit trail of subject selection: what was merged, what was declined, and under which
    status.  Nothing here is optional bookkeeping — :meth:`unobservable_entities` is the ONLY
    channel by which an entity the rules stopped looking at becomes unknown mass in §8.1, and a
    suppression that never reaches it is an absence recorded as a clean observation.
    """

    n_tracks: int = 0                                     # tracker ids in the region
    n_subjects: int = 0                                   # physical objects after merging
    merged: Dict[str, List[str]] = field(default_factory=dict)          # gid -> members (splits only)
    suppressed: Dict[str, SubjectSuppression] = field(default_factory=dict)
    #: did the caller promise to carry :meth:`unobservable_entities` into the exposure?  Set by
    #: :func:`subject_policy`; a floor is not applied at all when it is False.
    accounted: bool = False

    def note_partition(self, n_tracks: int, n_subjects: int,
                       merged: Optional[Dict[str, List[str]]] = None) -> None:
        self.n_tracks = max(self.n_tracks, int(n_tracks))
        self.n_subjects = max(self.n_subjects, int(n_subjects))
        for gid, members in (merged or {}).items():
            if len(members) > 1:
                self.merged[gid] = list(members)

    def suppress(self, entity_id: str, *, members: Sequence[str] = (), label: str = "",
                 weight: float = 0.0, status: str = NOT_APPLICABLE, reason: str = "",
                 role: str = "") -> SubjectSuppression:
        rec = self.suppressed.get(entity_id)
        if rec is None:
            rec = SubjectSuppression(entity_id, list(members) or [entity_id], label, float(weight),
                                     status, reason)
            self.suppressed[entity_id] = rec
        elif status == UNOBSERVABLE and rec.status != UNOBSERVABLE:
            # the more severe status wins: an entity declined as `not_applicable` by one family and
            # UNSEEN by another owes the exposure its mass (`records.worst_status` ordering)
            rec.status, rec.reason = UNOBSERVABLE, reason or rec.reason
        if role and role not in rec.roles:
            rec.roles.append(role)
        return rec

    def unobservable_entities(self) -> Set[str]:
        """Every TRACKER id whose exposure cells must be ``unobservable`` (§8.1).

        Members are returned as well as representatives, because the exposure is keyed by canonical
        identity and each absorbed member has its own key there.  The caller maps these through its
        ``alias`` and passes the result to ``scores.build_exposures(unmatched=...)``: the cells then
        leave ``E_observed``, stay in ``E_total``, and widen every upper bound.  Nothing about that
        can make a headline better — which is the property that makes the floor safe at all.
        """
        out: Set[str] = set()
        for rec in self.suppressed.values():
            if rec.unknown_mass:
                out.update(rec.members or [rec.entity_id])
        return out

    def not_applicable_entities(self) -> Set[str]:
        """Entities declined because no expectation applied.  Reported, never unknown mass."""
        out: Set[str] = set()
        for rec in self.suppressed.values():
            if not rec.unknown_mass:
                out.update(rec.members or [rec.entity_id])
        return out

    @property
    def n_merged_away(self) -> int:
        return max(0, self.n_tracks - self.n_subjects)

    def to_dict(self) -> Dict[str, Any]:
        return {"n_tracks": self.n_tracks, "n_subjects": self.n_subjects,
                "n_merged_away": self.n_merged_away,
                "n_suppressed": len(self.suppressed),
                "n_unobservable_entities": len(self.unobservable_entities()),
                "n_not_applicable_entities": len(self.not_applicable_entities()),
                "accounted": self.accounted,
                "merged": {k: list(v) for k, v in sorted(self.merged.items())},
                "suppressed": [r.to_dict() for r in
                               sorted(self.suppressed.values(), key=lambda r: r.entity_id)]}


def subject_policy(role: str, label: str, *, weight: float = 1.0, n_frames: int = 0,
                   participant: str = "", min_weight: float = MIN_SUBJECT_WEIGHT,
                   min_frames: int = MIN_SUBJECT_FRAMES, accounted: bool = False,
                   vocab: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, str]:
    """``(eligible, status, reason)`` for one entity in one rule family.

    ``status`` is ``""`` when the entity IS eligible, ``not_applicable`` when no expectation of
    that family applies to it, and ``unobservable`` when a floor declined to look.  A frozen
    participant is always eligible: the whole run is about it, and a floor that silenced P2 would
    silence the comparison.

    A floor is applied only when ``accounted`` is True.  Without it the floor is dropped with an
    error in the log, because an unaccounted floor turns an entity the rules never examined into
    clean footage — the exact failure mode §0.2 rule 2 exists to prevent.
    """
    if role == SUBJECT_REFERENCE:
        return True, "", ""                    # a reference is never suppressed: see the preamble
    if participant:
        return True, "", ""
    if role in SCENE_EXEMPT_ROLES and is_scene_class(label, vocab):
        return False, NOT_APPLICABLE, f"{SUPPRESS_SCENE}: {label!r} is fixed scene background, " \
                                      f"so no {role} expectation applies to it"
    floor_w = max(0.0, float(min_weight or 0.0))
    floor_n = max(0, int(min_frames or 0))
    if (floor_w > 0.0 or floor_n > 0) and not accounted:
        logger.error("subject floors are configured (min_weight=%.4f, min_frames=%d) but the "
                     "caller passed no accounting sink: the floors are IGNORED. Wire "
                     "SubjectLedger.unobservable_entities() into scores.build_exposures("
                     "unmatched=...) before enabling them.", floor_w, floor_n)
        return True, "", ""
    if floor_w > 0.0 and float(weight) < floor_w:
        return False, UNOBSERVABLE, (f"{SUPPRESS_WEIGHT}: area^0.25 weight {float(weight):.4f} < "
                                     f"{floor_w:.4f}; the rules did not look at this entity")
    if floor_n > 0 and int(n_frames) < floor_n:
        return False, UNOBSERVABLE, (f"{SUPPRESS_FRAMES}: {int(n_frames)} sampled boxes < "
                                     f"{floor_n}; the rules did not look at this entity")
    return True, "", ""
