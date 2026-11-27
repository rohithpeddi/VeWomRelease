"""
Explicit outcome representation (setup/AGENTIC_EVALUATION.md §5a.4, r4.0).

Similarity and relation overlap do not say what happened.  On OOPS 8714 the original ends with
the man flat on the sand and wan2.7's continuation lands him on his feet; contact onsets, relation
sets and CLIP similarity all read that as the same event (RF 0.92).  "person contacts ground" is
true of both.  "the actor ends lying on the sand" is true of one.

So the evaluator freezes, per segment, a small structured description of the original event:

    actor  ->  initial state  ->  interaction  ->  resulting state

each step a short list of PREDICATES over a closed, audited vocabulary
(``configs/evaluation/agentic_outcome_vocabulary.yaml``).  Predicates are derived from the
original's own caches — not from model text — so they are deterministic and candidate-free, and
the Planner may only ADD predicates that the vocabulary already contains.

Every predicate names the evidence channel that decides it (relations, contacts, end pose), and
:func:`evaluate` reports, per predicate, ``matched`` / ``failed`` / ``unknown``:

* ``matched``  the generated side shows it;
* ``failed``   the channel has evidence on the generated side and the predicate is not in it;
* ``unknown``  the channel has no usable evidence there (cache missing, actor unmatched, no
               frames) — never counted as agreement, never counted as a failure.

The report sits BESIDE the semantic verdict.  It is not a score: it is uncalibrated in r4.0 (no
floors, no ceiling on the predicate level), and §6.2 forbids uncalibrated numbers from entering a
construct.  What it does is make a verdict readable and checkable by a human — which is the
prerequisite for the agreement study of §6.5 that would calibrate it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

from evaluation.agentic.identity import ActorSpec
from evaluation.scoring.common import canonical_label, norm_label

logger = logging.getLogger(__name__)

OUTCOME_VERSION = "outcome_v1"
VOCABULARY_FILE = "agentic_outcome_vocabulary.yaml"

# predicate kinds = the evidence channel that decides them
KIND_RELATION = "relation"        # scene_graph_builder edges
KIND_CONTACT = "contact"          # contact_detector onsets
KIND_POSTURE = "posture"          # focal actor's end pose (axis E descriptors)
KINDS = (KIND_RELATION, KIND_CONTACT, KIND_POSTURE)

STAGE_INITIAL = "initial"
STAGE_INTERACTION = "interaction"
STAGE_RESULTING = "resulting"
STAGES = (STAGE_INITIAL, STAGE_INTERACTION, STAGE_RESULTING)

MATCHED = "matched"
FAILED = "failed"
UNKNOWN = "unknown"

#: fallback vocabulary when the YAML is absent — deliberately small and auditable
DEFAULT_VOCABULARY: Dict[str, Any] = {
    "relations": {
        "on": "supported_by", "on_top_of": "supported_by", "above": "above", "over": "above",
        "under": "below", "below": "below", "beneath": "below",
        "in": "inside", "inside": "inside", "within": "inside",
        "holding": "held_by", "held_by": "held_by", "carrying": "held_by",
        "touching": "in_contact", "contact": "in_contact", "attached_to": "in_contact",
        "next_to": "beside", "beside": "beside", "near": "beside",
        "left_of": "beside", "right_of": "beside",
        "in_front_of": "in_front_of", "behind": "behind",
    },
    "inverses": {
        "supported_by": "supports", "supports": "supported_by",
        "above": "below", "below": "above",
        "inside": "contains", "contains": "inside",
        "held_by": "holds", "holds": "held_by",
        "in_front_of": "behind", "behind": "in_front_of",
        "in_contact": "in_contact", "beside": "beside",      # symmetric
    },
    "postures": ["upright", "compact", "flat", "unknown"],
    "max_predicates_per_stage": 4,
}


def load_vocabulary(config_dir: Optional[Path] = None, path: Optional[Path] = None) -> Dict[str, Any]:
    from evaluation.agentic.manifests import CONFIG_DIR

    p = Path(path) if path else Path(config_dir or CONFIG_DIR) / VOCABULARY_FILE
    if not p.exists():
        return dict(DEFAULT_VOCABULARY)
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    vocab = dict(DEFAULT_VOCABULARY)
    if isinstance(raw.get("relations"), dict):
        vocab["relations"] = {str(k).lower(): str(v) for k, v in raw["relations"].items()}
    if isinstance(raw.get("inverses"), dict):
        vocab["inverses"] = {str(k): str(v) for k, v in raw["inverses"].items()}
    if isinstance(raw.get("postures"), list):
        vocab["postures"] = [str(x) for x in raw["postures"]]
    if isinstance(raw.get("max_predicates_per_stage"), int):
        vocab["max_predicates_per_stage"] = int(raw["max_predicates_per_stage"])
    vocab["version"] = str(raw.get("version", 1))
    return vocab


def map_relation(raw: str, vocab: Dict[str, Any]) -> Optional[str]:
    """An audited predicate name for a raw relation string (None: outside the vocabulary)."""
    key = str(raw or "").strip().lower().replace(" ", "_")
    table = vocab.get("relations") or {}
    if key in table:
        return str(table[key])
    return None


def invert_relation(name: str, vocab: Dict[str, Any]) -> Optional[str]:
    """``above`` -> ``below``; a symmetric relation maps to itself; unknown -> None.

    Used when the ACTOR is the target of a scene-graph edge: the predicate must state what is
    true of the actor, so the endpoints swap AND the relation inverts.  A relation with no
    recorded inverse cannot be stated actor-first at all, and the derivation keeps the edge's own
    direction instead of guessing.
    """
    table = vocab.get("inverses") or {}
    inv = table.get(str(name))
    return str(inv) if inv else None


# --------------------------------------------------------------------------
# evidence of one side
# --------------------------------------------------------------------------


@dataclass
class SideEvidence:
    """What one side of the pair can say about the actor, per channel."""

    actor_cls: str = ""
    actor_matched: bool = False
    has_relations: bool = False
    has_contacts: bool = False
    has_posture: bool = False
    start_relations: Set[Tuple[str, str, str]] = field(default_factory=set)   # (subject, relation, object)
    end_relations: Set[Tuple[str, str, str]] = field(default_factory=set)
    onset_pairs: Set[Tuple[str, str]] = field(default_factory=set)
    posture: str = "unknown"
    labels: Set[str] = field(default_factory=set)
    notes: List[str] = field(default_factory=list)

    def channel_available(self, kind: str) -> bool:
        """Is there usable evidence of this kind ABOUT THE ACTOR on this side?

        Every derived predicate names the actor, so an unmatched identity makes all three
        channels unusable, not only the posture: a relation predicate answered from whichever
        track happens to carry the actor's LABEL is a statement about a different object.
        """
        if not self.actor_matched:
            return False
        if kind == KIND_RELATION:
            return self.has_relations
        if kind == KIND_CONTACT:
            return self.has_contacts
        if kind == KIND_POSTURE:
            return self.has_posture
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {"actor_cls": self.actor_cls, "actor_matched": self.actor_matched,
                "has_relations": self.has_relations, "has_contacts": self.has_contacts,
                "has_posture": self.has_posture, "posture": self.posture,
                "n_start_relations": len(self.start_relations), "n_end_relations": len(self.end_relations),
                "n_onset_pairs": len(self.onset_pairs), "labels": sorted(self.labels)[:24],
                "notes": list(self.notes)}


def _edges_of(graph: Any) -> Set[Tuple[str, str, str]]:
    out: Set[Tuple[str, str, str]] = set()
    for e in (graph or {}).get("edges") or []:
        if not isinstance(e, dict):
            continue
        s = canonical_label(norm_label(str(e.get("source_label") or e.get("source") or "")))
        t = canonical_label(norm_label(str(e.get("target_label") or e.get("target") or "")))
        r = str(e.get("relation") or e.get("type") or "").lower()
        if s and t and r and s != t:
            out.add((s, r, t))
    return out


def side_evidence(scene_graphs: Optional[Dict[str, Any]], contacts: Optional[Dict[str, Any]],
                  window: Tuple[int, int], actor_cls: str, *, actor_matched: bool = True,
                  posture: str = "unknown", end_fraction: float = 0.25,
                  min_contact_frames: int = 3) -> SideEvidence:
    """Distil one side's caches into the three channels the predicates read."""
    lo, hi = int(window[0]), int(window[1])
    ev = SideEvidence(actor_cls=actor_cls, actor_matched=bool(actor_matched), posture=posture)
    ev.has_posture = posture not in ("", "unknown")

    fg = (scene_graphs or {}).get("frame_graphs") or {}
    frames = sorted(int(k) for k in fg if str(k).lstrip("-").isdigit() and lo <= int(k) < hi)
    if frames and not (scene_graphs or {}).get("error"):
        ev.has_relations = True
        n_end = max(1, int(round(end_fraction * len(frames))))
        head = frames[: max(1, len(frames) // 8) or 1]
        for f in head:
            ev.start_relations |= _edges_of(fg[str(f)])
        for f in frames[-n_end:]:
            ev.end_relations |= _edges_of(fg[str(f)])
        for f in frames:
            for s, _r, t in _edges_of(fg[str(f)]):
                ev.labels.update({s, t})
    else:
        ev.notes.append("no scene-graph frames in the window")

    data = contacts or {}
    events = data.get("contact_events")
    if isinstance(events, list) and not data.get("error"):
        ev.has_contacts = True
        spans: Dict[Tuple[str, str], List[List[int]]] = {}
        for e in events:
            if not isinstance(e, dict):
                continue
            s = e.get("start_frame", e.get("frame"))
            if s is None:
                continue
            end = e.get("end_frame", s)
            s, end = int(s), int(end if end is not None else s)
            if end < lo or s >= hi:
                continue
            raw = e.get("pair") or e.get("objects") or []
            if isinstance(raw, str):
                raw = raw.split("__")
            if len(raw) != 2:
                continue
            a, b = (canonical_label(norm_label(str(raw[0]))), canonical_label(norm_label(str(raw[1]))))
            if not a or not b:
                continue
            key = (a, b) if a <= b else (b, a)
            spans.setdefault(key, []).append([s, end])
            ev.labels.update({a, b})
        for key, ss in spans.items():
            ss.sort()
            merged = [list(ss[0])]
            for s, e in ss[1:]:
                if s - merged[-1][1] <= 2:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            for s, e in merged:
                if (e - s + 1) >= min_contact_frames and s > lo + 2:
                    ev.onset_pairs.add(key)
    else:
        ev.notes.append("no contact events in the window")
    return ev


# --------------------------------------------------------------------------
# predicates and the spec
# --------------------------------------------------------------------------


@dataclass
class Predicate:
    id: str
    stage: str
    kind: str
    subject: str
    relation: str = ""
    obj: str = ""
    value: str = ""                 # postures only
    source: str = "derived"         # derived | planner
    rationale: str = ""

    def key(self) -> Tuple[str, ...]:
        return (self.kind, self.subject, self.relation, self.obj, self.value)

    def render(self) -> str:
        if self.kind == KIND_POSTURE:
            return f"{self.subject} ends {self.value}"
        if self.kind == KIND_CONTACT:
            return f"{self.subject} contacts {self.obj}"
        return f"{self.subject} {self.relation} {self.obj}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Predicate":
        d = dict(d)
        return cls(id=str(d.get("id", "")), stage=str(d.get("stage", STAGE_RESULTING)),
                   kind=str(d.get("kind", KIND_RELATION)), subject=str(d.get("subject", "")),
                   relation=str(d.get("relation", "")), obj=str(d.get("obj", "")),
                   value=str(d.get("value", "")), source=str(d.get("source", "derived")),
                   rationale=str(d.get("rationale", "")))


@dataclass
class OutcomeSpec:
    """The frozen structured description of a segment's event."""

    segment: str = ""
    actor: str = ""                                     # canonical class of the focal actor
    actor_status: str = ""
    predicates: List[Predicate] = field(default_factory=list)
    vocabulary_version: str = "1"
    warnings: List[str] = field(default_factory=list)
    version: str = OUTCOME_VERSION

    def of_stage(self, stage: str) -> List[Predicate]:
        return [p for p in self.predicates if p.stage == stage]

    @property
    def usable(self) -> bool:
        return bool(self.predicates) and bool(self.actor)

    def sha256(self) -> str:
        payload = {"segment": self.segment, "actor": self.actor, "version": self.version,
                   "vocabulary": self.vocabulary_version,
                   "predicates": [p.to_dict() for p in sorted(self.predicates, key=lambda x: x.id)]}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {"segment": self.segment, "actor": self.actor, "actor_status": self.actor_status,
                "predicates": [p.to_dict() for p in self.predicates],
                "vocabulary_version": self.vocabulary_version, "warnings": list(self.warnings),
                "version": self.version, "sha256": self.sha256()}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "OutcomeSpec":
        d = dict(d or {})
        return cls(segment=str(d.get("segment", "")), actor=str(d.get("actor", "")),
                   actor_status=str(d.get("actor_status", "")),
                   predicates=[Predicate.from_dict(p) for p in (d.get("predicates") or [])],
                   vocabulary_version=str(d.get("vocabulary_version", "1")),
                   warnings=list(d.get("warnings") or []), version=str(d.get("version", OUTCOME_VERSION)))


def _pid(stage: str, i: int, kind: str) -> str:
    return f"{stage[:3]}_{kind[:3]}_{i}"


def derive_spec(evidence: SideEvidence, actor: ActorSpec, *, segment: str = "",
                vocab: Optional[Dict[str, Any]] = None) -> OutcomeSpec:
    """Build the spec from the ORIGINAL's own evidence (deterministic, candidate-free)."""
    vocab = vocab or load_vocabulary()
    spec = OutcomeSpec(segment=segment, actor=evidence.actor_cls or actor.cues.cls,
                       actor_status=actor.status, vocabulary_version=str(vocab.get("version", "1")))
    if not spec.actor:
        spec.warnings.append("no focal actor class: predicates cannot be anchored")
        return spec
    if not actor.resolved:
        spec.warnings.append(f"actor identity is {actor.status}: predicates are provisional")
    cap = int(vocab.get("max_predicates_per_stage", 4))

    def _relation_predicates(edges: Iterable[Tuple[str, str, str]], stage: str) -> List[Predicate]:
        out: List[Predicate] = []
        seen: Set[Tuple[str, ...]] = set()
        for s, r, t in sorted(edges):
            if spec.actor not in (s, t):
                continue
            name = map_relation(r, vocab)
            if name is None:
                spec.warnings.append(f"relation '{r}' is outside the outcome vocabulary: dropped")
                continue
            if s == spec.actor:
                subj, obj, rel = s, t, name
            else:
                # the actor is the TARGET: swapping the endpoints without inverting the relation
                # turns `box above person` into `person above box`, which is the opposite claim
                inv = invert_relation(name, vocab)
                if inv is None:
                    spec.warnings.append(
                        f"relation '{name}' has no recorded inverse: kept edge-first ({s} {name} {t})")
                    subj, obj, rel = s, t, name
                else:
                    subj, obj, rel = t, s, inv
            p = Predicate(id="", stage=stage, kind=KIND_RELATION, subject=subj, relation=rel, obj=obj,
                          rationale=f"held in the original's {stage} window")
            if p.key() in seen:
                continue
            seen.add(p.key())
            out.append(p)
        return out[:cap]

    stages: List[Predicate] = []
    stages += _relation_predicates(evidence.start_relations, STAGE_INITIAL)
    contacts = [Predicate(id="", stage=STAGE_INTERACTION, kind=KIND_CONTACT, subject=spec.actor,
                          obj=(b if a == spec.actor else a),
                          rationale="contact began inside the original's future")
                for a, b in sorted(evidence.onset_pairs) if spec.actor in (a, b)]
    stages += contacts[:cap]
    stages += _relation_predicates(evidence.end_relations, STAGE_RESULTING)
    if evidence.has_posture:
        stages.append(Predicate(id="", stage=STAGE_RESULTING, kind=KIND_POSTURE, subject=spec.actor,
                                value=evidence.posture, rationale="posture over the original's end window"))
    counters: Dict[str, int] = {}
    for p in stages:
        i = counters.get(f"{p.stage}:{p.kind}", 0)
        counters[f"{p.stage}:{p.kind}"] = i + 1
        p.id = _pid(p.stage, i, p.kind)
        spec.predicates.append(p)
    if not spec.predicates:
        spec.warnings.append("no predicate could be derived from the original's caches")
    return spec


def add_planner_predicates(spec: OutcomeSpec, proposed: Sequence[Dict[str, Any]],
                           vocab: Optional[Dict[str, Any]] = None) -> OutcomeSpec:
    """Accept Planner-proposed predicates that the vocabulary already contains (§5a.4).

    The Planner may point at something the caches under-describe; it may not invent a relation.
    Anything outside the vocabulary, or naming a different actor, is rejected and recorded.
    """
    vocab = vocab or load_vocabulary()
    known = {p.key() for p in spec.predicates}
    for i, raw in enumerate(proposed or []):
        if not isinstance(raw, dict):
            continue
        stage = str(raw.get("stage", STAGE_RESULTING))
        kind = str(raw.get("kind", KIND_RELATION))
        if stage not in STAGES or kind not in KINDS:
            spec.warnings.append(f"planner predicate {i}: unknown stage/kind ({stage}/{kind})")
            continue
        subject = canonical_label(norm_label(str(raw.get("subject", spec.actor))))
        if subject != spec.actor:
            spec.warnings.append(f"planner predicate {i}: subject {subject!r} is not the frozen actor")
            continue
        if kind == KIND_POSTURE:
            value = str(raw.get("value", ""))
            if value not in (vocab.get("postures") or []):
                spec.warnings.append(f"planner predicate {i}: posture {value!r} outside the vocabulary")
                continue
            p = Predicate(id="", stage=stage, kind=kind, subject=subject, value=value, source="planner",
                          rationale=str(raw.get("rationale", ""))[:200])
        else:
            relation = map_relation(str(raw.get("relation", "")), vocab) if kind == KIND_RELATION else ""
            if kind == KIND_RELATION and relation is None:
                spec.warnings.append(f"planner predicate {i}: relation outside the vocabulary")
                continue
            p = Predicate(id="", stage=stage, kind=kind, subject=subject, relation=relation or "",
                          obj=canonical_label(norm_label(str(raw.get("object", raw.get("obj", ""))))),
                          source="planner", rationale=str(raw.get("rationale", ""))[:200])
            if not p.obj:
                spec.warnings.append(f"planner predicate {i}: no object")
                continue
        if p.key() in known:
            continue
        known.add(p.key())
        p.id = f"pl_{len(spec.predicates)}"
        spec.predicates.append(p)
    return spec


# --------------------------------------------------------------------------
# evaluation against a candidate
# --------------------------------------------------------------------------


@dataclass
class PredicateResult:
    id: str
    stage: str
    kind: str
    statement: str
    status: str = UNKNOWN
    reason: str = ""
    observed: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OutcomeReport:
    segment: str = ""
    gen_video_id: str = ""
    spec_sha: str = ""
    actor_match: Dict[str, Any] = field(default_factory=dict)
    results: List[PredicateResult] = field(default_factory=list)
    version: str = OUTCOME_VERSION

    @property
    def n_matched(self) -> int:
        return sum(1 for r in self.results if r.status == MATCHED)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.results if r.status == FAILED)

    @property
    def n_unknown(self) -> int:
        return sum(1 for r in self.results if r.status == UNKNOWN)

    @property
    def decided(self) -> int:
        return self.n_matched + self.n_failed

    @property
    def agreement(self) -> Optional[float]:
        """matched / decided — DESCRIPTIVE only (§5a.4): uncalibrated, never a construct score."""
        return (self.n_matched / self.decided) if self.decided else None

    @property
    def resulting_failed(self) -> List[str]:
        return [r.id for r in self.results if r.stage == STAGE_RESULTING and r.status == FAILED]

    def summary(self) -> str:
        parts = [f"{r.statement}: {r.status}" for r in self.results if r.stage == STAGE_RESULTING]
        return "; ".join(parts) or "no resulting-state predicate"

    def to_dict(self) -> Dict[str, Any]:
        return {"segment": self.segment, "gen_video_id": self.gen_video_id, "spec_sha": self.spec_sha,
                "actor_match": dict(self.actor_match), "version": self.version,
                "n_matched": self.n_matched, "n_failed": self.n_failed, "n_unknown": self.n_unknown,
                "agreement_descriptive": self.agreement, "summary": self.summary(),
                "results": [r.to_dict() for r in self.results]}


def evaluate(spec: OutcomeSpec, evidence: SideEvidence, *, gen_video_id: str = "",
             actor_match: Optional[Dict[str, Any]] = None) -> OutcomeReport:
    """Check every frozen predicate against the candidate's evidence (§5a.4)."""
    rep = OutcomeReport(segment=spec.segment, gen_video_id=gen_video_id, spec_sha=spec.sha256(),
                        actor_match=dict(actor_match or {}))
    for p in spec.predicates:
        r = PredicateResult(id=p.id, stage=p.stage, kind=p.kind, statement=p.render())
        if not evidence.channel_available(p.kind):
            r.status, r.reason = UNKNOWN, f"no {p.kind} evidence on the generated side"
            rep.results.append(r)
            continue
        if p.kind == KIND_POSTURE:
            r.observed = evidence.posture
            r.status = MATCHED if evidence.posture == p.value else FAILED
            r.reason = f"ends {evidence.posture!r}, the original ends {p.value!r}"
        elif p.kind == KIND_CONTACT:
            key = (p.subject, p.obj) if p.subject <= p.obj else (p.obj, p.subject)
            if p.obj not in evidence.labels and p.obj not in {a for pair in evidence.onset_pairs for a in pair}:
                r.status, r.reason = UNKNOWN, f"{p.obj!r} is not in the generated side's vocabulary"
            else:
                r.status = MATCHED if key in evidence.onset_pairs else FAILED
                r.reason = "contact onset present" if r.status == MATCHED else "no contact onset for this pair"
        else:
            target = evidence.end_relations if p.stage == STAGE_RESULTING else evidence.start_relations
            # DIRECTED: `person below box` is matched by `box above person`, never by
            # `person above box`. The edge is accepted in its own direction, or reversed with the
            # relation inverted — nothing else.
            hit = False
            observed: List[str] = []
            for s, raw_rel, t in target:
                name = _relation_name(raw_rel)
                if name is None:
                    continue
                if s == p.subject and t == p.obj and name == p.relation:
                    hit = True
                elif s == p.obj and t == p.subject and _relation_inverse(name) == p.relation:
                    hit = True
                if {s, t} == {p.subject, p.obj}:
                    observed.append(f"{s} {name} {t}")
            r.observed = "; ".join(sorted(set(observed))[:4])
            if p.obj not in evidence.labels:
                r.status, r.reason = UNKNOWN, f"{p.obj!r} is not in the generated side's vocabulary"
            else:
                r.status = MATCHED if hit else FAILED
                r.reason = ("relation present in this direction" if hit else
                            ("the pair is related the OTHER way round" if observed
                             else "relation absent in the matching window"))
        rep.results.append(r)
    return rep


_VOCAB_CACHE: Dict[str, Dict[str, Any]] = {}


def _vocab() -> Dict[str, Any]:
    return _VOCAB_CACHE.setdefault("v", load_vocabulary())


def _relation_name(raw: str) -> Optional[str]:
    return map_relation(raw, _vocab())


def _relation_inverse(name: str) -> Optional[str]:
    return invert_relation(name, _vocab())
