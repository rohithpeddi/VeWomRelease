"""One row of supervision, and the only place its shape is defined (§1.2, §1.3, §2.5).

``compile_labels.py`` writes clip labels, ``build_mixture.py`` turns them into :class:`Row`s,
``sft.py`` renders them, ``rewards.py`` scores against them and ``eval.py`` reports them.  They
all read this file, so a field that one of them invents does not silently vanish in another.

Two invariants are enforced at construction, both of them mistakes this project already made
once in its data (§A, §B):

* ``exhaustive`` is a property of the SOURCE, never of the row's item count.  A partial Physion
  annotation that happens to list three items is still partial; ``n_items`` is metadata, never
  a count (§2.2).
* a windowed row carries the window in clip time AND answers on the window clock, so a target
  written on the wrong clock cannot be mistaken for a model error later (§1.1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from training.physics.contracts import Event, load_contract, schema_spec

# §1.2 row sources.  The tier decides what the row may claim, not how it is phrased.
TIER_A = "A"        # Physion A/B: timed, PARTIAL annotations
TIER_C = "C"        # Physion C: video-level category only
TIER_N = "N"        # Physion N: unaudited "No Issue" — a WEAK negative
TIER_K = "K"        # clean x glitched siblings of one scene
TIER_X = "X"        # audited, exhaustive, rubric explanations
TIER_X0 = "X0"      # human-verified clean, real and generated
TIER_R = "R+"       # real plausible behaviour
TIER_E = "E"        # §E extension rows — 0 % of the anomaly-focused mixture
TIER_CAP = "CAP"    # captioning rows (Physion caption as the target; never in a prompt)
TIERS = (TIER_A, TIER_C, TIER_N, TIER_K, TIER_X, TIER_X0, TIER_R, TIER_E, TIER_CAP)

EXHAUSTIVE_TIERS = (TIER_X, TIER_X0)

# §1.3 label-source flags: every field says where it came from, so a result can be re-read
# without the compile script.
SOURCE_FIELDS = ("time_source", "category_source", "mechanism_source", "entity_source",
                 "explanation_source", "negative_source")


@dataclass
class Row:
    """One prompt/target pair, or one evaluation item."""

    row_id: str
    schema_id: str
    tier: str
    video_ids: List[str] = field(default_factory=list)
    video_paths: List[str] = field(default_factory=list)
    scene_id: str = ""
    generator: str = ""
    split: str = ""                      # train | dev | test-scene | test-both | test-gen | ...
    cell: str = ""                       # the §2.5 cell, for per-cell reporting
    duration_s: float = 0.0              # the CLOCK the answer is on (window length if windowed)
    clip_duration_s: float = 0.0
    window: Optional[Tuple[float, float]] = None     # in CLIP time
    exhaustive: bool = False
    weight: float = 1.0
    # §1.2 / §2.2: how much of the explanation this row supervises.
    #   None            whatever the schema says (audited rows: the full four-part rubric)
    #   "observed_only" a Physion row whose observation clause could be lifted VERBATIM; the
    #                   target carries `observed` and the other three parts are not invented
    #   False           no explanation target; the parser then accepts one but never requires it
    # ``expl_struct`` is scored only at the full level: a row cannot be graded on a structure it
    # was never shown.
    supervises_explanation: Optional[Any] = None

    events: List[Event] = field(default_factory=list)
    clip_severity: Optional[int] = None
    dominant_category: Optional[str] = None
    rationale: Optional[str] = None
    caption: Optional[str] = None              # caption rows: the TARGET text

    # -- per-schema gold ---------------------------------------------------------------------
    present: Optional[bool] = None            # verify_window
    ambiguous: bool = False                   # verify_window: annotators disagreed -> term 0
    why_plausible: Optional[str] = None
    implausible: Optional[str] = None         # contrast: "A" | "B" | "both" | "neither"
    prefer: Optional[str] = None              # pairwise
    explained: Optional[Any] = None           # context_probe: True | False | "uncertain"
    cause_visible: Optional[bool] = None      # context_probe: is the cause inside the window
    cause: Optional[str] = None
    gold_alternative: Optional[str] = None    # the alternative an explanation must mark
    designated_index: Optional[int] = None    # region_one
    provenance: Optional[str] = None          # §E
    generated_span: Optional[Tuple[float, float]] = None      # §E

    # -- provenance of the labels themselves (§1.3) -------------------------------------------
    flags: Dict[str, Any] = field(default_factory=dict)
    prompt_args: Dict[str, Any] = field(default_factory=dict)
    crop: Optional[Dict[str, Any]] = None
    n_items: Optional[int] = None             # metadata only; NEVER a count of events

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError("unknown tier %r" % self.tier)
        if self.exhaustive and self.tier not in EXHAUSTIVE_TIERS:
            raise ValueError("tier %s can never be exhaustive (§2.2): a partial annotation that "
                             "lists n items is not a claim that the rest are absent" % self.tier)
        if not self.clip_duration_s:
            self.clip_duration_s = self.duration_s
        if self.window is not None:
            a, b = float(self.window[0]), float(self.window[1])
            self.window = (a, b)
            want = round(b - a, 3)
            if self.duration_s and round(self.duration_s, 3) != want:
                raise ValueError("windowed row %s answers on the window clock: duration_s must "
                                 "be the window length %.3f, got %.3f"
                                 % (self.row_id, want, self.duration_s))
            self.duration_s = want

    # -- views ---------------------------------------------------------------------------------
    @property
    def n_clips(self) -> int:
        return max(1, len(self.video_paths) or len(self.video_ids))

    @property
    def is_clean(self) -> bool:
        """A row whose gold is "nothing is wrong" — the only rows the clean ``count`` and ``sev``
        branches apply to (§5.2)."""
        return not self.events and self.tier in (TIER_X0, TIER_N)

    @property
    def verified_clean(self) -> bool:
        """``human_verified`` only (§2.4).  Tool silence is not verification, and an unaudited
        "No Issue" is a WEAK negative that never carries full weight."""
        return self.tier == TIER_X0 and self.flags.get("negative_source") == "human_verified"

    def reward_terms(self, contract: Optional[Dict[str, Any]] = None) -> List[str]:
        return list(schema_spec(self.schema_id, contract or load_contract()).get("reward") or [])

    def designated(self) -> Optional[Event]:
        if self.designated_index is None:
            return None
        if 0 <= self.designated_index < len(self.events):
            return self.events[self.designated_index]
        return None

    # -- IO ---------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["events"] = [_event_to_dict(e) for e in self.events]
        out["window"] = list(self.window) if self.window else None
        out["generated_span"] = list(self.generated_span) if self.generated_span else None
        return out

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Row":
        data = dict(raw)
        data["events"] = [_event_from_dict(e) for e in (raw.get("events") or [])]
        if raw.get("window"):
            data["window"] = tuple(raw["window"])
        if raw.get("generated_span"):
            data["generated_span"] = tuple(raw["generated_span"])
        known = {f for f in Row.__dataclass_fields__}          # noqa: E501 - dataclass introspection
        unknown = set(data) - known
        if unknown:
            raise ValueError("unknown row fields: %s" % sorted(unknown))
        return Row(**data)


def _event_to_dict(e: Event) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if e.t is not None:
        out["t"] = e.t
    if e.span is not None:
        out["span"] = list(e.span)
    out.update({"category": e.category, "mechanism": e.mechanism})
    ent: Dict[str, Any] = {"class": e.entity.cls}
    if e.entity.instance is not None:
        ent["instance"] = e.entity.instance
    if e.entity.entity_id:
        ent["entity_id"] = e.entity.entity_id
    if e.entity.aliases:
        ent["aliases"] = list(e.entity.aliases)
    out["entity"] = ent
    if e.explanation is not None:
        out["explanation"] = e.explanation.to_dict()
    if e.severity is not None:
        out["severity"] = e.severity
    if e.whole_clip:
        out["whole_clip"] = True
    if e.flags:
        out["flags"] = e.flags
    return out


def _event_from_dict(raw: Dict[str, Any]) -> Event:
    return Event.from_dict(raw)


# =================================================================================================
# JSONL
# =================================================================================================

def write_rows(rows: Iterable[Row], path: Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_rows(path: Path) -> List[Row]:
    out: List[Row] = []
    with open(Path(path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Row.from_dict(json.loads(line)))
    return out


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with open(Path(path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


__all__ = ["EXHAUSTIVE_TIERS", "Row", "SOURCE_FIELDS", "TIERS", "TIER_A", "TIER_C", "TIER_E",
           "TIER_K", "TIER_N", "TIER_R", "TIER_X", "TIER_X0", "iter_jsonl", "read_rows",
           "write_jsonl", "write_rows"]
