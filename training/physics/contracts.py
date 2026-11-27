"""The event record, the task schemas and the parser (``setup/MLLM_FT_PHYSICS.md`` §1).

One module owns the contract, so a training target, a rollout and an evaluation prediction are
read by the *same* code.  Two rules make the rest of the pipeline safe:

* **A parser-rule violation is an INVALID output, not a low score** (§1.1, §5.2).  Invalid is
  rewarded −2, strictly below the −1.25 floor a valid answer can reach, so "emit something
  unparseable" can never beat "answer badly".  Every rule that can fire is named in
  :class:`Invalid`, so a run can report *which* rule fired, not just how often.
* **Nothing here decides whether an answer is right.**  Matching is :mod:`training.physics.matching`
  and scoring is :mod:`training.physics.rewards`.  This module decides only whether an answer is
  an answer.

Torch-free by construction: the parser runs in the reward loop, in the data build and in the
tests, none of which may need a GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_FILE = REPO_ROOT / "configs" / "training" / "physics_contract.yaml"
SCHEMA_DIR = REPO_ROOT / "scripts" / "physion" / "schemas"
PRO_TAXONOMY_FILE = REPO_ROOT / "configs" / "evaluation" / "agentic_pro_taxonomy.yaml"

CATEGORIES: Tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
FREE_TEXT_CATEGORY = "C8"

# Seconds are written with ONE decimal (§4.1), so a witness at 0.78 s on a 0.78 s window is
# written "0.8".  The range checks accept exactly that rounding and nothing more.
ROUND_TOL_S = 0.05 + 1e-6

# How much of the explanation a row supervises (§1.2, §2.2).  A Physion annotation supports
# `observed` and nothing else: the annotator never stated the physical relationship, so
# OBSERVED_ONLY is a real supervision level, not a degraded one.  Inventing `expected` /
# `violation` / `alternatives` to fill the schema would train confident physics with no
# evidence behind it, which is precisely what review 4 rejected.
OBSERVED_ONLY = "observed_only"
OPTIONAL = "optional"

# Canonical key order.  The target and the prediction are serialised the same way, so a model
# never pays for key order and a diff of two dumps is a diff of two answers.
EVENT_KEYS = ("t", "span", "category", "mechanism", "entity", "explanation", "severity")
EXPLANATION_KEYS = ("observed", "expected", "violation", "alternatives", "confidence")
ALTERNATIVE_KEYS = ("cause", "plausible", "why")
ENTITY_KEYS = ("class", "instance")

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


# =================================================================================================
# The contract file
# =================================================================================================

@lru_cache(maxsize=4)
def load_contract(path: Optional[str] = None) -> Dict[str, Any]:
    """The frozen contract (§1, §2.7, §5.2, §5.3).  Cached: it is read once per process."""
    p = Path(path) if path else CONTRACT_FILE
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=4)
def contract_version(path: Optional[str] = None) -> str:
    """sha256 of the contract file.  Stamped into every artefact the pipeline writes: editing
    the contract is a new contract and a re-run, never a re-score of existing predictions."""
    p = Path(path) if path else CONTRACT_FILE
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


@lru_cache(maxsize=4)
def load_mechanisms(path: Optional[str] = None) -> Dict[str, Tuple[str, ...]]:
    """category -> its closed mechanism list, read from the PRO taxonomy (§3: the taxonomy is
    PRO's, verbatim).  The fine-tune never gets its own copy that could drift."""
    p = Path(path) if path else PRO_TAXONOMY_FILE
    with open(p, "r", encoding="utf-8") as f:
        tax = yaml.safe_load(f) or {}
    out: Dict[str, Tuple[str, ...]] = {}
    for cid, spec in (tax.get("categories") or {}).items():
        out[str(cid)] = tuple(str(m) for m in (spec.get("mechanisms") or []))
    return out


@lru_cache(maxsize=1)
def mechanism_to_category() -> Dict[str, str]:
    idx: Dict[str, str] = {}
    for cid, mechs in load_mechanisms().items():
        for m in mechs:
            idx.setdefault(m, cid)
    return idx


@lru_cache(maxsize=8)
def load_schema(schema_id: str) -> Dict[str, Any]:
    """The published JSON-Schema document for one task (``scripts/physion/schemas``)."""
    path = SCHEMA_DIR / ("%s.json" % schema_id)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def schema_spec(schema_id: str, contract: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The contract's entry for one ``schema_id`` (§1.2): supervised fields and reward terms."""
    c = contract or load_contract()
    spec = (c.get("schemas") or {}).get(schema_id)
    if spec is None:
        raise KeyError("unknown schema_id %r; known: %s"
                       % (schema_id, sorted((c.get("schemas") or {}).keys())))
    return spec


def schema_ids(contract: Optional[Dict[str, Any]] = None, *,
               include_extension: bool = False) -> List[str]:
    c = contract or load_contract()
    return [k for k, v in (c.get("schemas") or {}).items()
            if include_extension or not v.get("extension")]


# =================================================================================================
# Records
# =================================================================================================

@dataclass(frozen=True)
class EntityRef:
    """§1.4.  ``entity_id`` exists only on audited rows, where adjudication assigned it; it is
    the only *identity* signal.  ``cls`` alone is class level and is flagged as such."""

    cls: str
    instance: Optional[str] = None
    entity_id: Optional[str] = None
    aliases: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"class": self.cls}
        if self.instance is not None:
            out["instance"] = self.instance
        return out

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "EntityRef":
        return EntityRef(cls=str(raw.get("class", "")).strip(),
                         instance=(None if raw.get("instance") is None
                                   else str(raw.get("instance")).strip()),
                         entity_id=(None if raw.get("entity_id") is None
                                    else str(raw.get("entity_id"))),
                         aliases=tuple(str(a) for a in (raw.get("aliases") or ())))


@dataclass(frozen=True)
class Alternative:
    cause: str
    plausible: bool
    why: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"cause": self.cause, "plausible": bool(self.plausible), "why": self.why}

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Alternative":
        return Alternative(cause=str(raw.get("cause", "")).strip().lower(),
                           plausible=bool(raw.get("plausible")),
                           why=str(raw.get("why", "")))


@dataclass(frozen=True)
class Explanation:
    """§1.1.  Four parts and a confidence.  ``observed`` carries only what the frames show; the
    normaliser may fill it verbatim from an annotation, and may never invent the other three."""

    observed: str = ""
    expected: str = ""
    violation: str = ""
    alternatives: Tuple[Alternative, ...] = ()
    confidence: float = 0.0

    def to_dict(self, *, observed_only: bool = False) -> Dict[str, Any]:
        """``observed_only`` serialises the §2.2 partial explanation: the normaliser could fill
        ``observed`` verbatim from the annotation and nothing else, and the other three parts
        are NOT invented to satisfy a schema."""
        if observed_only:
            return {"observed": self.observed}
        return {"observed": self.observed, "expected": self.expected,
                "violation": self.violation,
                "alternatives": [a.to_dict() for a in self.alternatives],
                "confidence": round(float(self.confidence), 2)}

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Explanation":
        return Explanation(
            observed=str(raw.get("observed", "")),
            expected=str(raw.get("expected", "")),
            violation=str(raw.get("violation", "")),
            alternatives=tuple(Alternative.from_dict(a)
                               for a in (raw.get("alternatives") or ())
                               if isinstance(a, dict)),
            confidence=float(raw.get("confidence") or 0.0))


@dataclass(frozen=True)
class Event:
    """One physical defect.  ``t`` is the *witness* — the moment it is most clearly visible —
    and ``span`` is present only when both ends of the interval are visible (§1.1).  A gold
    event may instead be ``whole_clip`` (the annotation said "throughout"), which no prediction
    may claim: the two are matched, never compared for equality."""

    t: Optional[float] = None
    span: Optional[Tuple[float, float]] = None
    category: str = ""
    mechanism: str = ""
    entity: EntityRef = field(default_factory=lambda: EntityRef(cls=""))
    explanation: Optional[Explanation] = None
    severity: Optional[int] = None
    whole_clip: bool = False
    flags: Dict[str, Any] = field(default_factory=dict, compare=False)

    # -- convenience ------------------------------------------------------------------------
    @property
    def has_span(self) -> bool:
        return self.span is not None

    @property
    def anchor(self) -> Optional[float]:
        """The time a witness distance is measured from when this event is the prediction."""
        if self.t is not None:
            return self.t
        if self.span is not None:
            return 0.5 * (self.span[0] + self.span[1])
        return None

    def to_dict(self, *, with_explanation: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.t is not None:
            out["t"] = _round_s(self.t)
        if self.span is not None:
            out["span"] = [_round_s(self.span[0]), _round_s(self.span[1])]
        out["category"] = self.category
        out["mechanism"] = self.mechanism
        out["entity"] = self.entity.to_dict()
        if with_explanation and self.explanation is not None:
            out["explanation"] = self.explanation.to_dict(
                observed_only=(with_explanation == OBSERVED_ONLY))
        if self.severity is not None:
            out["severity"] = int(self.severity)
        return {k: out[k] for k in EVENT_KEYS if k in out}

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "Event":
        span = raw.get("span")
        return Event(
            t=(None if raw.get("t") is None else float(raw["t"])),
            span=(None if span is None else (float(span[0]), float(span[1]))),
            category=str(raw.get("category", "")).strip().upper(),
            mechanism=str(raw.get("mechanism", "")).strip().lower(),
            entity=EntityRef.from_dict(raw.get("entity") or {}),
            explanation=(Explanation.from_dict(raw["explanation"])
                         if isinstance(raw.get("explanation"), dict) else None),
            severity=(None if raw.get("severity") is None else int(raw["severity"])),
            whole_clip=bool(raw.get("whole_clip")),
            flags=dict(raw.get("flags") or {}))


def _round_s(x: float) -> float:
    return round(float(x) + 0.0, 1)


# =================================================================================================
# Parse results
# =================================================================================================

# Every way an output can fail to be an output.  Named so a run can report the distribution.
INVALID_REASONS = (
    "no_json", "not_an_object", "bad_json", "unknown_field", "missing_field", "bad_type",
    "time_out_of_range", "span_disordered", "span_out_of_range", "bad_category",
    "bad_mechanism", "missing_entity", "bad_explanation", "bad_alternative", "bad_severity",
    "clip_severity_mismatch", "dominant_category_mismatch", "duplicate_events",
    "wrong_event_count", "rationale_too_long", "think_not_allowed", "bad_enum",
)


@dataclass
class Parsed:
    """The result of reading one model output.  ``valid`` is the §5.2 gate; when it is False the
    reward is the invalid constant and nothing else about the output is looked at."""

    valid: bool
    schema_id: str
    payload: Dict[str, Any] = field(default_factory=dict)
    events: Tuple[Event, ...] = ()
    reason: Optional[str] = None
    detail: str = ""
    think: str = ""
    think_tokens: int = 0
    raw: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - convenience only
        return self.valid


def _invalid(schema_id: str, reason: str, detail: str = "", *, think: str = "",
             think_tokens: int = 0, raw: str = "") -> Parsed:
    assert reason in INVALID_REASONS, reason
    return Parsed(valid=False, schema_id=schema_id, reason=reason, detail=detail,
                  think=think, think_tokens=think_tokens, raw=raw)


# =================================================================================================
# Thinking and JSON extraction
# =================================================================================================

def default_token_counter(text: str) -> int:
    """A tokeniser-free estimate, used by the data build and the tests.  Training and rollout
    pass the real tokeniser, because ``P_len`` is defined on tokens (§5.2)."""
    return int(math.ceil(len(text.split()) * 1.3)) if text.strip() else 0


def split_think(text: str, counter: Optional[Callable[[str], int]] = None) -> Tuple[str, str, int]:
    """Return ``(body, think_text, think_tokens)``.  ``<think>`` blocks are removed from the
    body before JSON extraction; their length drives ``P_len``."""
    blocks = _THINK_RE.findall(text or "")
    body = _THINK_RE.sub(" ", text or "")
    think = "\n".join(b.strip() for b in blocks)
    count = (counter or default_token_counter)(think)
    return body, think, count


def extract_json(body: str) -> Tuple[Optional[Any], Optional[str]]:
    """Read the single JSON object an answer must be.  A markdown fence is tolerated (models
    emit one under any prompt); anything else around the object is not."""
    s = (body or "").strip()
    if not s:
        return None, "no_json"
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        start = s.find("{")
        if start < 0:
            return None, "no_json"
        s = s[start:]
    try:
        obj = json.loads(s)
        return obj, None
    except json.JSONDecodeError:
        pass
    # One retry: a trailing narration after a complete object is the common failure.
    depth, end = 0, -1
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end > 0:
        try:
            return json.loads(s[:end]), None
        except json.JSONDecodeError:
            return None, "bad_json"
    return None, "bad_json"


# =================================================================================================
# The parser
# =================================================================================================

def parse(text: str, *, schema_id: str, duration_s: float,
          contract: Optional[Dict[str, Any]] = None,
          token_counter: Optional[Callable[[str], int]] = None,
          explanation: Optional[bool] = None) -> Parsed:
    """Read one model output under one schema (§1.1 parser rules).

    ``duration_s`` is the clock the answer is written on: the clip for a whole-clip schema, the
    WINDOW for a windowed one (§1.1: "windowed clips report window-clock times").

    ``explanation`` overrides whether an explanation is REQUIRED, for the §1.2 rows that carry a
    target without one: a Physion row supervises ``observed`` only where the normaliser could
    fill it verbatim, and omits the explanation otherwise.  Passing ``False`` makes the
    explanation *optional* — still validated when present, never invalid when absent — so a
    model that explains an event on a partial row is not punished for answering too well.
    """
    c = contract or load_contract()
    spec = schema_spec(schema_id, c)
    body, think, think_tokens = split_think(text or "", token_counter)

    think_cfg = ((c.get("output") or {}).get("think") or {})
    if think and schema_id not in set(think_cfg.get("allowed_schemas") or ()):
        return _invalid(schema_id, "think_not_allowed",
                        "<think> is not allowed on %s (it produces a list)" % schema_id,
                        think=think, think_tokens=think_tokens, raw=text)

    obj, err = extract_json(body)
    if err:
        return _invalid(schema_id, err, think=think, think_tokens=think_tokens, raw=text)
    if not isinstance(obj, dict):
        return _invalid(schema_id, "not_an_object", type(obj).__name__,
                        think=think, think_tokens=think_tokens, raw=text)

    if explanation is not None and spec.get("explanation"):
        spec = dict(spec)
        spec["explanation"] = (OPTIONAL if explanation is False else
                               (OBSERVED_ONLY if explanation == OBSERVED_ONLY else True))
    out = _validate(obj, schema_id=schema_id, spec=spec, duration_s=float(duration_s), c=c)
    out.think, out.think_tokens, out.raw = think, think_tokens, text
    return out


def _validate(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
              duration_s: float, c: Dict[str, Any]) -> Parsed:
    handler = _HANDLERS.get(schema_id)
    if handler is None:
        return _invalid(schema_id, "unknown_field", "no handler for %s" % schema_id)
    return handler(obj, schema_id=schema_id, spec=spec, duration_s=duration_s, c=c)


def _fail(schema_id: str, reason: str, detail: str = "") -> Parsed:
    return _invalid(schema_id, reason, detail)


def _keys_ok(obj: Dict[str, Any], allowed: Sequence[str], schema_id: str) -> Optional[Parsed]:
    extra = [k for k in obj if k not in allowed]
    if extra:
        return _fail(schema_id, "unknown_field", ", ".join(sorted(extra)))
    return None


def _parse_event(raw: Any, *, schema_id: str, duration_s: float, c: Dict[str, Any],
                 want_explanation: Any) -> Tuple[Optional[Event], Optional[Parsed]]:
    """One event record and every §1.1 rule that applies to it.

    ``want_explanation`` is tri-state: ``True`` required, ``"optional"`` validated when present,
    ``False`` forbidden (the schema does not supervise one).
    """
    if not isinstance(raw, dict):
        return None, _fail(schema_id, "bad_type", "an event must be an object")
    bad = _keys_ok(raw, EVENT_KEYS, schema_id)
    if bad is not None:
        return None, bad

    # -- witness and span --------------------------------------------------------------------
    if "t" not in raw:
        return None, _fail(schema_id, "missing_field", "event.t")
    try:
        t = float(raw["t"])
    except (TypeError, ValueError):
        return None, _fail(schema_id, "bad_type", "event.t is not a number")
    if not (0.0 <= t <= duration_s + ROUND_TOL_S):
        return None, _fail(schema_id, "time_out_of_range", "t=%.3f, duration=%.3f" % (t, duration_s))

    span: Optional[Tuple[float, float]] = None
    if raw.get("span") is not None:
        sp = raw["span"]
        if not (isinstance(sp, (list, tuple)) and len(sp) == 2):
            return None, _fail(schema_id, "bad_type", "event.span must be [s, e]")
        try:
            s0, s1 = float(sp[0]), float(sp[1])
        except (TypeError, ValueError):
            return None, _fail(schema_id, "bad_type", "event.span is not numeric")
        if not (0.0 <= s0 <= duration_s + ROUND_TOL_S and 0.0 <= s1 <= duration_s + ROUND_TOL_S):
            return None, _fail(schema_id, "span_out_of_range", "span=[%.3f, %.3f]" % (s0, s1))
        if not (s0 <= t <= s1):
            return None, _fail(schema_id, "span_disordered",
                               "s <= t <= e violated: %.3f, %.3f, %.3f" % (s0, t, s1))
        span = (s0, s1)

    # -- category and mechanism --------------------------------------------------------------
    category = str(raw.get("category", "")).strip().upper()
    if category not in CATEGORIES:
        return None, _fail(schema_id, "bad_category", repr(raw.get("category")))
    mechanism = str(raw.get("mechanism", "")).strip().lower()
    if not mechanism:
        return None, _fail(schema_id, "missing_field", "event.mechanism")
    closed = load_mechanisms().get(category, ())
    if mechanism not in closed:
        if category != FREE_TEXT_CATEGORY:
            return None, _fail(schema_id, "bad_mechanism",
                               "%s is not a %s mechanism" % (mechanism, category))
        limit = int(((c.get("taxonomy") or {}).get("free_text_max_words")) or 12)
        if len(mechanism.split()) > limit:
            return None, _fail(schema_id, "bad_mechanism",
                               "C8 free text over %d words" % limit)

    # -- entity -------------------------------------------------------------------------------
    ent_raw = raw.get("entity")
    if not isinstance(ent_raw, dict) or not str(ent_raw.get("class", "")).strip():
        return None, _fail(schema_id, "missing_entity", "entity.class is required")
    bad = _keys_ok(ent_raw, ENTITY_KEYS, schema_id)
    if bad is not None:
        return None, bad
    entity = EntityRef.from_dict(ent_raw)

    # -- explanation ---------------------------------------------------------------------------
    explanation: Optional[Explanation] = None
    optional_expl = (want_explanation == OPTIONAL)
    # OPTIONAL accepts a partial explanation too: a model trained on observed-only targets
    # answers with `observed` alone, and an optional part cannot be required to be complete.
    partial_expl = want_explanation in (OBSERVED_ONLY, OPTIONAL)
    if want_explanation and not (optional_expl and raw.get("explanation") is None):
        exp_raw = raw.get("explanation")
        if not isinstance(exp_raw, dict):
            return None, _fail(schema_id, "bad_explanation", "explanation is required")
        bad = _keys_ok(exp_raw, EXPLANATION_KEYS, schema_id)
        if bad is not None:
            return None, bad
        missing = [k for k in EXPLANATION_KEYS if k not in exp_raw]
        if missing and not partial_expl:
            return None, _fail(schema_id, "bad_explanation", "missing " + ", ".join(missing))
        if partial_expl and not str(exp_raw.get("observed", "")).strip():
            # The one part a partial annotation CAN support (§2.2); without it there is no
            # explanation at all, only three parts nobody observed.
            return None, _fail(schema_id, "bad_explanation", "observed is required")
        alts = exp_raw.get("alternatives")
        if alts is None and partial_expl:
            alts = []
        elif not isinstance(alts, list) or not alts:
            return None, _fail(schema_id, "bad_alternative", "alternatives must be non-empty")
        allowed_alts = set(c.get("alternatives") or ())
        for a in alts:
            if not isinstance(a, dict):
                return None, _fail(schema_id, "bad_alternative", "alternative must be an object")
            bad = _keys_ok(a, ALTERNATIVE_KEYS, schema_id)
            if bad is not None:
                return None, bad
            if str(a.get("cause", "")).strip().lower() not in allowed_alts:
                return None, _fail(schema_id, "bad_alternative", repr(a.get("cause")))
            if not isinstance(a.get("plausible"), bool):
                return None, _fail(schema_id, "bad_alternative", "plausible must be a boolean")
        if "confidence" in exp_raw or not partial_expl:
            try:
                conf = float(exp_raw.get("confidence"))
            except (TypeError, ValueError):
                return None, _fail(schema_id, "bad_explanation", "confidence is not a number")
            if not (0.0 <= conf <= 1.0):
                return None, _fail(schema_id, "bad_explanation", "confidence outside [0, 1]")
        explanation = Explanation.from_dict(exp_raw)
    elif not want_explanation and raw.get("explanation") is not None:
        return None, _fail(schema_id, "unknown_field",
                           "%s does not supervise explanation" % schema_id)

    # -- severity --------------------------------------------------------------------------------
    if "severity" not in raw:
        return None, _fail(schema_id, "missing_field", "event.severity")
    try:
        sev = int(raw["severity"])
    except (TypeError, ValueError):
        return None, _fail(schema_id, "bad_severity", repr(raw.get("severity")))
    if not (1 <= sev <= 5):
        return None, _fail(schema_id, "bad_severity", "event severity %d outside 1..5" % sev)

    return Event(t=t, span=span, category=category, mechanism=mechanism, entity=entity,
                 explanation=explanation, severity=sev), None


def _check_clip_level(events: Sequence[Event], obj: Dict[str, Any],
                      schema_id: str) -> Optional[Parsed]:
    """Clip ``severity`` = max event severity, 0 iff empty; ``dominant_category`` = the category
    of a maximum-severity event (§1.1).  These are derived, so disagreement is a broken answer,
    not a wrong one."""
    try:
        sev = int(obj.get("severity"))
    except (TypeError, ValueError):
        return _fail(schema_id, "bad_severity", repr(obj.get("severity")))
    if not (0 <= sev <= 5):
        return _fail(schema_id, "bad_severity", "clip severity %d outside 0..5" % sev)
    dom = obj.get("dominant_category")
    if events:
        top = max(int(e.severity or 0) for e in events)
        if sev != top:
            return _fail(schema_id, "clip_severity_mismatch",
                         "clip severity %d, max event severity %d" % (sev, top))
        tops = {e.category for e in events if int(e.severity or 0) == top}
        if dom not in tops:
            return _fail(schema_id, "dominant_category_mismatch",
                         "%r is not the category of a max-severity event %s" % (dom, sorted(tops)))
    else:
        if sev != 0:
            return _fail(schema_id, "clip_severity_mismatch",
                         "no events but severity %d" % sev)
        if dom is not None:
            return _fail(schema_id, "dominant_category_mismatch",
                         "no events but dominant_category %r" % dom)
    return None


def duplicate_pairs(events: Sequence[Event],
                    contract: Optional[Dict[str, Any]] = None) -> List[Tuple[int, int]]:
    """§1.4.  Same mechanism, same instance, and overlapping spans or witnesses within the
    duplicate window.  ``canonical_label`` is deliberately NOT used here: it collapses two cups
    into one and would hide a real second event."""
    c = contract or load_contract()
    win = float(((c.get("duplicates") or {}).get("window_s")) or 0.5)
    out: List[Tuple[int, int]] = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a, b = events[i], events[j]
            if a.mechanism != b.mechanism:
                continue
            if not _same_instance(a.entity, b.entity):
                continue
            if _overlap_or_near(a, b, win):
                out.append((i, j))
    return out


def _same_instance(a: EntityRef, b: EntityRef) -> bool:
    """Identity, not class.  Two people or two cups are different instances (§1.4)."""
    if a.entity_id and b.entity_id:
        return a.entity_id == b.entity_id
    if a.cls.strip().lower() != b.cls.strip().lower():
        return False
    ai = (a.instance or "").strip().lower()
    bi = (b.instance or "").strip().lower()
    if not ai or not bi:
        return True                      # an unnamed instance cannot be told apart
    return ai == bi or ai in bi or bi in ai     # equal or entailing


def _overlap_or_near(a: Event, b: Event, window_s: float) -> bool:
    if a.span is not None and b.span is not None:
        return not (a.span[1] < b.span[0] or b.span[1] < a.span[0])
    ta, tb = a.anchor, b.anchor
    if ta is None or tb is None:
        return False
    return abs(ta - tb) <= window_s


# -- per-schema handlers ---------------------------------------------------------------------

def _h_event_list(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                  duration_s: float, c: Dict[str, Any]) -> Parsed:
    """``full_audit`` / ``anomaly_list``: exhaustive lists with clip-level fields."""
    allowed = ["anomalies", "severity", "dominant_category"]
    if "rationale" in (spec.get("supervised") or ()):
        allowed.append("rationale")
    bad = _keys_ok(obj, allowed, schema_id)
    if bad is not None:
        return bad
    for k in ("anomalies", "severity"):
        if k not in obj:
            return _fail(schema_id, "missing_field", k)
    if "dominant_category" not in obj:
        return _fail(schema_id, "missing_field", "dominant_category")
    if not isinstance(obj["anomalies"], list):
        return _fail(schema_id, "bad_type", "anomalies must be a list")

    want_expl = spec.get("explanation")   # True | False | "optional" (§1.2 row override)
    events: List[Event] = []
    for raw in obj["anomalies"]:
        ev, err = _parse_event(raw, schema_id=schema_id, duration_s=duration_s, c=c,
                               want_explanation=want_expl)
        if err is not None:
            return err
        events.append(ev)

    dom = obj.get("dominant_category")
    if dom is not None and str(dom).strip().upper() not in CATEGORIES:
        return _fail(schema_id, "bad_category", repr(dom))
    err = _check_clip_level(events, obj, schema_id)
    if err is not None:
        return err

    if bool(((c.get("duplicates") or {}).get("invalid_output"))):
        dups = duplicate_pairs(events, c)
        if dups:
            return _fail(schema_id, "duplicate_events",
                         "events %s are one defect under §1.4" % dups)

    rationale = obj.get("rationale")
    if rationale is not None:
        limit = int(((c.get("output") or {}).get("rationale_max_words")) or 80)
        if len(str(rationale).split()) > limit:
            return _fail(schema_id, "rationale_too_long", "%d words" % len(str(rationale).split()))

    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=tuple(events))


def _h_one_event(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                 duration_s: float, c: Dict[str, Any]) -> Parsed:
    """``salient_one`` / ``region_one``: exactly one event, with its explanation."""
    bad = _keys_ok(obj, ["anomalies"], schema_id)
    if bad is not None:
        return bad
    lst = obj.get("anomalies")
    if not isinstance(lst, list):
        return _fail(schema_id, "missing_field", "anomalies")
    if len(lst) != 1:
        return _fail(schema_id, "wrong_event_count", "%s expects exactly 1 event, got %d"
                     % (schema_id, len(lst)))
    ev, err = _parse_event(lst[0], schema_id=schema_id, duration_s=duration_s, c=c,
                           want_explanation=spec.get("explanation"))
    if err is not None:
        return err
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=(ev,))


def _h_verify_window(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                     duration_s: float, c: Dict[str, Any]) -> Parsed:
    bad = _keys_ok(obj, ["present", "event", "why_plausible"], schema_id)
    if bad is not None:
        return bad
    if not isinstance(obj.get("present"), bool):
        return _fail(schema_id, "bad_enum", "present must be a boolean")
    if obj["present"]:
        if "event" not in obj:
            return _fail(schema_id, "missing_field", "event")
        if "why_plausible" in obj:
            return _fail(schema_id, "unknown_field", "why_plausible with present=true")
        ev, err = _parse_event(obj["event"], schema_id=schema_id, duration_s=duration_s, c=c,
                               want_explanation=spec.get("explanation"))
        if err is not None:
            return err
        return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=(ev,))
    if "event" in obj:
        return _fail(schema_id, "unknown_field", "event with present=false")
    if not str(obj.get("why_plausible", "")).strip():
        return _fail(schema_id, "missing_field", "why_plausible")
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


def _h_verdict(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
               duration_s: float, c: Dict[str, Any]) -> Parsed:
    # `anomalous` comes FIRST (v4, 2026-09-27).  With severity first, greedy decoding decides
    # "clean vs not" on the first severity digit, where "0" is one string and "anomalous" is
    # spread over 1..5 -- so "0" wins even when anomalous is the more likely answer, and the
    # fine-tuned models answered "clean" on every clip.  The binary decision gets its own token.
    bad = _keys_ok(obj, ["anomalous", "severity", "dominant_category"], schema_id)
    if bad is not None:
        return bad
    for k in ("anomalous", "severity", "dominant_category"):
        if k not in obj:
            return _fail(schema_id, "missing_field", k)
    if not isinstance(obj.get("anomalous"), bool):
        return _fail(schema_id, "bad_enum", "anomalous must be true or false")
    try:
        sev = int(obj["severity"])
    except (TypeError, ValueError):
        return _fail(schema_id, "bad_severity", repr(obj.get("severity")))
    if not (0 <= sev <= 5):
        return _fail(schema_id, "bad_severity", "clip severity %d outside 0..5" % sev)
    dom = obj.get("dominant_category")
    if dom is not None and str(dom).strip().upper() not in CATEGORIES:
        return _fail(schema_id, "bad_category", repr(dom))
    if (sev == 0) != (dom is None):
        return _fail(schema_id, "dominant_category_mismatch",
                     "severity %d with dominant_category %r" % (sev, dom))
    if bool(obj["anomalous"]) != (sev > 0):
        return _fail(schema_id, "clip_severity_mismatch",
                     "anomalous=%s with severity %d" % (obj["anomalous"], sev))
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


def _h_contrast(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                duration_s: float, c: Dict[str, Any]) -> Parsed:
    bad = _keys_ok(obj, ["implausible", "event"], schema_id)
    if bad is not None:
        return bad
    if obj.get("implausible") not in ("A", "B", "both", "neither"):
        return _fail(schema_id, "bad_enum", repr(obj.get("implausible")))
    events: Tuple[Event, ...] = ()
    if obj.get("event") is not None:
        if obj["implausible"] == "neither":
            return _fail(schema_id, "unknown_field", "event with implausible=neither")
        ev, err = _parse_event(obj["event"], schema_id=schema_id, duration_s=duration_s, c=c,
                               want_explanation=spec.get("explanation"))
        if err is not None:
            return err
        events = (ev,)
    elif obj.get("implausible") != "neither":
        return _fail(schema_id, "missing_field", "event")
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=events)


def _h_context_probe(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                     duration_s: float, c: Dict[str, Any]) -> Parsed:
    bad = _keys_ok(obj, ["explained", "cause", "alternatives"], schema_id)
    if bad is not None:
        return bad
    if obj.get("explained") not in (True, False, "uncertain"):
        return _fail(schema_id, "bad_enum", repr(obj.get("explained")))
    alts = obj.get("alternatives")
    if not isinstance(alts, list) or not alts:
        return _fail(schema_id, "bad_alternative", "alternatives must be non-empty")
    allowed = set(c.get("alternatives") or ())
    for a in alts:
        if not isinstance(a, dict):
            return _fail(schema_id, "bad_alternative", "alternative must be an object")
        bad = _keys_ok(a, ALTERNATIVE_KEYS, schema_id)
        if bad is not None:
            return bad
        if str(a.get("cause", "")).strip().lower() not in allowed:
            return _fail(schema_id, "bad_alternative", repr(a.get("cause")))
        if not isinstance(a.get("plausible"), bool):
            return _fail(schema_id, "bad_alternative", "plausible must be a boolean")
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


def _h_pairwise(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                duration_s: float, c: Dict[str, Any]) -> Parsed:
    bad = _keys_ok(obj, ["prefer", "reason"], schema_id)
    if bad is not None:
        return bad
    if obj.get("prefer") not in ("A", "B", "tie"):
        return _fail(schema_id, "bad_enum", repr(obj.get("prefer")))
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


def _h_provenance(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                  duration_s: float, c: Dict[str, Any]) -> Parsed:
    """§E extension.  Kept beside the primary handlers so the extension cannot be run by
    loosening a primary schema."""
    allowed = ["provenance"] + (["generated_span"] if schema_id == "seam" else [])
    bad = _keys_ok(obj, allowed, schema_id)
    if bad is not None:
        return bad
    if obj.get("provenance") not in ("real", "generated", "mixed"):
        return _fail(schema_id, "bad_enum", repr(obj.get("provenance")))
    if schema_id == "seam":
        if "generated_span" not in obj:
            return _fail(schema_id, "missing_field", "generated_span")
        sp = obj["generated_span"]
        if sp is not None:
            if not (isinstance(sp, (list, tuple)) and len(sp) == 2):
                return _fail(schema_id, "bad_type", "generated_span must be [s, e] or null")
            s0, s1 = float(sp[0]), float(sp[1])
            if not (0.0 <= s0 <= s1 <= duration_s + ROUND_TOL_S):
                return _fail(schema_id, "span_out_of_range", "[%.3f, %.3f]" % (s0, s1))
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


def _h_full_audit_ext(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
                      duration_s: float, c: Dict[str, Any]) -> Parsed:
    prov = {k: obj[k] for k in ("provenance", "generated_span") if k in obj}
    core = {k: v for k, v in obj.items() if k not in ("provenance", "generated_span")}
    out = _h_event_list(core, schema_id="full_audit", spec=spec, duration_s=duration_s, c=c)
    if not out.valid:
        return replace(out, schema_id=schema_id)
    if prov.get("provenance") not in ("real", "generated", "mixed"):
        return _fail(schema_id, "bad_enum", repr(prov.get("provenance")))
    payload = dict(core)
    payload.update(prov)
    return Parsed(valid=True, schema_id=schema_id, payload=payload, events=out.events)


def _h_caption(obj: Dict[str, Any], *, schema_id: str, spec: Dict[str, Any],
               duration_s: float, c: Dict[str, Any]) -> Parsed:
    bad = _keys_ok(obj, ["caption"], schema_id)
    if bad is not None:
        return bad
    if not isinstance(obj.get("caption"), str) or not obj["caption"].strip():
        return _fail(schema_id, "missing_field", "caption")
    return Parsed(valid=True, schema_id=schema_id, payload=dict(obj), events=())


_HANDLERS: Dict[str, Callable[..., Parsed]] = {
    "caption": _h_caption,
    "full_audit": _h_event_list,
    "anomaly_list": _h_event_list,
    "salient_one": _h_one_event,
    "region_one": _h_one_event,
    "verify_window": _h_verify_window,
    "verdict": _h_verdict,
    "contrast": _h_contrast,
    "context_probe": _h_context_probe,
    "pairwise": _h_pairwise,
    "provenance": _h_provenance,
    "seam": _h_provenance,
    "full_audit_ext": _h_full_audit_ext,
}


# =================================================================================================
# Serialisation of targets
# =================================================================================================

TOP_KEY_ORDER = ("caption", "anomalies", "anomalous", "severity", "dominant_category", "rationale", "present",
                 "why_plausible", "event", "implausible", "explained", "cause",
                 "alternatives", "prefer", "reason", "provenance", "generated_span")


def canonical_dump(payload: Dict[str, Any], *, indent: Optional[int] = None) -> str:
    """The one serialisation used for every SFT target: canonical key order, one decimal for
    seconds (§4.1).  A model is never asked to guess a key order it was not trained on."""
    ordered = _order(payload)
    return json.dumps(ordered, ensure_ascii=False, indent=indent,
                      separators=(",", ": ") if indent else (", ", ": "))


def _order(value: Any) -> Any:
    if isinstance(value, dict):
        keys = list(value.keys())
        for order in (TOP_KEY_ORDER, EVENT_KEYS, EXPLANATION_KEYS, ALTERNATIVE_KEYS, ENTITY_KEYS):
            if all(k in order for k in keys):
                keys = [k for k in order if k in value]
                break
        return {k: _order(value[k]) for k in keys}
    if isinstance(value, (list, tuple)):
        return [_order(v) for v in value]
    if isinstance(value, float):
        return _round_s(value)
    return value


def events_payload(events: Sequence[Event], *, schema_id: str,
                   contract: Optional[Dict[str, Any]] = None,
                   rationale: Optional[str] = None) -> Dict[str, Any]:
    """Build the payload of a list schema from gold events, with the derived clip fields."""
    c = contract or load_contract()
    spec = schema_spec(schema_id, c)
    with_expl = spec.get("explanation") is True
    items = [e.to_dict(with_explanation=with_expl) for e in events]
    sev = max((int(e.severity or 0) for e in events), default=0)
    dom = None
    for e in events:
        if int(e.severity or 0) == sev and sev > 0:
            dom = e.category
            break
    payload: Dict[str, Any] = {"anomalies": items, "severity": sev, "dominant_category": dom}
    if rationale is not None and "rationale" in (spec.get("supervised") or ()):
        payload["rationale"] = rationale
    return payload


__all__ = [
    "CATEGORIES", "EVENT_KEYS", "EXPLANATION_KEYS", "INVALID_REASONS",
    "Alternative", "EntityRef", "Event", "Explanation", "Parsed",
    "canonical_dump", "contract_version", "default_token_counter", "duplicate_pairs",
    "events_payload", "extract_json", "load_contract", "load_mechanisms", "load_schema",
    "mechanism_to_category", "parse", "schema_ids", "schema_spec", "split_think",
]
