#!/usr/bin/env python
"""Compile Physion-Eval annotations into the §1 event contract (``setup/MLLM_FT_PHYSICS.md`` §2.2).

The dataset gives one free-text ``reasoning`` string per clip, a video-level category, a
video-level severity, and times written by hand.  This script turns that into event records —
and, more importantly, records **what it could not turn into an event record**, because every
review of this design has turned on that difference (§A–§D):

* **the annotations are PARTIAL** (77 % of positives list one item).  A compiled row is never
  marked ``exhaustive``; ``n_items`` is metadata and is never used as a count of events (§2.2).
* **times are rounded** and may sit up to ``time_clamp_s`` past the clip end; further than that
  and the time is dropped, not clamped, and the row says so (``time_source``).
* **on-screen numbers are not times** ("a timer counts from 8 seconds").  They are excluded
  before time parsing, per clause.
* **the normaliser may fill ``observed`` only, verbatim** (§2.2).  ``expected``, ``violation``
  and ``alternatives`` are never produced from a partial annotation: an LLM cannot supply the
  physical relationship the annotator did not state, and inventing one would train the model to
  produce confident physics with no evidence behind it.  Rows where ``observed`` cannot be
  filled verbatim get ``explanation_source: none``.
* **the time multiset is an invariant.**  Whatever the normaliser does, the multiset of times it
  emits must equal the multiset of times the annotation contains.  A violation drops the row.

Usage
-----
    python scripts/physion/compile_labels.py \
        --metadata $SCRATCH/DATASETS/Physion-Eval/Physion_Eval_20260322.json \
        --out OUTPUTS/PhysionFT/labels/physion_labels.jsonl \
        --report OUTPUTS/PhysionFT/labels/compile_report.json

``--durations durations.json`` supplies measured clip lengths once ``ffprobe`` has run on a
compute node; without it the per-generator constant of §2.1 is used and every row is flagged
``duration_source: generator_constant``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import (CATEGORIES, load_contract, load_mechanisms,  # noqa: E402
                                        mechanism_to_category)
from training.physics.rows import write_jsonl  # noqa: E402

# =================================================================================================
# Time parsing
# =================================================================================================

_NUM = r"(\d+(?:\.\d+)?)"
_UNIT = r"(?:s\b|sec\b|secs\b|second|seconds)"

RANGE_PATTERNS = (
    re.compile(r"between\s+%s\s*%s?\s*(?:and|-|–|to)\s+%s\s*%s" % (_NUM, _UNIT, _NUM, _UNIT),
               re.IGNORECASE),
    re.compile(r"from\s+%s\s*%s?\s*(?:to|-|–|until)\s+%s\s*%s" % (_NUM, _UNIT, _NUM, _UNIT),
               re.IGNORECASE),
    re.compile(r"%s\s*%s?\s*(?:-|–|to)\s*%s\s*%s" % (_NUM, _UNIT, _NUM, _UNIT), re.IGNORECASE),
)
INSTANT_PATTERNS = (
    re.compile(r"(?:at|around|about|near|by|approximately)\s+~?%s\s*%s" % (_NUM, _UNIT),
               re.IGNORECASE),
    re.compile(r"%s\s*%s\s*(?:mark|in|into)" % (_NUM, _UNIT), re.IGNORECASE),
    re.compile(r"(?:^|[^\w.])%s\s*%s" % (_NUM, _UNIT), re.IGNORECASE),
)
WHOLE_CLIP_RE = re.compile(
    r"\b(throughout|entire|whole (?:video|clip|sequence)|all the way|the whole time|"
    r"for the duration|continuously|constantly|persistently)\b", re.IGNORECASE)
DURATION_RE = re.compile(r"\bfor\s+(?:about\s+|roughly\s+)?%s\s*%s" % (_NUM, _UNIT),
                         re.IGNORECASE)
# A number that belongs to something rendered IN the video is not a time on the clip clock.
ON_SCREEN_RE = re.compile(
    r"\b(timer|countdown|counter|clock|stopwatch|display|screen|scoreboard|readout|label|"
    r"caption|subtitle|text)\b", re.IGNORECASE)

CLAUSE_SPLIT = re.compile(r"(?<=[.;])\s+|\s+\bthen\b\s+|,\s+(?=then\b)", re.IGNORECASE)
ITEM_SPLIT = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+")


@dataclass
class TimeRef:
    kind: str                       # instant | range | whole_clip | none
    t: Optional[float] = None
    span: Optional[Tuple[float, float]] = None
    raw: str = ""
    clamped: bool = False
    dropped: bool = False


def strip_on_screen(text: str) -> Tuple[str, int]:
    """Blank out the clauses that talk about something rendered in the frame, so their numbers
    are never read as clip times (§2.2).  Returns the text and how many clauses were removed."""
    kept, removed = [], 0
    for clause in CLAUSE_SPLIT.split(text or ""):
        if ON_SCREEN_RE.search(clause) and re.search(_NUM, clause):
            removed += 1
            continue
        kept.append(clause)
    return " ".join(kept), removed


def parse_times(text: str) -> List[TimeRef]:
    """Every time reference in one item, ranges first.  A duration ("for 2 seconds") is not a
    witness and is not returned."""
    cleaned, _ = strip_on_screen(text)
    masked = DURATION_RE.sub(" ", cleaned)
    out: List[TimeRef] = []
    consumed: List[Tuple[int, int]] = []

    def overlaps(span: Tuple[int, int]) -> bool:
        return any(not (span[1] <= c[0] or c[1] <= span[0]) for c in consumed)

    # Ranges are checked against each other too: "from 0.2s to 1.1s" also matches the bare
    # "0.2s to 1.1s" pattern, and counting it twice would duplicate the event.
    for pat in RANGE_PATTERNS:
        for m in pat.finditer(masked):
            if overlaps(m.span()):
                continue
            a, b = float(m.group(1)), float(m.group(2))
            if b < a:
                a, b = b, a
            out.append(TimeRef("range", t=0.5 * (a + b), span=(a, b), raw=m.group(0)))
            consumed.append(m.span())

    for pat in INSTANT_PATTERNS:
        for m in pat.finditer(masked):
            if overlaps(m.span()):
                continue
            consumed.append(m.span())
            out.append(TimeRef("instant", t=float(m.group(1)), raw=m.group(0)))

    if not out and WHOLE_CLIP_RE.search(cleaned):
        out.append(TimeRef("whole_clip", raw=WHOLE_CLIP_RE.search(cleaned).group(0)))
    return out


def clamp_time(ref: TimeRef, duration_s: float, tolerance_s: float) -> TimeRef:
    """Times are rounded: "at 5 s" on a 4.83 s clip is the last moment, not a broken row.  Past
    the tolerance the time is DROPPED — a compiled event with an impossible witness would be
    scored against a model that correctly saw nothing there."""
    def fix(x: float) -> Tuple[Optional[float], bool, bool]:
        if x <= duration_s:
            return x, False, False
        if x <= duration_s + tolerance_s:
            return duration_s, True, False
        return None, False, True

    if ref.kind == "instant":
        t, clamped, dropped = fix(ref.t)
        return TimeRef("none" if dropped else "instant", t=t, raw=ref.raw,
                       clamped=clamped, dropped=dropped)
    if ref.kind == "range":
        a, ca, da = fix(ref.span[0])
        b, cb, db = fix(ref.span[1])
        if da or db or a is None or b is None:
            return TimeRef("none", raw=ref.raw, dropped=True)
        return TimeRef("range", t=0.5 * (a + b), span=(a, b), raw=ref.raw, clamped=ca or cb)
    return ref


# =================================================================================================
# Mechanism, entity and the observation clause
# =================================================================================================

# Keyword -> mechanism.  Longest match wins; a miss leaves the mechanism unset and the item
# keeps the inherited video-level category with `mechanism_source: inferred` and no mechanism.
MECHANISM_LEXICON: Tuple[Tuple[str, str], ...] = (
    ("out of nowhere", "appear"), ("appears from", "appear"), ("materialis", "appear"),
    ("materializ", "appear"), ("suddenly appear", "appear"), ("pops into", "appear"),
    ("disappear", "vanish"), ("vanish", "vanish"), ("ceases to exist", "vanish"),
    ("duplicate", "duplicate"), ("two copies", "duplicate"), ("second copy", "duplicate"),
    ("clone", "duplicate"),
    ("turns into a different", "identity_swap"), ("becomes a different", "identity_swap"),
    ("identity", "identity_swap"),
    ("merge", "merge"), ("fuse", "merge"),
    ("flicker", "texture_flicker"), ("texture", "texture_flicker"),
    ("morph", "detail_morph"), ("warps", "detail_morph"),
    ("colour change", "colour_shift"), ("color change", "colour_shift"),
    ("changes colour", "colour_shift"), ("changes color", "colour_shift"),
    ("outline", "outline_jitter"), ("jitter", "outline_jitter"),
    ("liquid", "wrong_phase"), ("melts", "wrong_phase"), ("pours", "wrong_phase"),
    ("solidif", "wrong_phase"),
    ("stretch", "implausible_deformation"), ("deform", "implausible_deformation"),
    ("squash", "implausible_deformation"), ("bends unnaturally", "implausible_deformation"),
    ("un-spills", "reversed_state_change"), ("reverses", "reversed_state_change"),
    ("reassembl", "reversed_state_change"),
    ("float", "hover"), ("hover", "hover"), ("suspended", "hover"),
    ("mid-air", "hover"), ("midair", "hover"), ("no support", "missing_support"),
    ("without support", "missing_support"), ("unsupported", "missing_support"),
    ("no reaction", "no_response"), ("does not react", "no_response"),
    ("doesn't react", "no_response"), ("no effect", "contact_without_effect"),
    ("without moving", "contact_without_effect"),
    ("grip", "phantom_grasp"), ("grasp", "phantom_grasp"), ("holds nothing", "phantom_grasp"),
    ("before the", "effect_before_cause"), ("before it is", "effect_before_cause"),
    ("effect precedes", "effect_before_cause"), ("delay", "delayed_response"),
    ("gravity", "antigravity"), ("falls upward", "antigravity"), ("rises", "antigravity"),
    ("abruptly stops", "sudden_stop"), ("suddenly stops", "sudden_stop"),
    ("stops abruptly", "sudden_stop"),
    ("suddenly moves", "sudden_start"), ("starts moving", "sudden_start"),
    ("jerks", "sudden_start"), ("lurches", "sudden_start"),
    ("too fast", "speed_inconsistency"), ("too slow", "speed_inconsistency"),
    ("speed", "speed_inconsistency"),
    ("momentum", "momentum_violation"),
    ("changes direction", "trajectory_kink"), ("trajectory", "trajectory_kink"),
    ("passes through", "interpenetration"), ("clips through", "interpenetration"),
    ("goes through", "interpenetration"), ("intersect", "interpenetration"),
    ("distort", "structure_inconsistency"), ("geometry", "structure_inconsistency"),
    ("extra finger", "structure_inconsistency"), ("limb", "impossible_pose"),
    ("grows", "size_violation"), ("shrinks", "size_violation"), ("size", "size_violation"),
)

STOPWORDS = {"the", "a", "an", "this", "that", "these", "those", "his", "her", "their", "its",
             "one", "two", "some", "video", "clip", "frame", "frames", "scene", "screen",
             "second", "seconds"}
# Head nouns that are not objects.  Physion annotations open with "Time continuity (...)" and
# "the timing is continuous"; taking "timing" as the entity would build held-out
# (mechanism, object) cells like `appear|timing` that say nothing about objects (§2.5).
NON_ENTITIES = {"timing", "time", "times", "footage", "sequence", "entire", "whole", "video",
                "videos", "continuity", "picture", "image", "images", "shot", "shots", "view",
                "perspective", "camera", "lighting", "light", "background", "foreground",
                "scene", "scenes", "frame", "frames", "clip", "screen", "anomaly", "anomalies",
                "movement", "motion", "process", "action", "moment", "beginning", "end", "start",
                "middle", "rest", "way", "position", "direction", "left", "right", "top",
                "bottom", "side", "center", "centre", "corner", "area", "part", "amount",
                "number", "shape", "size", "color", "colour", "surface", "physics", "gravity",
                "behavior", "behaviour", "logic", "effect", "result", "state", "same", "other"}
PREPOSITIONS = {"of", "on", "in", "at", "to", "from", "with", "without", "near", "beside",
                "under", "above", "over", "behind", "into", "onto", "across", "against",
                "around", "between", "by", "for"}
# Where a noun phrase ends.  Without a tagger these markers are what stop "the knife floats in
# mid-air" from yielding the entity "mid-air".
VERB_MARKERS = {"is", "are", "was", "were", "has", "have", "had", "appears", "appear",
                "disappears", "disappear", "vanishes", "vanish", "floats", "float", "hovers",
                "hover", "moves", "move", "flickers", "flicker", "changes", "change", "passes",
                "pass", "goes", "go", "stops", "stop", "starts", "start", "falls", "fall",
                "rises", "rise", "turns", "turn", "becomes", "become", "shifts", "shift",
                "jumps", "jump", "slides", "slide", "rotates", "rotate", "grows", "grow",
                "shrinks", "shrink", "suddenly", "abruptly", "briefly", "then", "which",
                "that", "while", "when", "after", "before"}
ENTITY_RE = re.compile(r"\bthe\s+((?:[a-z][a-z-]*\s+){0,5}[a-z][a-z-]*)\b", re.IGNORECASE)
NOUNISH_RE = re.compile(r"[a-z][a-z-]{2,}", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def infer_mechanism(text: str, prefer_category: Optional[str] = None) -> Optional[str]:
    """Longest lexicon hit.  With ``prefer_category``, a hit among THAT category's own
    mechanisms wins over any other: the human video-level category is overridden only when the
    text names nothing in it, not whenever a keyword of another category appears in passing
    ("... due to gravity, raindrops would slide" is not an antigravity report)."""
    low = (text or "").lower()
    in_cat = set(load_mechanisms().get(prefer_category or "", ()))
    best: Optional[Tuple[int, str]] = None
    best_in: Optional[Tuple[int, str]] = None
    for key, mech in MECHANISM_LEXICON:
        pos = low.find(key)
        if pos < 0:
            continue
        if best is None or len(key) > best[0]:
            best = (len(key), mech)
        if mech in in_cat and (best_in is None or len(key) > best_in[0]):
            best_in = (len(key), mech)
    if best_in is not None:
        return best_in[1]
    return best[1] if best else None


def extract_entity(text: str) -> Tuple[Optional[str], Optional[str]]:
    """``(class, instance)`` from an annotation item (§2.2).

    The phrase runs from the first ``the`` up to the first verb marker; the *instance* keeps its
    prepositional tail ("purple item on the left") because that is what distinguishes two items
    of one class, and the *class* is the head noun before that tail.  This is a normaliser
    output, flagged ``entity_source: normaliser``, and it is never treated as identity (§1.4):
    identity exists only where adjudication assigned an ``entity_id``.
    """
    for m in ENTITY_RE.finditer(text or ""):
        raw_tokens = m.group(1).split()
        norm = [w.lower().strip(".,;:") for w in raw_tokens]
        cut = len(norm)
        for i, tok in enumerate(norm):
            if tok in VERB_MARKERS:
                cut = i
                break
        while cut > 0 and norm[cut - 1] in (PREPOSITIONS | STOPWORDS):
            cut -= 1
        if cut == 0:
            continue
        head_tokens = []
        for tok in norm[:cut]:
            if tok in PREPOSITIONS:
                break
            if tok not in STOPWORDS:
                head_tokens.append(tok)
        if not head_tokens or len(head_tokens[-1]) < 3 or head_tokens[-1] in NON_ENTITIES:
            continue
        # The instance is VERBATIM from the annotation (words and order kept) so that the
        # observation clause can be looked up by it and the §2.2 post-check stays honest.
        instance = " ".join(raw_tokens[:cut]).strip(".,;:")
        return head_tokens[-1], instance.lower()
    return None, None


def observation_clause(text: str, entity_phrase: Optional[str],
                       time_raw: Optional[str]) -> Optional[str]:
    """The annotation's own observation clause, VERBATIM (§2.2).

    Returned only when a single clause contains both the entity phrase and the time as the
    annotation wrote them.  Nothing is rephrased, so the verbatim post-check below is a
    tautology on the happy path and a real filter when the clause does not exist.
    """
    if not entity_phrase:
        return None
    for clause in CLAUSE_SPLIT.split(text or ""):
        low = clause.lower()
        if entity_phrase.lower() not in low:
            continue
        if time_raw and time_raw.lower() not in low:
            continue
        return clause.strip()
    return None


def verbatim_ok(observed: str, annotation: str) -> bool:
    """Every noun-ish token of ``observed`` must occur in the annotation (§2.2 post-check).
    This is what stops a normaliser from quietly adding an object, a place or a cause."""
    low = (annotation or "").lower()
    for tok in NOUNISH_RE.findall(observed or ""):
        if tok.lower() in STOPWORDS:
            continue
        if tok.lower() not in low:
            return False
    return True


# =================================================================================================
# Compilation
# =================================================================================================

@dataclass
class CompileStats:
    total: int = 0
    dropped_inconsistent: int = 0
    dropped_duration_outlier: int = 0
    dropped_time_multiset: int = 0
    corrupt_severity: int = 0
    items: int = 0
    items_without_signal: int = 0
    time_forms: Counter = field(default_factory=Counter)
    clamped_times: int = 0
    dropped_times: int = 0
    on_screen_clauses: int = 0
    mechanism_inferred: int = 0
    category_precedence: int = 0
    explanation_verbatim: int = 0
    explanation_none: int = 0
    by_generator: Counter = field(default_factory=Counter)
    by_category: Counter = field(default_factory=Counter)
    unknown_categories: Counter = field(default_factory=Counter)
    captions: int = 0

    def to_dict(self) -> Dict[str, Any]:
        out = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in self.__dict__.items()}
        return out


def generator_of(filename: str, contract: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """``(generator_key, scene_id)``.  The scene id is the filename with the generator suffix
    removed: 2,146 of 2,714 scenes are rendered by more than one generator and the scene is the
    unit that splits, groups and pairs (§2.1, §2.5)."""
    stem = Path(filename).stem
    gens = contract.get("generators") or {}
    for key, spec in gens.items():
        extras = [x for x in (spec.get("extra_suffixes") or []) if x]
        for suf in [spec.get("suffix")] + extras:
            if suf and stem.endswith(suf):
                scene = stem[: -len(suf)]
                # Wan clips come as `<id>_i2v_a14b_processed_w` AND `<id>_i2v_a14b`; both are
                # the scene `<id>`.  Leaving the tag on makes every Wan clip its own scene, and
                # scene-level splitting then leaks Wan renderings across train and test.
                for extra in extras:
                    if scene.endswith(extra):
                        scene = scene[: -len(extra)]
                return key, scene
    return None, stem


def parse_flag(value: Any) -> bool:
    """``has_glitches`` arrives as ``'1'`` / ``'0'`` in the released JSON, sometimes as a bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in ("1", "true", "yes", "y", "t")


# The released metadata names categories in words ("Force & Motion Inconsistency"); the
# contract uses the PRO codes.  Matched on distinctive keywords, first hit wins, so a new
# spelling of the same category still lands and a genuinely unknown one is COUNTED, not guessed.
CATEGORY_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("permanence", "C1"), ("temporal", "C2"), ("coherence", "C2"),
    ("material", "C3"), ("contact", "C4"), ("interaction", "C4"), ("causal", "C5"),
    ("force", "C6"), ("motion", "C6"), ("geometr", "C7"), ("collision", "C7"),
    ("other", "C8"),
)


def category_code(name: str) -> Optional[str]:
    s = (name or "").strip()
    if s.upper() in CATEGORIES:
        return s.upper()
    low = s.lower()
    for key, code in CATEGORY_KEYWORDS:
        if key in low:
            return code
    return None


GENERATOR_BY_MODEL = {"sora 2": "sora2", "kling 2.5": "kling25", "veo 3.1 fast": "veo31fast",
                      "hailuo 2.3": "hailuo23", "wan 2.2": "wan22"}


def split_items(reasoning: Any) -> List[str]:
    """The dataset's ``reasoning`` is a string or a list.  Bullets and numbered lists are split;
    prose is kept whole, because a sentence split would invent items that are not there."""
    if reasoning is None:
        return []
    if isinstance(reasoning, list):
        return [str(x).strip() for x in reasoning if str(x).strip()]
    text = str(reasoning).strip()
    if not text:
        return []
    parts = [p.strip() for p in ITEM_SPLIT.split(text) if p.strip()]
    return parts if len(parts) > 1 else [text]


def times_multiset(text: str) -> Counter:
    """The numbers the annotation actually contains, after on-screen clauses and durations are
    removed (§2.2).

    This is the **time-multiset invariant**: a compiled event may carry a time only if that
    number is in the annotation.  On the deterministic path it is nearly a tautology; it exists
    for the LLM normaliser, where a rephrasing that moves "at 2 s" to "at 3 s" is exactly the
    silent corruption no downstream metric could ever surface.  Clamped times are exempt — they
    were deliberately moved to the clip end — and are counted separately.
    """
    cleaned, _ = strip_on_screen(text or "")
    masked = DURATION_RE.sub(" ", cleaned)
    return Counter(round(float(x), 3) for x in NUMBER_RE.findall(masked))


def compile_row(raw: Dict[str, Any], contract: Dict[str, Any], stats: CompileStats,
                durations: Optional[Dict[str, float]] = None) -> Optional[Dict[str, Any]]:
    stats.total += 1
    filename = str(raw.get("filename") or "")
    if filename and not filename.lower().endswith(".mp4"):
        filename += ".mp4"          # the released metadata omits the extension
    video_id = str(raw.get("id") or Path(filename).stem)
    raw_category = str(raw.get("Glitch_Category") or "").strip()
    # The released metadata stores flags as STRINGS ('0' / '1'); bool('0') is True, which would
    # turn every clean clip into a glitched one.
    has_glitches = parse_flag(raw.get("has_glitches"))

    # -- the 30 inconsistent rows (§2.1) -------------------------------------------------------
    is_no_issue = raw_category.lower().replace(" ", "") in ("noissue", "none", "")
    if has_glitches == is_no_issue:
        stats.dropped_inconsistent += 1
        return None
    category = "" if is_no_issue else category_code(raw_category)
    if not is_no_issue and category is None:
        stats.unknown_categories[raw_category] += 1
        stats.dropped_inconsistent += 1
        return None

    generator, scene_id = generator_of(filename, contract)
    if generator is None:
        generator = GENERATOR_BY_MODEL.get(str(raw.get("model") or "").strip().lower())
    gen_spec = (contract.get("generators") or {}).get(generator or "", {})
    duration = None
    duration_source = "generator_constant"
    if durations and video_id in durations:
        duration, duration_source = float(durations[video_id]), "measured"
    elif durations and filename in durations:
        duration, duration_source = float(durations[filename]), "measured"
    if duration is None:
        duration = float(gen_spec.get("duration_s") or 0.0)
    if duration <= 0:
        stats.dropped_inconsistent += 1
        return None
    if duration < float(contract.get("duration_outlier_s") or 1.5):
        stats.dropped_duration_outlier += 1
        return None

    # -- severity (two corrupt values in the dataset) -------------------------------------------
    sev_raw = raw.get("glitch_severity")
    severity: Optional[int]
    try:
        severity = int(sev_raw)
    except (TypeError, ValueError):
        severity = None
    if severity is not None and not (0 <= severity <= 5):
        stats.corrupt_severity += 1
        severity = None
    if has_glitches and severity == 0:
        # "glitched, severity 0" contradicts itself; an event needs severity 1..5 (§1.1).
        stats.dropped_inconsistent += 1
        return None

    reasoning_all = raw.get("reasoning")
    annotation_text = (" ".join(reasoning_all) if isinstance(reasoning_all, list)
                       else str(reasoning_all or ""))
    tolerance = float(contract.get("time_clamp_s") or 0.27)

    items: List[Dict[str, Any]] = []
    # A negative row carries no events by construction.  Whatever its ``reasoning`` says ("no
    # issue"), compiling an item from it would manufacture a gold event out of a denial.
    for text in (split_items(reasoning_all) if has_glitches else []):
        _, removed = strip_on_screen(text)
        stats.on_screen_clauses += removed
        refs = [clamp_time(r, duration, tolerance) for r in parse_times(text)]
        stats.clamped_times += sum(1 for r in refs if r.clamped)
        stats.dropped_times += sum(1 for r in refs if r.dropped)
        refs = [r for r in refs if r.kind != "none"] or [TimeRef("none", raw="")]

        mech = infer_mechanism(text, prefer_category=category)
        if mech:
            stats.mechanism_inferred += 1
        cls, instance = extract_entity(text)

        if not mech and all(r.kind == "none" for r in refs):
            # Neither a time nor a mechanism: the sentence carries no event information (it is
            # usually scene description). Keeping it would manufacture a witness-free gold event.
            stats.items_without_signal += 1
            continue

        for ref in refs:
            item_category, cat_source = category, "video_level_inherited"
            if mech:
                implied = mechanism_to_category().get(mech)
                if implied and implied != category:
                    # A PRO precedence rule fires: the mechanism the annotation describes
                    # decides the category, not the video-level label (§2.2).
                    item_category, cat_source = implied, "precedence"
                    stats.category_precedence += 1
            # A dropped time means the annotation's own clause asserts a moment the contract
            # rejects; filling `observed` from it would supervise an unverifiable claim.
            observed = (observation_clause(text, instance, ref.raw or None)
                        if ref.kind != "none" else None)
            if observed and not verbatim_ok(observed, annotation_text):
                observed = None
            expl_source = "annotation_verbatim" if observed else "none"
            if observed:
                stats.explanation_verbatim += 1
            else:
                stats.explanation_none += 1

            stats.time_forms[ref.kind] += 1
            stats.items += 1
            items.append({
                "text": text,
                "t": ref.t,
                "span": list(ref.span) if ref.span else None,
                "whole_clip": ref.kind == "whole_clip",
                "category": item_category,
                "mechanism": mech,
                "entity": {"class": cls, "instance": instance},
                "observed": observed,
                "severity_inherited": severity,
                "flags": {
                    "time_source": "parsed" if ref.kind != "none" else "none",
                    "time_form": ref.kind,
                    "time_clamped": ref.clamped,
                    "category_source": cat_source,
                    "mechanism_source": "inferred" if mech else "none",
                    "entity_source": "normaliser" if cls else "none",
                    "explanation_source": expl_source,
                },
            })

    # -- the time-multiset invariant (§2.2) -----------------------------------------------------
    emitted: Counter = Counter()
    for it in items:
        if it["flags"].get("time_clamped"):
            continue                        # deliberately moved to the clip end
        if it["span"]:
            emitted[round(float(it["span"][0]), 3)] += 1
            emitted[round(float(it["span"][1]), 3)] += 1
        elif it["t"] is not None:
            emitted[round(float(it["t"]), 3)] += 1
    expected = times_multiset(annotation_text)
    # A dropped time legitimately leaves the multiset; only an EXTRA time is a fault.
    if emitted - expected:
        stats.dropped_time_multiset += 1
        return None

    tier = "N" if not has_glitches else ("A" if any(i["t"] is not None or i["whole_clip"]
                                                    for i in items) else "C")
    stats.by_generator[generator or "unknown"] += 1
    if raw.get("caption"):
        stats.captions += 1
    stats.by_category[category if has_glitches else "No Issue"] += 1

    return {
        "video_id": video_id,
        "filename": filename,
        "scene_id": scene_id,
        "generator": generator,
        "duration_s": duration,
        "duration_source": duration_source,
        "has_glitches": has_glitches,
        "clip_category": None if not has_glitches else category,
        "clip_severity": 0 if not has_glitches else severity,
        "tier": tier,
        "items": items,
        "n_items": len(items),              # metadata ONLY; never a count of events (§2.2)
        "exhaustive": False,                # a Physion row is NEVER exhaustive (§2.1)
        "flags": {"negative_source": "weak" if not has_glitches else "none"},
        "annotation": annotation_text,
        # The caption is a TARGET for the captioning task only; it never enters a prompt (§3).
        "caption": (str(raw.get("caption")).strip() if raw.get("caption") else None),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="Physion_Eval_20260322.json")
    ap.add_argument("--captions", default=None,
                    help="all_metadata_with_caption.json (read only to COUNT captions; the "
                         "caption never enters a prompt, §3)")
    ap.add_argument("--durations", default=None,
                    help="JSON {video_id or filename: seconds} from ffprobe on a compute node")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    contract = load_contract()
    with open(args.metadata, "r", encoding="utf-8") as f:
        records = json.load(f)
    if isinstance(records, dict):
        records = records.get("data") or list(records.values())
    durations = None
    if args.durations:
        with open(args.durations, "r", encoding="utf-8") as f:
            durations = {str(k): float(v) for k, v in json.load(f).items()}

    stats = CompileStats()
    rows: List[Dict[str, Any]] = []
    for raw in records[: args.limit] if args.limit else records:
        row = compile_row(raw, contract, stats, durations)
        if row is not None:
            rows.append(row)

    n = write_jsonl(rows, Path(args.out))
    report = {"written": n, "stats": stats.to_dict(),
              "contract": contract.get("version"),
              "note": ("Physion rows are never exhaustive; n_items is metadata. "
                       "Explanations carry `observed` only, verbatim (§2.2).")}
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
