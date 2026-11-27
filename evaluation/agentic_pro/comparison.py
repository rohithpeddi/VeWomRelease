"""
Layer 5 — semantic comparison of the original and the generation (§7).

Four things are kept apart here that r0.1 ran together, and each separation fixes a real defect.

**Tempo is not matching.**  A monotone DTW warp path cannot represent a reordering, so r0.1's
"read the order off the warp path" could never have found one.  The warp's only job now is to
express generated onsets on the original's clock; matching is a participant-aware ASSIGNMENT
(Hungarian with a dummy row and column so any span may stay unmatched), and order is counted
afterwards, over the matched pairs.

**Matching is not order.**  Precedence is measured only on matched pairs: for every two matched
pairs whose original order is i before j, an inversion is counted when the generation's warped
onsets put j first by more than the tolerance.

**Matching is not timing.**  ``tempo_ratio`` and the residual distribution are reported apart from
the diff, so the warp cannot hide a generation that does everything in the right order at half
speed.

**``not_reached`` is not ``unobservable``.**  An original span the generation ended before is
``missing`` with ``observed / absent`` — a fact about the generation, which fails it.  A span the
generation's caches never processed is ``unobservable`` — a fact about the evaluator, which
widens the interval.  Confusing them would let a generation escape the difficult part of an
outcome by stopping early.

And the verdict: **one judgement, one vote, in one family** (§7.4).  A judgement that descends
from several lineage families does not vote in each of them — a single MLLM reading with lineage
``{contact, relation, mllm}`` would otherwise satisfy ``min_sources`` by itself.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from evaluation.agentic_pro.mllm import CallSpec, ProModel, paraphrase_is_complete
from evaluation.agentic_pro.participants import (
    MATCH_LEVEL_CLASS, MATCH_LEVEL_INSTANCE, MATCH_LEVEL_NONE, match_level,
)
from evaluation.agentic_pro.records import (
    ABSENT, ENTRY_HALLUCINATED, ENTRY_MATCHED, ENTRY_MISSING, ENTRY_SUBSTITUTED,
    ENTRY_UNOBSERVABLE, OBSERVED, PRESENT, REASON_NOT_REACHED, REASON_PERCEPTION_GAP,
    UNOBSERVABLE, CausalLink, DiffEntry, EventRecord, InteractionSpan, Judgement,
    PlausibilityVerdict, SemanticDiff, merge_lineage,
)
from evaluation.agentic_pro.video import VideoView

logger = logging.getLogger(__name__)

COMPARISON_VERSION = "agentic_pro_comparison_v1"

VOTE_SAME = "same"
VOTE_DIFFERENT = "different"
VOTE_NONE = "none"

VERDICT_SAME_EVENT = "same_event"
VERDICT_DIFFERENT_OUTCOME = "different_outcome"
VERDICT_UNDECIDABLE = "undecidable"


# ------------------------------------------------------------------------------------------
# §7.1 step 1 — the tempo warp (time only)
# ------------------------------------------------------------------------------------------


@dataclass
class Warp:
    """A piecewise-linear map from original seconds to generated seconds.

    ``knots`` come from the r3.x estimator (open-end DTW over CLIP trajectories with contact-onset
    anchors).  Nothing about ORDER is read from it: a monotone path cannot express a reordering,
    and asking it to would be asking a question it cannot answer.
    """

    knots: List[Tuple[float, float]] = field(default_factory=list)
    ratio: float = 1.0
    in_range: bool = True
    pnr_o: float = 0.0
    pnr_g: float = 0.0

    def to_gen(self, t_o: float) -> float:
        """``t_g = pnr_g + φ(t_o − pnr_o)``."""
        x = float(t_o) - self.pnr_o
        return self.pnr_g + self._phi(x)

    def to_orig(self, t_g: float) -> float:
        y = float(t_g) - self.pnr_g
        return self.pnr_o + self._phi_inv(y)

    def _phi(self, x: float) -> float:
        if not self.knots:
            return x * self.ratio
        return _interp(x, [k[0] for k in self.knots], [k[1] for k in self.knots], self.ratio)

    def _phi_inv(self, y: float) -> float:
        if not self.knots:
            return y / max(self.ratio, 1e-6)
        return _interp(y, [k[1] for k in self.knots], [k[0] for k in self.knots], 1.0 / max(self.ratio, 1e-6))

    def to_dict(self) -> Dict[str, Any]:
        return {"ratio": round(float(self.ratio), 4), "knots": [[round(a, 3), round(b, 3)] for a, b in self.knots],
                "in_range": bool(self.in_range)}


def _interp(x: float, xs: Sequence[float], ys: Sequence[float], slope: float) -> float:
    if not xs:
        return x * slope
    if x <= xs[0]:
        return ys[0] + (x - xs[0]) * slope
    if x >= xs[-1]:
        return ys[-1] + (x - xs[-1]) * slope
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), list(zip(xs, ys))[1:]):
        if x0 <= x <= x1:
            f = (x - x0) / max(x1 - x0, 1e-9)
            return y0 + f * (y1 - y0)
    return ys[-1]


def build_warp(knots: Optional[Sequence[Tuple[float, float]]], ratio: float, *,
               pnr_o: float = 0.0, pnr_g: float = 0.0, max_ratio: float = 3.0) -> Warp:
    r = float(ratio) if ratio and math.isfinite(float(ratio)) and ratio > 0 else 1.0
    in_range = (1.0 / max_ratio) <= r <= max_ratio
    if not in_range:
        logger.info("tempo ratio %.2f is outside [1/%.1f, %.1f]: the comparison keeps it and says so",
                    r, max_ratio, max_ratio)
    return Warp(list(knots or []), r, in_range, float(pnr_o), float(pnr_g))


# ------------------------------------------------------------------------------------------
# §7.1 step 2 — participant-aware assignment
# ------------------------------------------------------------------------------------------


def _slot_score(a, b, credit: float) -> Tuple[float, str]:
    lvl = match_level(a, b)
    if lvl == MATCH_LEVEL_INSTANCE:
        return 1.0, lvl
    if lvl == MATCH_LEVEL_CLASS:
        return float(credit), lvl
    if a is None and b is None:
        return 1.0, MATCH_LEVEL_NONE               # both sides agree the slot is empty
    return 0.0, MATCH_LEVEL_NONE


def pair_cost(o: InteractionSpan, g: InteractionSpan, warp: Warp, cfg: Dict[str, Any]
              ) -> Tuple[float, Dict[str, str], float]:
    """``(d, match_level, onset_residual_s)`` for one candidate pair (§7.1 step 2)."""
    w = dict(cfg.get("weights") or {})
    credit = float(cfg.get("class_credit", 0.5))
    verb_same = 1.0 if (o.tuple.verb_family and o.tuple.verb_family == g.tuple.verb_family) else \
                (0.5 if o.tuple.verb and o.tuple.verb == g.tuple.verb else 0.0)
    p_score, p_lvl = _slot_score(o.tuple.primary_object, g.tuple.primary_object, credit)
    d_score, d_lvl = _slot_score(o.tuple.destination, g.tuple.destination, credit)
    state = 1.0 if o.tuple.state_change_type and o.tuple.state_change_type == g.tuple.state_change_type else 0.0

    residual = warp.to_gen(o.span.start_s) - g.span.start_s
    tol = float(cfg.get("onset_tolerance_s", 0.25))
    window_s = float(cfg.get("window_s", 1.0))
    time_term = float(w.get("time", 0.15)) * max(0.0, abs(residual) - tol) / max(window_s, 1e-6)
    occ_term = float(w.get("occurrence", 0.1)) * abs(o.occurrence - g.occurrence)

    sim = (float(w.get("verb", 0.35)) * verb_same + float(w.get("primary", 0.3)) * p_score
           + float(w.get("destination", 0.15)) * d_score + float(w.get("state", 0.1)) * state)
    denom = sum(float(w.get(k, 0.0)) for k in ("verb", "primary", "destination", "state")) or 1.0
    d = 1.0 - sim / denom + time_term + occ_term
    return max(0.0, d), {"primary": p_lvl, "destination": d_lvl}, residual


def _assign(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Minimum-cost one-to-one assignment (Hungarian when scipy is present, greedy otherwise)."""
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:
        out, used_r, used_c = [], set(), set()
        for r, c in sorted(((r, c) for r in range(cost.shape[0]) for c in range(cost.shape[1])),
                           key=lambda rc: cost[rc[0], rc[1]]):
            if r in used_r or c in used_c:
                continue
            out.append((r, c))
            used_r.add(r)
            used_c.add(c)
        return out


def assign_spans(orig: Sequence[InteractionSpan], gen: Sequence[InteractionSpan], warp: Warp,
                 cfg: Dict[str, Any]) -> List[Tuple[Optional[int], Optional[int], float, Dict[str, str], float]]:
    """``(oi, gi, d, match_level, residual)`` with ``None`` for an unmatched side.

    A dummy row and column per span (cost ``d_unmatched``) is what lets ANY span stay unmatched;
    without them the assignment is forced to pair everything, and a generation with one
    interaction would "match" whichever of the original's five was least unlike it.
    """
    d_unmatched = float(cfg.get("d_unmatched", 0.8))
    gate = float(cfg.get("max_time_gap_windows", 2)) * float(cfg.get("window_s", 1.0))
    n, m = len(orig), len(gen)
    if n == 0 and m == 0:
        return []
    size = n + m
    cost = np.full((size, size), d_unmatched, dtype=float)
    meta: Dict[Tuple[int, int], Tuple[float, Dict[str, str], float]] = {}
    for i, o in enumerate(orig):
        for j, g in enumerate(gen):
            d, lvl, res = pair_cost(o, g, warp, cfg)
            if abs(res) > gate:
                cost[i, j] = d_unmatched * 10      # the gate forbids matches across the clip
                continue
            cost[i, j] = d
            meta[(i, j)] = (d, lvl, res)
    # dummy blocks: an original may pair with its own dummy column, a generation with its dummy row
    cost[:n, m:] = d_unmatched
    cost[n:, :m] = d_unmatched
    cost[n:, m:] = 0.0

    out: List[Tuple[Optional[int], Optional[int], float, Dict[str, str], float]] = []
    for r, c in _assign(cost):
        if r < n and c < m and (r, c) in meta:
            d, lvl, res = meta[(r, c)]
            out.append((r, c, d, lvl, res))
        elif r < n:
            out.append((r, None, d_unmatched, {}, 0.0))
        elif c < m:
            out.append((None, c, d_unmatched, {}, 0.0))
    return out


# ------------------------------------------------------------------------------------------
# §7.1 step 3 — entries
# ------------------------------------------------------------------------------------------


def classify_entries(orig: Sequence[InteractionSpan], gen: Sequence[InteractionSpan],
                     assignment: Sequence[Tuple[Optional[int], Optional[int], float, Dict[str, str], float]],
                     warp: Warp, cfg: Dict[str, Any], *, gen_end_s: Optional[float] = None,
                     gen_unobservable: Optional[Set[str]] = None,
                     absent_participants: Optional[Set[str]] = None) -> List[DiffEntry]:
    """Matched / substituted / missing / hallucinated / unobservable, with the reasons of §7.1.

    The rule that keeps two cups apart: a pair whose PRIMARY object is only class-matched cannot
    be ``matched``, only ``substituted`` with ``what_differs: [instance]``.
    """
    d_match = float(cfg.get("d_match", 0.3))
    d_sub = float(cfg.get("d_sub", 0.7))
    gen_unobservable = gen_unobservable or set()
    absent_participants = absent_participants or set()
    out: List[DiffEntry] = []

    for oi, gi, d, lvl, res in assignment:
        o = orig[oi] if oi is not None else None
        g = gen[gi] if gi is not None else None
        if o is not None and g is not None:
            what = _what_differs(o, g, lvl)
            primary_instance = lvl.get("primary") == MATCH_LEVEL_INSTANCE
            if d <= d_match and primary_instance:
                out.append(DiffEntry(ENTRY_MATCHED, o.span_id, g.span_id, d, dict(lvl),
                                     onset_residual_s=res,
                                     single_window=o.single_window or g.single_window))
            elif d <= d_sub and lvl.get("primary") in (MATCH_LEVEL_INSTANCE, MATCH_LEVEL_CLASS):
                out.append(DiffEntry(ENTRY_SUBSTITUTED, o.span_id, g.span_id, d, dict(lvl), what,
                                     onset_residual_s=res,
                                     single_window=o.single_window or g.single_window))
            else:
                out.append(_missing(o, warp, gen_end_s, gen_unobservable, absent_participants))
                out.append(DiffEntry(ENTRY_HALLUCINATED, "", g.span_id, evidence_status=OBSERVED,
                                     outcome=PRESENT, single_window=g.single_window))
        elif o is not None:
            out.append(_missing(o, warp, gen_end_s, gen_unobservable, absent_participants))
        elif g is not None:
            out.append(DiffEntry(ENTRY_HALLUCINATED, "", g.span_id, evidence_status=OBSERVED,
                                 outcome=PRESENT, single_window=g.single_window))
    return out


def _what_differs(o: InteractionSpan, g: InteractionSpan, lvl: Dict[str, str]) -> List[str]:
    out: List[str] = []
    if lvl.get("primary") == MATCH_LEVEL_CLASS:
        out.append("instance")
    if o.tuple.verb_family != g.tuple.verb_family:
        out.append("verb")
    if lvl.get("destination") not in (MATCH_LEVEL_INSTANCE, None) and (
            o.tuple.destination is not None or g.tuple.destination is not None):
        out.append("destination")
    if o.tuple.state_change_type != g.tuple.state_change_type:
        out.append("state")
    return out or ["unspecified"]


def _missing(o: InteractionSpan, warp: Warp, gen_end_s: Optional[float],
             gen_unobservable: Set[str], absent_participants: Set[str]) -> DiffEntry:
    """A missing entry, and WHY — the distinction §7.1 step 3 insists on.

    ``not_reached``: the generation ended before this span's warped onset.  That is an OBSERVED
    absence — the generation did not do it — so a generation that stops before the difficult part
    of the outcome fails it rather than escaping it.

    ``perception_gap``: the participants are outside the generation's detection vocabulary, or the
    warped span falls in windows its caches never processed.  The channel could not look, so the
    entry is ``unobservable`` and leaves the point estimate for the optimistic bound.
    """
    warped = warp.to_gen(o.span.start_s)
    if gen_end_s is not None and warped > gen_end_s:
        e = DiffEntry(ENTRY_MISSING, o.span_id, "", evidence_status=OBSERVED, outcome=ABSENT,
                      reason=REASON_NOT_REACHED, single_window=o.single_window)
        e.explanation = (f"the generation ends {warped - gen_end_s:.2f}s before this span's "
                         f"warped onset")
        return e
    participants = {getattr(getattr(o.tuple, slot), "participant", "")
                    for slot in ("primary_object", "destination", "tool_object", "actor")
                    if getattr(o.tuple, slot) is not None}
    if participants & absent_participants:
        missing_p = sorted(participants & absent_participants)
        return DiffEntry(ENTRY_UNOBSERVABLE, o.span_id, "", evidence_status=UNOBSERVABLE,
                         reason=REASON_PERCEPTION_GAP, side="gen",
                         why=f"participant {', '.join(missing_p)} outside the generated detection vocabulary",
                         single_window=o.single_window)
    if o.span_id in gen_unobservable:
        return DiffEntry(ENTRY_UNOBSERVABLE, o.span_id, "", evidence_status=UNOBSERVABLE,
                         reason=REASON_PERCEPTION_GAP, side="gen",
                         why="the warped span falls in windows the generation's caches never processed",
                         single_window=o.single_window)
    return DiffEntry(ENTRY_MISSING, o.span_id, "", evidence_status=OBSERVED, outcome=ABSENT,
                     reason="never_started", single_window=o.single_window)


# ------------------------------------------------------------------------------------------
# §7.1 steps 4-5 — precedence and timing, reported apart
# ------------------------------------------------------------------------------------------


def order_agreement(entries: Sequence[DiffEntry], orig: Dict[str, InteractionSpan],
                    gen: Dict[str, InteractionSpan], warp: Warp, tol: float = 0.25
                    ) -> Tuple[Optional[float], List[Tuple[str, str]]]:
    """Kendall τ over the MATCHED pairs, and the inverted pairs listed.

    ``not_applicable`` (``None``) under two matched pairs: one pair has no order.
    """
    matched = [e for e in entries if e.entry_type == ENTRY_MATCHED and e.orig_id in orig and e.gen_id in gen]
    if len(matched) < 2:
        return None, []
    concordant = discordant = 0
    inverted: List[Tuple[str, str]] = []
    # the warp is monotone, so the order of two onsets on the generated clock is the order of
    # their warped-back values; only the TOLERANCE has to cross clocks, and it is expressed in
    # original-clock seconds, so it is scaled by the tempo ratio before it is compared to a
    # generated-clock difference
    tol_gen = float(tol) * max(float(getattr(warp, "ratio", 1.0)), 1e-6)
    for a, b in itertools.combinations(matched, 2):
        o_a, o_b = orig[a.orig_id].span.start_s, orig[b.orig_id].span.start_s
        if o_a == o_b:
            continue
        first_o = a if o_a < o_b else b
        second_o = b if o_a < o_b else a
        d_gen = gen[second_o.gen_id].span.start_s - gen[first_o.gen_id].span.start_s
        if d_gen < -tol_gen:
            discordant += 1
            inverted.append((first_o.orig_id, second_o.orig_id))
        else:
            concordant += 1
    total = concordant + discordant
    tau = ((concordant - discordant) / total) if total else None
    return tau, inverted


def timing_report(entries: Sequence[DiffEntry], tol: float = 0.25) -> Dict[str, Any]:
    """Reported APART from matching, so the warp cannot hide it (§7.1 step 5)."""
    res = [abs(float(e.onset_residual_s)) for e in entries
           if e.entry_type == ENTRY_MATCHED and e.onset_residual_s is not None]
    if not res:
        return {"residual_median_s": None, "residual_over_tol": None, "n": 0}
    res.sort()
    mid = res[len(res) // 2] if len(res) % 2 else 0.5 * (res[len(res) // 2 - 1] + res[len(res) // 2])
    return {"residual_median_s": round(mid, 4),
            "residual_over_tol": round(sum(1 for r in res if r > tol) / len(res), 4), "n": len(res)}


# ------------------------------------------------------------------------------------------
# §7.1 step 6 — events and links
# ------------------------------------------------------------------------------------------


def match_events(orig: Sequence[EventRecord], gen: Sequence[EventRecord],
                 interaction_entries: Sequence[DiffEntry], jaccard_min: float = 0.5) -> List[DiffEntry]:
    """Events are matched by their INTERACTION MEMBERSHIPS, not by their descriptions.

    Matching two one-sentence descriptions with a text model would put the model in the position
    of deciding the score; membership is a function of the records.
    """
    pair_of = {e.orig_id: e.gen_id for e in interaction_entries
               if e.entry_type in (ENTRY_MATCHED, ENTRY_SUBSTITUTED) and e.gen_id}
    out: List[DiffEntry] = []
    used: Set[str] = set()
    for o in orig:
        projected = {pair_of[i] for i in o.interactions if i in pair_of}
        best, best_j = None, 0.0
        for g in gen:
            if g.event_id in used:
                continue
            gs = set(g.interactions)
            union = projected | gs
            j = (len(projected & gs) / len(union)) if union else 0.0
            if j > best_j:
                best, best_j = g, j
        if best is not None and best_j >= jaccard_min:
            used.add(best.event_id)
            out.append(DiffEntry(ENTRY_MATCHED, o.event_id, best.event_id, 1.0 - best_j))
        elif o.evidence_status != OBSERVED:
            out.append(DiffEntry(ENTRY_UNOBSERVABLE, o.event_id, "", evidence_status=o.evidence_status,
                                 side="orig", why="the original's own event is unobservable"))
        else:
            out.append(DiffEntry(ENTRY_MISSING, o.event_id, "", evidence_status=OBSERVED, outcome=ABSENT))
    for g in gen:
        if g.event_id not in used:
            out.append(DiffEntry(ENTRY_HALLUCINATED, "", g.event_id, evidence_status=OBSERVED))
    return out


def match_links(orig: Sequence[CausalLink], gen: Sequence[CausalLink],
                interaction_entries: Sequence[DiffEntry]) -> List[DiffEntry]:
    """A link matches when both its endpoints matched and the mechanism family agrees."""
    pair_of = {e.orig_id: e.gen_id for e in interaction_entries
               if e.entry_type in (ENTRY_MATCHED, ENTRY_SUBSTITUTED) and e.gen_id}
    by_key: Dict[Tuple[str, str, str], CausalLink] = {
        (l.cause_id, l.effect_id, l.family): l for l in gen}
    used: Set[str] = set()
    out: List[DiffEntry] = []
    for l in orig:
        key = (pair_of.get(l.cause_id, ""), pair_of.get(l.effect_id, ""), l.family)
        hit = by_key.get(key)
        if hit is not None and hit.link_id not in used:
            used.add(hit.link_id)
            out.append(DiffEntry(ENTRY_MATCHED, l.link_id, hit.link_id, 0.0))
        elif l.evidence_status != OBSERVED or not key[0] or not key[1]:
            out.append(DiffEntry(ENTRY_UNOBSERVABLE, l.link_id, "", evidence_status=UNOBSERVABLE,
                                 side="gen", reason=REASON_PERCEPTION_GAP,
                                 why="an endpoint of this link has no counterpart to be judged against"))
        else:
            out.append(DiffEntry(ENTRY_MISSING, l.link_id, "", evidence_status=OBSERVED, outcome=ABSENT))
    for l in gen:
        if l.link_id not in used:
            out.append(DiffEntry(ENTRY_HALLUCINATED, "", l.link_id, evidence_status=OBSERVED))
    return out


# ------------------------------------------------------------------------------------------
# §7.3 explanations
# ------------------------------------------------------------------------------------------


def explain_entries(model: Optional[ProModel], entries: Sequence[DiffEntry],
                    orig: Dict[str, InteractionSpan], gen: Dict[str, InteractionSpan],
                    reasons: Sequence[str], *, facts_orig: str = "", facts_gen: str = "",
                    max_explanations: int = 7, ledger: Optional[Any] = None) -> None:
    """One call per entry code could not settle.  ``perception_gap`` is a STATUS, not an erasure.

    When the model says the object never appears in one side's facts, the entry becomes
    ``unobservable``: it leaves the point estimate and enters the optimistic bound of every score
    that read it.  It is never removed from the denominator, so a ``missing`` interaction that
    becomes ``unobservable`` can only widen the interval — it cannot raise the headline.
    """
    unsettled = [e for e in entries
                 if e.entry_type in (ENTRY_SUBSTITUTED, ENTRY_MISSING, ENTRY_HALLUCINATED)
                 and not e.explanation]
    if model is None or not unsettled:
        return
    kept = unsettled[:max(0, int(max_explanations))]
    if ledger is not None and len(unsettled) > len(kept):
        # declare the population the cap cut FROM, not just the number it cut: without it
        # the ledger can only floor `considered` at the omissions and reports 7 of 7 where
        # the truth is 7 of 14
        ledger.note("l5.max_explanations", len(unsettled) - len(kept),
                    n_considered=len(unsettled))
    # One batch over the unsettled entries.  These calls carry NO image — L5 compares RECORDS,
    # not frames — so they group together and run at the text rate.
    payloads = model.call_many([
        CallSpec("l5_explanation", "explanation",
                 kw={"record_a": _render(orig.get(e.orig_id)),
                     "record_b": _render(gen.get(e.gen_id)),
                     "span_a": _span_str(orig.get(e.orig_id)),
                     "span_b": _span_str(gen.get(e.gen_id)),
                     "facts_a": facts_orig, "facts_b": facts_gen,
                     "entry_type": e.entry_type, "reason_list": ", ".join(reasons)})
        for e in kept]) if kept else []
    for e, payload in zip(kept, payloads):
        e.explanation = str(payload.get("explanation") or "")
        reason = str(payload.get("reason") or "").strip().lower()
        if reason in reasons:
            if reason == REASON_PERCEPTION_GAP:
                was = e.entry_type
                e.entry_type = ENTRY_UNOBSERVABLE
                e.evidence_status = UNOBSERVABLE
                # a hallucination that turns out to be a perception gap is unobservable on the
                # ORIGINAL side (the original's facts never contained the object), and a missing
                # or substituted one on the generated side
                e.side = "orig" if was == ENTRY_HALLUCINATED else "gen"
                e.why = "the model could not tell whether the object is absent or merely unseen"
            e.reason = reason
        e.cites = [str(c) for c in payload.get("cites") or []]


def _render(s: Optional[InteractionSpan]) -> str:
    if s is None:
        return "nothing"
    t = s.tuple
    bits = [t.verb or t.verb_raw or "?"]
    for name, e in (("on", t.primary_object), ("with", t.tool_object), ("into", t.destination)):
        if e is not None:
            bits.append(f"{name} {e.label}")
    return " ".join(bits)


def _span_str(s: Optional[InteractionSpan]) -> str:
    return f"{s.span.start_s:.2f}-{s.span.end_s:.2f}s" if s is not None else "(no span)"


def compose_explanation(diff: SemanticDiff, failed_predicates: Sequence[str],
                        implausible_ids: Sequence[str]) -> str:
    """The code composition: every typed reason, every failed predicate, every implausible id."""
    bits: List[str] = []
    counts: Dict[str, int] = {}
    for e in diff.interactions:
        counts[e.entry_type] = counts.get(e.entry_type, 0) + 1
    bits.append("interactions: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if failed_predicates:
        bits.append("failed resulting-state predicates: " + "; ".join(failed_predicates))
    if implausible_ids:
        bits.append("implausible verdicts: " + ", ".join(implausible_ids))
    reasons = sorted({e.reason for e in diff.interactions if e.reason})
    if reasons:
        bits.append("reasons: " + ", ".join(reasons))
    return ". ".join(bits) + "."


def paraphrase(model: Optional[ProModel], composition: str, failed_predicates: Sequence[str],
               implausible_ids: Sequence[str]) -> str:
    """One paraphrase call, CHECKED by code.

    A paraphrase that drops a failed predicate or an implausible verdict id is regenerated once,
    then replaced by the code composition.  The model does not get to decide what the account
    omits — an omission is how a summary turns a failure into a success.
    """
    must = list(failed_predicates) + list(implausible_ids)
    if model is None:
        return composition
    for _attempt in range(2):
        payload = model.call("l5_explanation", "paraphrase", composition=composition,
                             must_mention_predicates="; ".join(failed_predicates) or "(none)",
                             must_mention_verdicts=", ".join(implausible_ids) or "(none)")
        text = str(payload.get("explanation") or "")
        if text and paraphrase_is_complete(text, must):
            return text
    logger.info("paraphrase dropped a required mention twice: the code composition stands")
    return composition


# ------------------------------------------------------------------------------------------
# §7.4 Verdict — one judgement, one vote, in one family
# ------------------------------------------------------------------------------------------


def fold_by_family(judgements: Sequence[Judgement]) -> Dict[str, Dict[str, Any]]:
    """Group judgements by ``primary_family`` and fold each family to ONE vote.

    A code-computed check's primary family is its cache; anything an MLLM reading decided has
    primary family ``mllm``, whatever caches it was shown.  Within a family the majority decides;
    a tie is ``none``.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    for j in judgements:
        if j.evidence_status != OBSERVED or j.vote == VOTE_NONE:
            continue
        slot = groups.setdefault(j.primary_family, {"same": 0, "different": 0, "base": set(), "names": []})
        slot[j.vote] = slot.get(j.vote, 0) + 1
        slot["base"] |= j.base
        slot["names"].append(j.name)
    for family, slot in groups.items():
        slot["vote"] = (VOTE_SAME if slot["same"] > slot["different"]
                        else VOTE_DIFFERENT if slot["different"] > slot["same"] else VOTE_NONE)
    return {f: s for f, s in groups.items() if s["vote"] != VOTE_NONE}


def collapse_nested(groups: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[List[str]]]:
    """Lineage decides SAMENESS, not multiplicity (§7.4).

    An ``mllm`` group whose evidence base is a SUBSET of a code group's base was shown nothing
    beyond that group's evidence: the two are one piece of evidence and count once for
    ``min_sources``.  Two groups with merely overlapping lineage remain two.

    Only the ``mllm`` group can be collapsed this way.  Collapsing two code groups on a subset
    relation would fold independent caches together whenever one happened to be derived from the
    other's inputs.
    """
    out: List[Dict[str, Any]] = []
    collapsed: List[List[str]] = []
    mllm = groups.get("mllm")
    absorbed = False
    for family, slot in sorted(groups.items()):
        if family == "mllm":
            continue
        entry = {"family": family, "vote": slot["vote"], "names": list(slot["names"])}
        if (mllm is not None and not absorbed and mllm["base"] and mllm["base"] <= slot["base"]):
            entry["names"] += list(mllm["names"])
            entry["absorbed_mllm"] = True
            collapsed.append([family, "mllm"])
            absorbed = True
        out.append(entry)
    if mllm is not None and not absorbed:
        out.append({"family": "mllm", "vote": mllm["vote"], "names": list(mllm["names"])})
    return out, collapsed


def pair_verdict(judgements: Sequence[Judgement], *, min_sources: int = 2,
                 majority: float = 0.6) -> Dict[str, Any]:
    """``same_event`` | ``different_outcome`` | ``undecidable`` — nothing in PRO adds a fourth.

    Invariant (``test_one_judgement_never_satisfies_min_sources``): with every judgement but one
    removed, the verdict is ``undecidable`` whatever that judgement's lineage.
    """
    groups = fold_by_family(judgements)
    families, collapsed = collapse_nested(groups)
    for_ = [g["family"] for g in families if g["vote"] == VOTE_SAME]
    against = [g["family"] for g in families if g["vote"] == VOTE_DIFFERENT]
    n = len(families)
    if n < int(min_sources):
        return {"outcome": VERDICT_UNDECIDABLE, "source": "code",
                "families_for": for_, "families_against": against, "collapsed": collapsed,
                "reason": f"{n} independent evidence famil{'y' if n == 1 else 'ies'} "
                          f"(min_sources={min_sources})"}
    share_same = len(for_) / n
    if share_same >= majority:
        outcome, reason = VERDICT_SAME_EVENT, f"{len(for_)}/{n} families agree"
    elif (len(against) / n) >= majority:
        outcome, reason = VERDICT_DIFFERENT_OUTCOME, f"{len(against)}/{n} families disagree"
    else:
        outcome, reason = VERDICT_UNDECIDABLE, f"neither side reaches the {majority:.0%} majority"
    return {"outcome": outcome, "source": "code", "families_for": for_,
            "families_against": against, "collapsed": collapsed, "reason": reason}


def judgements_from(diff: SemanticDiff, outcome_report: Optional[Dict[str, Any]],
                    interaction_f1: Optional[float], threshold: float = 0.6) -> List[Judgement]:
    """The judgements a pair verdict votes with, each with its single ``primary_family`` (§7.4).

    ``interaction_diff`` -> ``mllm`` (its tuples are MLLM completions); ``causal_links`` -> ``mllm``
    (hypotheses); each ``outcome`` predicate -> the CHANNEL it names, because ``outcome.evaluate``
    decides it from caches by code, with a Planner-added predicate -> ``mllm``.
    """
    out: List[Judgement] = []
    if interaction_f1 is not None:
        out.append(Judgement("interaction_diff",
                             VOTE_SAME if interaction_f1 >= threshold else VOTE_DIFFERENT,
                             "mllm", merge_lineage(diff.lineage, ["mllm"]), interaction_f1))
    n_links_matched = sum(1 for e in diff.causal_links if e.entry_type == ENTRY_MATCHED)
    n_links = sum(1 for e in diff.causal_links if e.entry_type != ENTRY_UNOBSERVABLE)
    if n_links:
        ratio = n_links_matched / n_links
        out.append(Judgement("causal_links", VOTE_SAME if ratio >= threshold else VOTE_DIFFERENT,
                             "mllm", merge_lineage(diff.lineage, ["mllm"]), ratio))
    for row in (outcome_report or {}).get("predicates") or []:
        kind = str(row.get("kind") or "relation")
        family = {"relation": "relation", "contact": "contact", "posture": "pose"}.get(kind, "relation")
        if str(row.get("source")) == "planner":
            family = "mllm"
        status = str(row.get("status") or "unknown")
        if status == "unknown":
            continue
        out.append(Judgement(f"outcome:{row.get('id')}",
                             VOTE_SAME if status == "matched" else VOTE_DIFFERENT,
                             family, [family], None))
    return out
