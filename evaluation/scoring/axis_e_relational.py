"""
Axis E — Relational & event fidelity (paired).

Metrics
-------
- ``scene_graph_triple_f1`` : per aligned frame, F1 between the
  (source_label, relation, target_label) edge sets of the two scene graphs
  (geometric graph; the VLM-enriched graph is scored separately when
  cached).
- ``rcc8_frame_agreement`` : per aligned frame, fraction of common object
  pairs whose RCC-8 code matches.
- ``contact_event_score`` : recall of the original's post-PNR contact
  events in the generated video plus an onset-timing score
  exp(-|Δt| / tau_event_s). "The cup falls 0.5 s late" scores far higher
  than "the cup never falls".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Contact-event matching is chronological within an onset tolerance and inherently
# O(N_orig x N_gen). A degenerate contact-detector flood (objects packed
# inside the 5px threshold at native resolution can emit >200k events for
# a single long clip) makes the naive double loop take billions of
# iterations. We bucket by object pair (behaviour-preserving) and hard-cap
# each side to keep the worst case bounded; the cap only ever engages on
# floods whose event count is already far past any meaningful signal.
_MAX_CONTACT_EVENTS = 6000

# The change-based semantic metrics (§5.6.1) reduce a contact cache to a set of CANONICAL class
# pairs, which is bounded by the class vocabulary however many raw events the detector emitted, so
# a raw-count flood is not a reason to discard them: on OOPS 8714 (a crowd around a pickup truck)
# the original's cache holds 8083 events — mostly one-frame flickers — and the count cap alone
# silenced the one metric that asks whether the collision happened. The raw cap here is a compute
# bound only; the meltdown test that matters is the number of DISTINCT canonical pairs that survive
# the duration and focal filters (`max_semantic_pairs`).
_MAX_SEMANTIC_RAW_EVENTS = 200_000

from evaluation.scoring.common import (
    canonical_label,
    is_degenerate_pair_key,
    norm_label,
    norm_pair_rel,
    safe_mean,
)
from evaluation.scoring.context import VideoPairContext


def _edge_set(graph: Dict[str, Any]) -> Set[Tuple[str, str, str]]:
    edges = set()
    for e in graph.get("edges", []) or []:
        s = norm_label(e.get("source_label", ""))
        t = norm_label(e.get("target_label", ""))
        r = str(e.get("relation", "")).lower()
        # s == t: distinct instances collapsed onto one label — a
        # self-edge artifact, not a scorable relation.
        if s and t and r and s != t:
            edges.add((s, r, t))
    return edges


def _frame_f1(orig_edges: Set, gen_edges: Set) -> float:
    if not orig_edges and not gen_edges:
        return 1.0
    inter = len(orig_edges & gen_edges)
    p = inter / len(gen_edges) if gen_edges else 0.0
    r = inter / len(orig_edges) if orig_edges else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def _graph_f1(ctx: VideoPairContext, tool: str) -> Dict[str, Any]:
    orig_graphs = ctx.orig(tool).get("frame_graphs", {}) or {}
    gen_graphs = ctx.gen(tool).get("frame_graphs", {}) or {}
    if not orig_graphs or not gen_graphs:
        return {"score": None, "reason": f"{tool} cache missing"}
    f1s = []
    n_covered = 0
    n_both_empty = 0
    for o, g in ctx.align.pairs:
        og = orig_graphs.get(str(o))
        gg = gen_graphs.get(str(g))
        if og is None or gg is None:
            continue
        n_covered += 1
        oe, ge = _edge_set(og), _edge_set(gg)
        if not oe and not ge:
            n_both_empty += 1
            continue  # no positive relational evidence; not a perfect match
        f1s.append(_frame_f1(oe, ge))
    n_pairs = max(1, len(ctx.align.pairs))
    return {
        "score": safe_mean(f1s),
        "num_aligned_frames": len(f1s),
        # Coverage diagnostics: a high F1 over few covered frames (or over
        # mostly both-empty frames, which score 1.0) is weak evidence.
        "graph_coverage": round(n_covered / n_pairs, 4),
        "evidence_coverage": n_covered / n_pairs,
        "both_empty_fraction": round(n_both_empty / max(1, n_covered), 4)
        if n_covered else None,
    }


def _rle(seq: List[str]) -> List[str]:
    """Run-length compress a symbol sequence (keep order, drop repeats)."""
    out: List[str] = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return out


def _lcs_ratio(a: List[str], b: List[str]) -> float:
    """Longest-common-subsequence similarity: 2·LCS / (|a| + |b|)."""
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i, j] = dp[i - 1, j - 1] + 1
            else:
                dp[i, j] = max(dp[i - 1, j], dp[i, j - 1])
    return 2.0 * float(dp[len(a), len(b)]) / (len(a) + len(b))


def _graph_set_f1(ctx: VideoPairContext, tool: str) -> Dict[str, Any]:
    """Tempo-free relational agreement (agentic §5.6.1, level S): F1 between the edge SETS
    accumulated over the whole compared window of each side."""
    orig_graphs = ctx.orig(tool).get("frame_graphs", {}) or {}
    gen_graphs = ctx.gen(tool).get("frame_graphs", {}) or {}
    if not orig_graphs or not gen_graphs:
        return {"score": None, "reason": f"{tool} cache missing"}
    os_, oe = ctx.align.frame_bounds("orig")
    gs, ge = ctx.align.frame_bounds("gen")
    o_edges: Set[Tuple[str, str, str]] = set()
    g_edges: Set[Tuple[str, str, str]] = set()
    n_o = n_g = 0
    for k, g in orig_graphs.items():
        if str(k).isdigit() and os_ <= int(k) < oe:
            o_edges |= _edge_set(g); n_o += 1
    for k, g in gen_graphs.items():
        if str(k).isdigit() and gs <= int(k) < ge:
            g_edges |= _edge_set(g); n_g += 1
    if n_o == 0 or n_g == 0:
        return {"score": None, "status": "missing", "reason": "no graphs inside the compared window"}
    if not o_edges and not g_edges:
        return {"score": None, "status": "not_applicable", "reason": "no relations on either side"}
    return {"score": _frame_f1(o_edges, g_edges), "num_orig_edges": len(o_edges), "num_gen_edges": len(g_edges),
            "num_orig_graphs": n_o, "num_gen_graphs": n_g}


# ---------------------------------------------------------------------------
# Tempo-free semantic metrics that measure CHANGE, not presence (agentic §5.6.1, review 8)
# ---------------------------------------------------------------------------
# A frozen or hovering continuation keeps the PNR's contacts and relations, so set
# recall scores it as the same event. These metrics compare what STARTS, what CHANGES
# and how the future ENDS, on canonical labels (person-class collapsed), weighted
# toward the Planner's focal actors, with detector clutter filtered out.


def _semantic_params(ctx: VideoPairContext) -> Dict[str, Any]:
    focal = {canonical_label(x) for x in (ctx.param("focal_labels", None) or []) if x}
    return {
        "focal": {f for f in focal if f},
        "focal_weight": float(ctx.param("focal_weight", 3.0)),
        "pair_filter": str(ctx.param("semantic_pair_filter", "person_or_focal")),
        "min_contact_s": float(ctx.param("min_contact_s", 0.1)),
        "end_fraction": float(ctx.param("end_state_fraction", 0.25)),
        "persist": max(1, int(ctx.param("transition_persist_frames", 2))),
        "max_pairs": max(1, int(ctx.param("max_semantic_pairs", 64))),
        "merge_gap_s": float(ctx.param("contact_merge_gap_s", 0.2)),
        "min_label_overlap": float(ctx.param("min_label_overlap", 0.2)),
        # onset TIMES are compared on the original's clock: a generated onset is divided by the
        # estimated tempo before the tolerance applies (a 2x slower generation lands 2x later)
        "onset_tolerance_s": float(ctx.param("contact_onset_tolerance_s", 0.5)),
        "tempo_ratio": float(getattr(ctx.align, "estimated_tempo", None) or 1.0),
    }


def _vocab_gate(o_labels: Set[str], g_labels: Set[str], P: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Refuse to score when the generated side's perception never looked for the classes we compare.

    OOPS 8714 (review 10): wan2.7's generated caches contain no ``person`` at all — the open-vocabulary
    detector on that video discovered ``cooler, flag, hand, object, shorts, truck`` — so every
    person pair and person relation was "missing" and the landing generation scored 0.0 while a
    hovering one, whose cache did contain a person, scored 0.4. A label the detector never sought is
    MISSING EVIDENCE, not a wrong outcome (§3.3 four-way status), and must widen the interval instead.

    A generation that genuinely shows a different scene shares almost nothing with the original's
    inventory (the mismatch floor: closet, mirror, tennis racket) and is still scored 0: the gate
    engages only when the rest of the scene DOES correspond (Jaccard >= ``min_label_overlap``) and
    precisely the focal / person classes are absent.
    """
    if not P["focal"] and P["pair_filter"] != "person_or_focal":
        return None
    need = set(P["focal"]) or {"person"}
    if not (need & o_labels) or (need & g_labels):
        return None
    union = o_labels | g_labels
    jac = len(o_labels & g_labels) / len(union) if union else 0.0
    if jac < P["min_label_overlap"]:
        return None                              # a different scene, not a vocabulary gap
    return {"score": None, "status": "missing",
            "reason": f"label_vocabulary_mismatch: {sorted(need & o_labels)} absent from the generated "
                      f"side's inventory (scene overlap {jac:.2f})",
            "orig_labels": sorted(o_labels)[:20], "gen_labels": sorted(g_labels)[:20],
            "label_jaccard": round(jac, 4)}


def _touches(labels, focal: Set[str], mode: str) -> bool:
    if mode == "all":
        return True
    return "person" in labels or bool(focal & set(labels))


def _wf1(orig: Set, gen: Set, weight) -> Optional[float]:
    """Weighted F1 between two sets (None when both are empty)."""
    if not orig and not gen:
        return None
    wo = sum(weight(x) for x in orig)
    wg = sum(weight(x) for x in gen)
    wi = sum(weight(x) for x in orig & gen)
    p = wi / wg if wg > 0 else 0.0
    r = wi / wo if wo > 0 else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def _canon_pair(ev: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    raw = ev.get("pair") or []
    if len(raw) != 2:
        return None
    return _canon_keys(str(raw[0]), str(raw[1]))


def _canon_keys(a: str, b: str) -> Optional[Tuple[str, str]]:
    if a == b:
        return None                                  # literally the same object key
    ca, cb = canonical_label(a), canonical_label(b)
    if not ca or not cb:
        return None
    # two DISTINCT instances of one class (man_18 vs man_20) are a real pair: a person-person
    # collision is the event, not a degenerate self-pair
    return (ca, cb) if ca <= cb else (cb, ca)


def _contacts_in(ctx: VideoPairContext, side: str, lo: int, hi: int, min_dur_frames: int, merge_gap_frames: int):
    """([(pair, start, end, began_inside)], n_raw) for contact spans overlapping [lo, hi); None if
    the cache is missing; the string 'flood' only past the compute bound.

    The detector writes one entry per SAMPLED FRAME on which a pair touches (`duration_frames: 1`,
    the same pair recurring dozens of times), so a duration filter applied to the raw entries would
    discard every contact in the cache. Entries of the same instance pair separated by no more than
    ``merge_gap_frames`` are merged into one span first, and the duration filter then means what it
    says: a contact seen in a single sample is flicker, one that persists is an event.
    """
    data = ctx.orig("contact_detector") if side == "orig" else ctx.gen("contact_detector")
    if not data or "contact_events" not in data or data.get("error"):
        return None
    by_pair: Dict[Tuple[str, str], List[List[int]]] = defaultdict(list)
    n_seen = 0
    for ev in data.get("contact_events") or []:
        if not isinstance(ev, dict):
            continue
        s = ev.get("start_frame", ev.get("frame"))
        if s is None:
            continue
        e = ev.get("end_frame", s)
        s, e = int(s), int(e if e is not None else s)
        if e < lo or s >= hi:
            continue
        n_seen += 1
        if n_seen > _MAX_SEMANTIC_RAW_EVENTS:
            return "flood"
        raw = ev.get("pair") or []
        if len(raw) != 2:
            continue
        by_pair[(str(raw[0]), str(raw[1]))].append([s, e])
    out = []
    for (a, b), spans in by_pair.items():
        pair = _canon_keys(a, b)
        if pair is None:
            continue
        spans.sort()
        merged = [list(spans[0])]
        for s, e in spans[1:]:
            if s - merged[-1][1] <= merge_gap_frames:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            if (e - s + 1) < min_dur_frames:
                continue
            # an ONSET must begin after the window opens: a contact already present in the window's
            # first sample was carried over (a frozen continuation holds the PNR's contacts and would
            # otherwise report every one of them as newly begun — it scored 0.77 on OOPS 8714)
            out.append((pair, s, e, s > lo + merge_gap_frames))
    return out, n_seen


def _first_onsets(spans, lo: int, fps: float) -> Dict[Tuple[str, str], float]:
    """pair -> seconds after the window opens at which the pair FIRST begins touching."""
    out: Dict[Tuple[str, str], float] = {}
    for pair, s, _e, new in spans:
        if new:
            t = (int(s) - lo) / max(float(fps), 1e-6)
            out[pair] = min(t, out[pair]) if pair in out else t
    return out


def _event_onset_f1(ctx: VideoPairContext, P: Dict[str, Any]) -> Dict[str, Any]:
    """F1 over contact PAIRS whose contact begins inside each side's future, matched IN TIME.

    A pair counts as matched only when its first onset in the generation falls within
    ``onset_tolerance_s`` of its first onset in the original (generated time divided by the
    estimated tempo). Carried-over contacts (already touching at the PNR) are not onsets, so a
    frozen continuation scores 0; and a hover that brushes every object at the wrong moment
    (OOPS 8714, pixverse: 47,934 raw contact entries, every person pair "beginning" at once)
    earns nothing for the pairs it names but times wrongly — a label-set F1 gave it 0.93.
    F1, not recall: a longer or busier generation pays for the pairs it invents.
    """
    ocs, oce = ctx.align.frame_bounds("orig")
    gcs, gce = ctx.align.frame_bounds("gen")
    o = _contacts_in(ctx, "orig", ocs, oce, max(1, int(round(P["min_contact_s"] * ctx.align.orig_fps))),
                     max(1, int(round(P["merge_gap_s"] * ctx.align.orig_fps))))
    g = _contacts_in(ctx, "gen", gcs, gce, max(1, int(round(P["min_contact_s"] * ctx.align.gen_fps))),
                     max(1, int(round(P["merge_gap_s"] * ctx.align.gen_fps))))
    if o is None or g is None:
        return {"score": None, "status": "missing", "reason": "contact extraction missing or failed"}
    if o == "flood" or g == "flood":
        return {"score": None, "status": "missing", "reason": "contact detector flood; score invalidated"}
    (o, n_raw_o), (g, n_raw_g) = o, g
    gate = _vocab_gate({x for p, *_ in o for x in p}, {x for p, *_ in g for x in p}, P)
    if gate is not None:
        return {**gate, "num_raw_events_orig": n_raw_o, "num_raw_events_gen": n_raw_g}
    o_t = _first_onsets(o, ocs, ctx.align.orig_fps)
    g_t = _first_onsets(g, gcs, ctx.align.gen_fps)
    mode = P["pair_filter"]
    o_f = {p for p in o_t if _touches(p, P["focal"], mode)}
    g_f = {p for p in g_t if _touches(p, P["focal"], mode)}
    if not o_f and o_t:                               # nothing person/focal-related: fall back to every pair
        o_f, g_f, mode = set(o_t), set(g_t), "all"
    if max(len(o_f), len(g_f)) > P["max_pairs"]:
        # not a raw-count flood but a genuine meltdown: more distinct CLASS pairs begin touching than
        # any real scene has, so the onset set carries no signal
        return {"score": None, "status": "missing",
                "reason": f"contact detector meltdown: {max(len(o_f), len(g_f))} canonical onset pairs > {P['max_pairs']}",
                "num_raw_events_orig": n_raw_o, "num_raw_events_gen": n_raw_g}
    if not o_f:
        return {"score": None, "status": "not_applicable", "reason": "no new contact onsets in the original's future",
                "num_gen_onsets": len(g_f), "carried_over_pairs": len({p for p, *_ in o}),
                "num_raw_events_orig": n_raw_o, "num_raw_events_gen": n_raw_g}
    ratio = max(float(P["tempo_ratio"]), 1e-6)
    tol = float(P["onset_tolerance_s"])
    dt = {p: abs(o_t[p] - g_t[p] / ratio) for p in o_f & g_f}
    matched = {p for p, d in dt.items() if d <= tol + 1e-9}
    w = lambda pair: P["focal_weight"] if (P["focal"] and P["focal"] & set(pair)) else 1.0
    tp = sum(w(p) for p in matched)
    precision = tp / sum(w(p) for p in g_f) if g_f else 0.0
    recall = tp / sum(w(p) for p in o_f)
    score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "score": score, "precision": precision, "recall": recall,
        "num_orig_events": sum(1 for p, s, e, new in o if new and p in o_f),
        "num_gen_events": sum(1 for p, s, e, new in g if new and p in g_f),
        "num_orig_pairs": len(o_f), "num_gen_pairs": len(g_f), "num_matched_pairs": len(matched),
        "orig_onsets": sorted("__".join(p) for p in o_f), "gen_onsets": sorted("__".join(p) for p in g_f),
        "matched_pairs": sorted("__".join(p) for p in matched),
        "mistimed_pairs": sorted(f"{'__'.join(p)}:{dt[p]:+.2f}s" for p in set(dt) - matched),
        "missing_pairs": sorted("__".join(p) for p in o_f - g_f), "extra_pairs": sorted("__".join(p) for p in g_f - o_f),
        "onset_tolerance_s": tol, "tempo_ratio": ratio,
        "pair_filter": mode, "focal_labels": sorted(P["focal"]),
        "num_raw_events_orig": n_raw_o, "num_raw_events_gen": n_raw_g,      # detector noise stays visible
        "min_contact_s": P["min_contact_s"],
    }

def _edge_canon(e: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    s = canonical_label(e.get("source_label") or e.get("source") or "")
    t = canonical_label(e.get("target_label") or e.get("target") or "")
    r = str(e.get("relation") or e.get("type") or "").lower()
    if not (s and t and r):
        return None
    return (s, r, t)


def _relation_states(ctx: VideoPairContext, side: str, lo: int, hi: int) -> List[Set[Tuple[str, str, str]]]:
    """Per sampled frame inside [lo, hi): the set of canonical (subject, relation, object) edges."""
    data = ctx.orig("scene_graph_builder") if side == "orig" else ctx.gen("scene_graph_builder")
    fg = (data or {}).get("frame_graphs") or {}
    frames = sorted(int(k) for k in fg if str(k).isdigit() and lo <= int(k) < hi)
    states = []
    for f in frames:
        edges = set()
        for e in (fg[str(f)] or {}).get("edges") or []:
            if isinstance(e, dict):
                c = _edge_canon(e)
                if c and c[0] != c[2]:
                    edges.add(c)
        states.append(edges)
    return states


def _smooth_states(states: List[Set], persist: int) -> List[Set]:
    """Majority-filter each relation's presence series over a window of ``2*persist+1`` frames.

    A transition is a DERIVATIVE of the per-frame graph, so one dropped or spurious frame invents a
    gain and a loss. On OOPS 8714 that made even the ceiling (the original re-encoded) disagree with
    the original about its own transitions (F1 0.20) and the check was discarded as `fails_ceiling`.
    Smoothing first makes start state, end state and transitions depend on what actually persisted.
    """
    if len(states) < 3 or persist < 1:
        return states
    edges = sorted(set().union(*states)) if states else []
    if not edges:
        return states
    n = len(states)
    idx = {e: k for k, e in enumerate(edges)}
    x = np.zeros((len(edges), n), dtype=np.int32)
    for f, st in enumerate(states):
        for e in st:
            x[idx[e], f] = 1

    csum = np.concatenate([np.zeros((len(edges), 1), dtype=np.int64), np.cumsum(x, axis=1)], axis=1)
    out: List[Set] = []
    for f in range(n):
        lo, hi = max(0, f - persist), min(n, f + persist + 1)
        counts = csum[:, hi] - csum[:, lo]
        keep = counts * 2 >= (hi - lo)                  # majority of the frames actually inspected
        out.append({edges[k] for k in np.nonzero(keep)[0]})
    return out


def _transitions(states: List[Set], persist: int) -> Set[Tuple[Tuple[str, str, str], str]]:
    """Relations GAINED (absent at the window start, present in >= persist later frames) and LOST
    (present at the start, absent in the last `persist` frames): a frozen clip has none."""
    if len(states) < 2:
        return set()
    start, later = states[0], states[1:]
    k = min(persist, len(later))
    out = set()
    for e in set().union(*states):
        present_later = sum(1 for st in later if e in st)
        if e not in start and present_later >= k:
            out.add((e, "+"))
        if e in start and all(e not in st for st in later[-k:]):
            out.add((e, "-"))
    return out


def _end_state(states: List[Set], fraction: float) -> Set[Tuple[str, str, str]]:
    if not states:
        return set()
    n = max(1, int(np.ceil(fraction * len(states))))
    return set().union(*states[-n:])


def _relation_change_metrics(ctx: VideoPairContext, P: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    ocs, oce = ctx.align.frame_bounds("orig")
    gcs, gce = ctx.align.frame_bounds("gen")
    o_raw = _relation_states(ctx, "orig", ocs, oce)
    g_raw = _relation_states(ctx, "gen", gcs, gce)
    if not o_raw or not g_raw:
        miss = {"score": None, "status": "missing", "reason": "no scene graphs inside the compared window"}
        return {"relation_transition_f1": dict(miss), "end_state_relation_f1": dict(miss)}
    o_states = _smooth_states(o_raw, P["persist"])
    g_states = _smooth_states(g_raw, P["persist"])
    gate = _vocab_gate({x for st in o_states for e in st for x in (e[0], e[2])},
                       {x for st in g_states for e in st for x in (e[0], e[2])}, P)
    if gate is not None:
        return {"relation_transition_f1": dict(gate), "end_state_relation_f1": dict(gate)}
    mode = P["pair_filter"]
    keep = lambda e: _touches((e[0], e[2]), P["focal"], mode)
    w_edge = lambda e: P["focal_weight"] if (P["focal"] and P["focal"] & {e[0], e[2]}) else 1.0

    def _filtered(items, key):
        kept = {x for x in items if keep(key(x))}
        return kept if kept or not items else items          # fall back to everything when the filter empties a side

    o_tr, g_tr = _transitions(o_states, P["persist"]), _transitions(g_states, P["persist"])
    o_trf = _filtered(o_tr, lambda x: x[0]); g_trf = _filtered(g_tr, lambda x: x[0])
    if not o_trf and not g_trf:
        tr = {"score": None, "status": "not_applicable", "reason": "no relation change on either side",
              "num_orig_frames": len(o_states), "num_gen_frames": len(g_states)}
    else:
        tr = {"score": _wf1(o_trf, g_trf, lambda x: w_edge(x[0])),
              "num_orig_transitions": len(o_trf), "num_gen_transitions": len(g_trf),
              "orig_transitions": sorted(f"{s} {r} {o} {sign}" for (s, r, o), sign in o_trf)[:40],
              "missing": sorted(f"{s} {r} {o} {sign}" for (s, r, o), sign in o_trf - g_trf)[:40],
              "num_orig_frames": len(o_states), "num_gen_frames": len(g_states)}
    o_end, g_end = _end_state(o_states, P["end_fraction"]), _end_state(g_states, P["end_fraction"])
    o_endf, g_endf = _filtered(o_end, lambda x: x), _filtered(g_end, lambda x: x)
    if not o_endf and not g_endf:
        es = {"score": None, "status": "not_applicable", "reason": "no relations in either end state"}
    else:
        es = {"score": _wf1(o_endf, g_endf, w_edge), "num_orig_edges": len(o_endf), "num_gen_edges": len(g_endf),
              "end_fraction": P["end_fraction"],
              "missing": sorted(f"{s} {r} {o}" for s, r, o in o_endf - g_endf)[:40]}
    return {"relation_transition_f1": tr, "end_state_relation_f1": es}



# --------------------------------------------------------------------------
# End pose (§5.6.1, fifteenth review): the posture the focal actor ENDS in
# --------------------------------------------------------------------------
# On OOPS 8714 the original ends with the man flat on the sand (the "oops");
# wan2.7's continuation flips him onto his feet and he stands by the truck. Contact
# onsets, relation sets and CLIP similarity all read that as the same event — none of
# them can tell a crash from a landing. The box of the tracked actor can: a standing
# person is tall and narrow, a fallen one is short and wide and low in the frame.
_POSE_SCALES = {"log_aspect": 0.45, "height_frac": 0.20, "center_y_frac": 0.20, "bottom_frac": 0.20}
_POSE_WEIGHTS = {"log_aspect": 0.50, "height_frac": 0.20, "center_y_frac": 0.15, "bottom_frac": 0.15}


def _frame_geometry(ctx: VideoPairContext, side: str) -> Tuple[float, float]:
    """(width, height) of the side's frames: the tracker's metadata, then the detector's (older
    original caches carry no geometry on the tracker), then the largest observed box extent."""
    for tool in ("object_tracker", "object_detector"):
        meta = (ctx.orig_meta if side == "orig" else ctx.gen_meta)(tool)
        try:
            w, h = float(meta.get("width") or 0), float(meta.get("height") or 0)
        except (TypeError, ValueError):
            continue
        if w > 0 and h > 0:
            return w, h
    data = ctx.orig("object_tracker") if side == "orig" else ctx.gen("object_tracker")
    xs, ys = [1.0], [1.0]
    for tr in (data.get("tracks") or {}).values():
        for pt in (tr or {}).get("trajectory") or []:
            if isinstance(pt, dict) and pt.get("bbox"):
                xs.append(float(pt["bbox"][2])); ys.append(float(pt["bbox"][3]))
    return max(xs), max(ys)


def _pose_of(bbox: Sequence[float], w: float, h: float) -> Optional[Dict[str, float]]:
    bw, bh = float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1])
    if bw <= 0 or bh <= 0 or h <= 0:
        return None
    return {"log_aspect": float(np.log(bw / bh)), "height_frac": bh / h,
            "center_y_frac": (float(bbox[1]) + float(bbox[3])) / 2.0 / h, "bottom_frac": float(bbox[3]) / h,
            "area": bw * bh}


def posture(descriptor: Optional[Dict[str, float]]) -> str:
    """A readable label for one descriptor — what a reader (and the ++ loop) needs to see."""
    if not descriptor:
        return "unknown"
    la = float(descriptor.get("log_aspect", 0.0))
    if la <= -0.35:
        return "upright"
    if la >= 0.35:
        return "flat"
    return "compact"


def _end_pose(ctx: VideoPairContext, side: str, focal: Set[str], tail_s: float) -> Dict[str, Any]:
    """Median pose descriptor of the largest focal track over the LAST ``tail_s`` seconds of the
    side's compared future, plus the labels the side's tracker knows (for the vocabulary gate).

    A tail in seconds, not a fraction: "how it ended" is a moment, and a fraction of a 10 s
    captaincook future would average over 2.5 s of action. The median over the tail (>= 3 samples)
    survives a single mis-drawn box while still following a fall that happens late — the estimator
    is deliberately short, because the question is the state at the end, not over the last quarter.
    """
    data = ctx.orig("object_tracker") if side == "orig" else ctx.gen("object_tracker")
    lo, hi = ctx.align.frame_bounds(side)
    lo, hi = int(lo or 0), int(hi or 0)
    fps = float((ctx.align.orig_fps if side == "orig" else ctx.align.gen_fps) or 0.0)
    n_tail = max(3, int(np.ceil(max(0.0, tail_s) * fps))) if fps > 0 else 3
    w, h = _frame_geometry(ctx, side)
    labels = {canonical_label(str((tr or {}).get("label") or tid))
              for tid, tr in (data.get("tracks") or {}).items()}
    want = set(focal) or {"person"}
    # §5a.2: when the evaluator froze an actor and matched it onto this candidate, THAT is the
    # object this metric is about. The salience ranking below is only the fallback for a context
    # with no frozen identity (a raw scoring run), and the agentic path refuses to score this
    # check at all when the identity is unresolved — it never silently falls back.
    pinned = ctx.param("actor_track_orig" if side == "orig" else "actor_track_gen", None)
    best: Optional[Tuple[float, str, List[Dict[str, float]], List[int]]] = None
    for tid, tr in (data.get("tracks") or {}).items():
        if pinned is not None and str(tid) != str(pinned):
            continue
        if pinned is None and canonical_label(str((tr or {}).get("label") or tid)) not in want:
            continue
        rows, frames, centres = [], [], []
        for pt in (tr or {}).get("trajectory") or []:
            if not isinstance(pt, dict) or not pt.get("visible", True) or pt.get("bbox") is None:
                continue
            f = pt.get("frame")
            if not isinstance(f, (int, float)) or not (lo <= int(f) < hi):
                continue
            d = _pose_of(pt["bbox"], w, h)
            if d is None:
                continue
            b = [float(x) for x in pt["bbox"][:4]]
            rows.append(d); frames.append(int(f)); centres.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        if len(rows) < 2:
            continue
        # the ACTOR is the big track that MOVES: a crowd scene has a dozen person tracks and the
        # largest is as often a bystander near the camera (OOPS 8714 has ten). Motion is measured
        # over the whole compared window in frame widths; the pose is read from the tail only.
        order = sorted(range(len(frames)), key=lambda i: frames[i])
        rows = [rows[i] for i in order]; frames = [frames[i] for i in order]; centres = [centres[i] for i in order]
        motion = sum(float(np.hypot(centres[i][0] - centres[i - 1][0], centres[i][1] - centres[i - 1][1]))
                     for i in range(1, len(centres))) / max(1.0, w)
        area = float(np.mean([d["area"] for d in rows])) / max(1.0, w * h)
        rank = area * (1.0 + motion)
        rows, frames = rows[-n_tail:], frames[-n_tail:]
        if best is None or rank > best[0]:
            best = (rank, str(tid), rows, frames)
    if best is None:
        return {"pose": None, "labels": labels, "window": [lo, hi], "tail_samples": n_tail,
                "actor_source": "frozen" if pinned is not None else "salience",
                "reason": (f"the frozen actor {pinned} has no usable boxes in the end window"
                           if pinned is not None else "no focal track in the window")}
    _, tid, rows, frames = best
    pose = {k: float(np.median([d[k] for d in rows])) for k in _POSE_SCALES}
    return {"pose": pose, "track": tid, "num_frames": len(rows), "frames": [min(frames), max(frames)],
            "labels": labels, "window": [lo, hi], "tail_samples": n_tail,
            "actor_source": "frozen" if pinned is not None else "salience"}


def _end_pose_agreement(ctx: VideoPairContext, P: Dict[str, Any]) -> Dict[str, Any]:
    """Does the focal actor END in the posture the original ended in? (RF, semantic level)"""
    tail_s = float(ctx.param("end_pose_tail_s", 0.2))
    o = _end_pose(ctx, "orig", P["focal"], tail_s)
    g = _end_pose(ctx, "gen", P["focal"], tail_s)
    if o["pose"] is None:
        return {"score": None, "status": "missing",
                "reason": f"no {sorted(set(P['focal']) or {'person'})} track in the original's end window",
                "orig_labels": sorted(o["labels"])[:20]}
    if g["pose"] is None:
        gate = _vocab_gate(o["labels"], g["labels"], P)
        if gate is not None:
            return gate
        return {"score": None, "status": "missing",
                "reason": f"no {sorted(set(P['focal']) or {'person'})} track in the generated end window",
                "orig_labels": sorted(o["labels"])[:20], "gen_labels": sorted(g["labels"])[:20]}
    weights = dict(ctx.param("end_pose_weights", _POSE_WEIGHTS))
    scales = dict(ctx.param("end_pose_scales", _POSE_SCALES))
    per_feature, total, wsum = {}, 0.0, 0.0
    for k, scale in scales.items():
        delta = abs(float(o["pose"][k]) - float(g["pose"][k]))
        agree = float(np.exp(-delta / max(1e-6, float(scale))))
        wk = float(weights.get(k, 0.0))
        per_feature[k] = {"orig": round(float(o["pose"][k]), 4), "gen": round(float(g["pose"][k]), 4),
                          "delta": round(delta, 4), "agreement": round(agree, 4), "weight": wk}
        total += wk * agree
        wsum += wk
    return {"score": (total / wsum) if wsum > 0 else None,
            "orig_posture": posture(o["pose"]), "gen_posture": posture(g["pose"]),
            "per_feature": per_feature, "num_objects": 1,
            "orig_track": o.get("track"), "gen_track": g.get("track"),
            "orig_end_frames": o.get("frames"), "gen_end_frames": g.get("frames"),
            "tail_s": tail_s, "orig_tail_samples": o.get("tail_samples"), "gen_tail_samples": g.get("tail_samples"),
            "focal": sorted(set(P["focal"]) or {"person"})}


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    tau_event = float(ctx.param("tau_event_s", 1.0))
    onset_tolerance = float(ctx.param("contact_onset_tolerance_s", 0.5))
    if tau_event <= 0 or onset_tolerance < 0:
        raise ValueError("Contact timing scale must be positive and tolerance nonnegative")

    # -- Scene-graph triple F1 -------------------------------------------------
    metrics["scene_graph_triple_f1"] = _graph_f1(ctx, "scene_graph_builder")
    vlm = _graph_f1(ctx, "scene_graph_builder_vlm")
    if vlm.get("score") is not None:
        metrics["scene_graph_vlm_f1"] = vlm
    metrics["scene_graph_set_f1"] = _graph_set_f1(ctx, "scene_graph_builder")
    # change-based semantic metrics (review 8): what starts, what changes, how the future ends
    _P = _semantic_params(ctx)
    metrics.update(_relation_change_metrics(ctx, _P))
    metrics["event_onset_f1"] = _event_onset_f1(ctx, _P)
    metrics["end_pose_agreement"] = _end_pose_agreement(ctx, _P)

    # -- RCC-8 per-frame agreement -----------------------------------------------
    orig_rel = ctx.orig("spatial_relation").get("frame_relations", {}) or {}
    gen_rel = ctx.gen("spatial_relation").get("frame_relations", {}) or {}
    def _norm_rel_map(rels: Dict[str, str]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for k, v in rels.items():
            if is_degenerate_pair_key(k):
                continue
            key, rel = norm_pair_rel(k, v)
            out.setdefault(key, rel)
        return out

    frame_agreements: List[float] = []
    for o, g in ctx.align.pairs:
        ro = _norm_rel_map(orig_rel.get(str(o), {}) or {})
        rg = _norm_rel_map(gen_rel.get(str(g), {}) or {})
        common = set(ro) & set(rg)
        if not common:
            continue
        frame_agreements.append(
            float(np.mean([ro[p] == rg[p] for p in common]))
        )
    metrics["rcc8_frame_agreement"] = {
        "score": safe_mean(frame_agreements),
        "num_aligned_frames": len(frame_agreements),
    }

    # -- Event order (relation-transition sequences) ---------------------------
    # For each object pair present on both sides, run-length compress its
    # RCC-8 relation sequence over the aligned window and compare orders
    # via LCS similarity: same transitions in the same order score high
    # even when their exact timing differs (timing is contact_event_score's
    # job).
    order_scores: List[float] = []
    if orig_rel and gen_rel and ctx.align.pairs:
        o_seqs: Dict[str, List[str]] = {}
        g_seqs: Dict[str, List[str]] = {}
        for o, g in ctx.align.pairs:
            for pair_key, rel in _norm_rel_map(orig_rel.get(str(o), {}) or {}).items():
                o_seqs.setdefault(pair_key, []).append(rel)
            for pair_key, rel in _norm_rel_map(gen_rel.get(str(g), {}) or {}).items():
                g_seqs.setdefault(pair_key, []).append(rel)
        for pair_key in set(o_seqs) & set(g_seqs):
            order_scores.append(
                _lcs_ratio(_rle(o_seqs[pair_key]), _rle(g_seqs[pair_key]))
            )
    metrics["event_order_score"] = {
        "score": safe_mean(order_scores),
        "num_pairs": len(order_scores),
    }

    # -- Contact events -----------------------------------------------------------
    orig_contacts = ctx.orig("contact_detector")
    gen_contacts = ctx.gen("contact_detector")
    if any("contact_events" not in data or data.get("error")
           for data in (orig_contacts, gen_contacts)):
        for name in ("contact_event_score", "contact_precision", "contact_f1",
                     "contact_duration_iou", "event_set_recall"):
            metrics[name] = {"score": None, "status": "missing",
                             "reason": "contact extraction missing or failed"}
        return metrics
    orig_events = orig_contacts["contact_events"] or []
    gen_events = gen_contacts["contact_events"] or []

    # Both sides restricted to the compared window (post-PNR original /
    # post-context generated in future_only mode; everything in
    # full_video mode), onsets in seconds after the PNR on each clock.
    # Both sides use the EFFECTIVE compared window (an explicit scored window, a
    # global skip, or the mode default) — never the PNR alone on the generated
    # side, which let earlier generated contacts leak into a later window.
    ocs = ctx.align.orig_compare_start
    gcs = ctx.align.window_start_gen
    _, oce = ctx.align.frame_bounds("orig")
    _, gce = ctx.align.frame_bounds("gen")
    if oce <= ocs or gce <= gcs:
        for name in ("contact_event_score", "contact_precision", "contact_f1",
                     "contact_duration_iou", "event_set_recall"):
            metrics[name] = {"score": None, "status": "missing",
                             "reason": "empty common comparison window"}
        return metrics

    def _event_pair(ev) -> Tuple[str, ...]:
        """Sorted bare-label pair, or () for degenerate self-pairs
        (two distinct instances collapsing onto one label)."""
        raw = ev.get("pair", ["", ""])
        labels = [norm_label(p) for p in raw]
        if len(labels) == 2 and labels[0] == labels[1]:
            return ()
        return tuple(sorted(labels))

    orig_post: List[Tuple[Tuple[str, ...], float, float]] = []
    for ev in orig_events:
        if ev.get("end_frame", 0) < ocs or ev.get("start_frame", 0) >= oce:
            continue
        pair = _event_pair(ev)
        if not pair:
            continue
        onset = ctx.align.orig_time_s(max(ev.get("start_frame", 0), ocs))
        end = ctx.align.orig_time_s(min(ev.get("end_frame", 0), oce - 1))
        orig_post.append((pair, onset, end))
    gen_evs: List[Tuple[Tuple[str, ...], float, float]] = []
    for ev in gen_events:
        if ev.get("end_frame", 0) < gcs or ev.get("start_frame", 0) >= gce:
            continue
        pair = _event_pair(ev)
        if not pair:
            continue
        onset = ctx.align.gen_time_s(max(ev.get("start_frame", 0), gcs))
        end = ctx.align.gen_time_s(min(ev.get("end_frame", 0), gce - 1))
        gen_evs.append((pair, onset, end))

    # -- Tempo-free event-set recall (agentic §5.6.1, level S) ------------------
    # Which of the original's contact PAIRS occur anywhere in the generated
    # future, regardless of when and in what order. A missing contact is a
    # measurable outcome; a late one is not a miss here.
    o_pairs = {p for p, _, _ in orig_post}
    g_pairs = {p for p, _, _ in gen_evs}
    if o_pairs:
        metrics["event_set_recall"] = {
            "score": len(o_pairs & g_pairs) / len(o_pairs),
            "num_orig_events": len(orig_post),
            "num_orig_pairs": len(o_pairs), "num_gen_pairs": len(g_pairs),
            "missing_pairs": sorted("__".join(p) for p in o_pairs - g_pairs),
            "extra_pairs": sorted("__".join(p) for p in g_pairs - o_pairs),
        }
    else:
        metrics["event_set_recall"] = {"score": None, "status": "not_applicable",
                                       "reason": "no post-PNR contact events in original"}

    if not orig_post:
        metrics["contact_event_score"] = {
            "score": None,
            "status": "not_applicable",
            "reason": "no post-PNR contact events in original",
            "gen_events": len(gen_evs),
        }
        # Every generated contact is unmatched when the original has none.
        metrics["contact_precision"] = {
            "score": 0.0 if gen_evs else None,
            "status": "ok" if gen_evs else "not_applicable",
            "num_gen_events": len(gen_evs),
        }
        metrics["contact_f1"] = {"score": 0.0 if gen_evs else None,
                                  "status": "ok" if gen_evs else "not_applicable"}
        metrics["contact_duration_iou"] = {"score": None, "status": "not_applicable"}
        return metrics

    # Detector floods are invalid evidence, not a truncated scored sample.
    contact_flood = (
        len(orig_post) > _MAX_CONTACT_EVENTS
        or len(gen_evs) > _MAX_CONTACT_EVENTS
    )
    if contact_flood:
        for name in ("contact_event_score", "contact_precision", "contact_f1",
                     "contact_duration_iou"):
            metrics[name] = {"score": None, "status": "missing",
                             "reason": "contact detector flood; score invalidated"}
        return metrics

    # Bucket generated events by object pair so each original event only
    # scans same-pair candidates (a match requires gpair == pair).
    gen_by_pair: Dict[Tuple[str, ...], List[Tuple[float, float, int]]] = defaultdict(list)
    for j, (gpair, gonset, gend) in enumerate(gen_evs):
        gen_by_pair[gpair].append((gonset, gend, j))

    # A detector event can be a single frame (end == onset); a raw
    # interval IoU between two such events is 0 unless the timestamps
    # coincide exactly, degenerating the metric to a constant 0. Widen
    # every event to at least one frame period on its own clock so
    # same-frame matches score ~1 and near misses score partially.
    orig_period = 1.0 / max(ctx.align.orig_fps or 0.0, 1e-6)
    gen_period = 1.0 / max(ctx.align.gen_fps or 0.0, 1e-6)

    matched_scores: List[float] = []
    duration_ious: List[float] = []
    used: Set[int] = set()
    # Chronological matching maximises cardinality for a fixed onset
    # tolerance within each object pair. Never consume an out-of-window event.
    for pair in gen_by_pair:
        gen_by_pair[pair].sort()
    for pair, onset, end in sorted(orig_post, key=lambda e: e[1]):
        best_j, best_dt, best_gonset, best_gend = None, None, None, None
        for gonset, gend, j in gen_by_pair.get(pair, ()):
            if j in used:
                continue
            dt = abs(gonset - onset)
            if dt <= onset_tolerance + 1e-9:
                best_j, best_dt, best_gonset, best_gend = j, dt, gonset, gend
                break
        if best_j is not None:
            used.add(best_j)
            matched_scores.append(float(np.exp(-best_dt / tau_event)))
            end_eff = max(end, onset) + orig_period
            gend_eff = max(best_gend, best_gonset) + gen_period
            inter = max(0.0, min(end_eff, gend_eff) - max(onset, best_gonset))
            union = max(end_eff, gend_eff) - min(onset, best_gonset)
            if union > 1e-9:
                duration_ious.append(inter / union)

    recall = len(matched_scores) / len(orig_post)
    precision = len(matched_scores) / len(gen_evs) if gen_evs else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )
    timing = safe_mean(matched_scores)
    metrics["contact_event_score"] = {
        "score": recall * (timing if timing is not None else 0.0),
        "event_recall": round(recall, 4),
        "onset_timing_score": timing,
        "num_orig_events": len(orig_post),
        "num_gen_events": len(gen_evs),
        "num_matched": len(matched_scores),
        "contact_flood_capped": contact_flood,
        "onset_tolerance_s": onset_tolerance,
    }
    metrics["contact_precision"] = {
        "score": round(precision, 4),
        "num_gen_events": len(gen_evs),
        "num_matched": len(matched_scores),
    }
    metrics["contact_f1"] = {"score": round(f1, 4)}
    metrics["contact_duration_iou"] = {
        "score": sum(duration_ious) / (0.5 * (len(orig_post) + len(gen_evs))),
        "matched_mean_iou": safe_mean(duration_ious),
        "num_matched": len(duration_ious),
    }
    return metrics
