"""Segment-level pooled metrics (R@K / P@K / F1@K) for textual anticipation.

Pools each segment's predicted items across rollout frames, dedupes them to
unique items in first-appearance (generation) order — the ranking, since
predictions carry no confidences — truncates to a budget K, and soft-matches
against the segment's pooled unique GT set with the same v2.2 semantics as the
per-frame scorer (Hungarian assignment, similarity threshold, per-field gate).

Channels
    trip   scene-graph edges as label-resolved (s, p, o) triplets
    node   scene-graph node labels
    intr   interaction slot tuples (verb, objects, destination, states)
    delta  edge_deltas as (change, s, p, o); the change op must match exactly

The delta channel at small K ("Transition-Anticipation F1@K") is the metric
family where the Re* pipeline ladder (ReZS < ReCasc < ReAgt) holds robustly;
node/triplet ladders are closed off by the methods' precision/recall geometry.
Study, rationale and caveats: setup/RESTAR_LADDER_METRICS.md.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .textual_scoring import (
    INTERACTION_SLOT_WEIGHTS, TextSimilarity, _norm, delta_sim,
    edge_delta_tuple, edge_triplet, interaction_tuple_sim, node_id_map,
    node_label, soft_set_f1, triplet_sim,
)

CHANNELS = ("intr", "node", "trip", "delta")


def _slot_key(item: Dict[str, Any]) -> Tuple[str, ...]:
    """Hashable dedup/memo key for an interaction tuple (normalized slots)."""
    return tuple(_norm(item.get(s)) for s in INTERACTION_SLOT_WEIGHTS)


def segment_items(pred: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Pool per-frame items across the rollout; dedupe keeping generation order.

    Returns ``{"trip": [(s,p,o)...], "node": [label...], "intr": [dict...],
    "delta": [(change,s,p,o)...]}``.  Order within each list is the order of
    first appearance — the ranking used for @K truncation.
    """
    out: Dict[str, List[Any]] = {ch: [] for ch in CHANNELS}
    seen: Dict[str, set] = {ch: set() for ch in CHANNELS}

    sg = pred.get("scene_graph_anticipation") or {}
    for fm in sg.get("frames") or []:
        if not isinstance(fm, dict):
            continue
        idm = node_id_map(fm)
        for n in fm.get("nodes") or []:
            lab = node_label(n)
            key = _norm(lab)
            if key and key not in seen["node"]:
                seen["node"].add(key)
                out["node"].append(lab)
        for e in fm.get("edges") or []:
            t = edge_triplet(e, idm)
            if not any(t):
                continue
            key = tuple(_norm(x) for x in t)
            if key not in seen["trip"]:
                seen["trip"].add(key)
                out["trip"].append(t)
        for d in fm.get("edge_deltas") or []:
            t = edge_delta_tuple(d, idm)
            if not any(t):
                continue
            key = tuple(_norm(x) for x in t)
            if key not in seen["delta"]:
                seen["delta"].add(key)
                out["delta"].append(t)

    ia = pred.get("interaction_anticipation") or {}
    for fm in ia.get("frames") or []:
        if not isinstance(fm, dict):
            continue
        for it in fm.get("interactions") or []:
            if not isinstance(it, dict):
                continue
            key = _slot_key(it)
            if any(key) and key not in seen["intr"]:
                seen["intr"].add(key)
                out["intr"].append(it)
    return out


def channel_sims(ts: TextSimilarity, gate: float = 0.0,
                 memo: Optional[dict] = None) -> Dict[str, Callable]:
    """Per-channel pair-similarity functions, memoized on normalized keys.

    Pass a shared ``memo`` dict to reuse across segments (clear it per model
    to bound memory).
    """
    memo = {} if memo is None else memo

    def wrap(kind: str, keyfn: Callable, fn: Callable) -> Callable:
        def sim(a: Any, b: Any) -> float:
            k = (kind, keyfn(a), keyfn(b))
            v = memo.get(k)
            if v is None:
                v = fn(a, b)
                memo[k] = v
            return v
        return sim

    trip_key = lambda t: tuple(_norm(x) for x in t)  # noqa: E731
    return {
        "node": wrap("n", _norm, lambda a, b: ts.sim(a, b)),
        "trip": wrap("t", trip_key, lambda a, b: triplet_sim(a, b, ts, gate)),
        "delta": wrap("d", trip_key, lambda a, b: delta_sim(a, b, ts, gate)),
        "intr": wrap("i", _slot_key,
                     lambda a, b: interaction_tuple_sim(a, b, ts, gate)),
    }


def metrics_at(pred_items: Sequence[Any], gt_items: Sequence[Any],
               sim_fn: Callable, threshold: float,
               ks: Sequence[int]) -> Dict[int, Optional[Dict[str, float]]]:
    """``{K: {"recall","precision","f1"}}`` of top-K unique predictions.

    ``None`` when the GT set is empty (uninformative — mirrors the sparse
    handling of the per-frame scorer).  An empty prediction list against a
    non-empty GT set scores 0.0 on all three (a genuine miss, e.g. zero-shot
    never emitting edge_deltas).
    """
    if not gt_items:
        return {k: None for k in ks}
    out: Dict[int, Optional[Dict[str, float]]] = {}
    for k in ks:
        top = list(pred_items[:k])
        if not top:
            out[k] = {"recall": 0.0, "precision": 0.0, "f1": 0.0}
            continue
        res = soft_set_f1(top, gt_items, sim_fn, threshold)
        out[k] = {"recall": res["recall"], "precision": res["precision"],
                  "f1": res["f1"]}
    return out
