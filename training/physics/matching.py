"""Temporal matching — ONE module for the reward and for the metrics (§5.3, §6.1).

If the reward matched events one way and the evaluation another, a reward gain would not be an
evaluation gain and neither number would mean anything.  So both call :func:`match`.

The rules it implements, and the failure each one exists to prevent:

* **the witness is a point, the boundary is an interval** — ``W = exp(-d²/2τ²)``, zero beyond
  ``2τ``, and IoU is scored separately.  Mixing them lets a model earn localisation credit by
  predicting one span across the whole clip.
* **a predicted span earns no witness credit by containment** (``containment_credit: false``).
  The witness ``t`` is what is scored; a wide span buys nothing.
* **compatibility before cost** — an event is only ever matched to a gold event of the same or a
  precedence-adjacent category AND a compatible entity.  Without the entity gate, a model that
  names the right time on the wrong object is a true positive.
* **identity is not class** — ``entity_id`` matching is *grounded* and is reported in its own
  column; falling back to ``canonical_label`` is *class level* and is flagged, because it
  collapses two cups into one (§1.4, §9.9).
* **one-to-one** — Hungarian assignment, so one prediction cannot cover three gold events and
  three predictions cannot each claim the same one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from training.physics.contracts import Event, load_contract

STRICT, ADJACENT, AGNOSTIC = "strict", "adjacent", "agnostic"
GROUNDED, CLASS_LEVEL = "grounded", "class_level"

_NO_MATCH = 1e6


# =================================================================================================
# Scores
# =================================================================================================

def gold_distance(t_pred: float, gold: Event, duration_s: Optional[float] = None) -> float:
    """Distance from a predicted witness to a gold event.

    An *instant* gold is a point; a *ranged* gold is zero inside the range and the distance to
    the nearest edge outside it; a *whole-clip* gold ("throughout", 2,484 annotations) is the
    whole clip, which is what the annotator claimed.
    """
    if gold.whole_clip:
        if duration_s is None:
            return 0.0
        return 0.0 if 0.0 <= t_pred <= duration_s else min(abs(t_pred), abs(t_pred - duration_s))
    if gold.span is not None:
        s, e = gold.span
        if s <= t_pred <= e:
            return 0.0
        return s - t_pred if t_pred < s else t_pred - e
    if gold.t is not None:
        return abs(t_pred - gold.t)
    return _NO_MATCH


def witness_score(t_pred: float, gold: Event, *, tau: float, cutoff_taus: float = 2.0,
                  duration_s: Optional[float] = None) -> Tuple[float, float]:
    """``(W, d)`` with ``W = exp(-d²/2τ²)``, hard zero beyond ``cutoff_taus · τ`` (§5.3)."""
    d = gold_distance(t_pred, gold, duration_s)
    if d >= _NO_MATCH or d > cutoff_taus * tau:
        return 0.0, d
    return math.exp(-(d * d) / (2.0 * tau * tau)), d


def boundary_score(pred: Event, gold: Event, *, iou_floor: float = 0.1) -> Optional[float]:
    """IoU when BOTH sides carry a span; ``None`` when the pair is not span-to-span, so the
    caller can leave the term out instead of scoring a zero it did not earn."""
    if pred.span is None or gold.span is None:
        return None
    a0, a1 = pred.span
    b0, b1 = gold.span
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    if union <= 0:
        return 0.0
    iou = inter / union
    return 0.0 if iou < iou_floor else iou


# =================================================================================================
# Compatibility
# =================================================================================================

def _adjacency(contract: Dict[str, Any]) -> set:
    return {tuple(sorted(p)) for p in (contract.get("category_adjacency") or [])}


def categories_adjacent(a: str, b: str, contract: Optional[Dict[str, Any]] = None) -> bool:
    c = contract or load_contract()
    return tuple(sorted((a, b))) in _adjacency(c)


def _canonical(label: str) -> str:
    """``scoring.common.canonical_label`` — class level ONLY (§1.4)."""
    try:
        from evaluation.scoring.common import canonical_label  # noqa: PLC0415
        return canonical_label(label or "")
    except Exception:                                           # pragma: no cover - fallback
        return (label or "").strip().lower().replace("_", " ")


def entity_compatible(pred: Event, gold: Event, *,
                      n_gold_instances: int = 1,
                      null_instance_cost: float = 0.5) -> Tuple[bool, float, str]:
    """``(compatible, extra_cost, grounding)``.

    ``grounding`` is ``grounded`` when both sides carry an adjudicated ``entity_id`` — only
    audited rows do — and ``class_level`` otherwise.  A class-level match is a weaker claim and
    every metric reports the two columns separately (§6.1).
    """
    pe, ge = pred.entity, gold.entity
    if ge.entity_id and pe.entity_id:
        return (pe.entity_id == ge.entity_id), 0.0, GROUNDED
    if ge.entity_id and (pe.instance or pe.cls):
        # The prediction has no id (the model never sees ids); match on the adjudicated aliases.
        text = ("%s %s" % (pe.cls, pe.instance or "")).strip().lower()
        alias_hit = any(a.strip().lower() in text for a in ge.aliases if a.strip())
        if alias_hit:
            return True, 0.0, GROUNDED
    if _canonical(pe.cls) != _canonical(ge.cls):
        return False, 0.0, CLASS_LEVEL
    cost = 0.0
    if not (pe.instance or "").strip() and n_gold_instances >= 2:
        cost += null_instance_cost      # naming no instance among several is a weaker claim
    return True, cost, CLASS_LEVEL


def compatible(pred: Event, gold: Event, *, contract: Optional[Dict[str, Any]] = None,
               n_gold_instances: int = 1,
               mode: str = STRICT) -> Tuple[bool, float, str]:
    """Category *and* entity compatibility (§5.3).  ``mode`` only loosens the category test."""
    c = contract or load_contract()
    if mode != AGNOSTIC:
        if pred.category != gold.category and not categories_adjacent(pred.category,
                                                                      gold.category, c):
            return False, 0.0, CLASS_LEVEL
    null_cost = float(((c.get("matching") or {}).get("null_instance_cost")) or 0.5)
    return entity_compatible(pred, gold, n_gold_instances=n_gold_instances,
                             null_instance_cost=null_cost)


# =================================================================================================
# Assignment
# =================================================================================================

@dataclass
class Pair:
    pred: int
    gold: int
    W: float
    d: float
    iou: Optional[float]
    grounding: str
    category_exact: bool
    category_adjacent: bool


@dataclass
class Assignment:
    pairs: List[Pair] = field(default_factory=list)
    unmatched_pred: List[int] = field(default_factory=list)
    unmatched_gold: List[int] = field(default_factory=list)
    tau: float = 0.5
    mode: str = STRICT

    # -- views used by the reward and the metrics ------------------------------------------
    def by_gold(self) -> Dict[int, Pair]:
        return {p.gold: p for p in self.pairs}

    def by_pred(self) -> Dict[int, Pair]:
        return {p.pred: p for p in self.pairs}

    def true_positives(self, mode: Optional[str] = None) -> List[Pair]:
        """Assigned, ``d <= τ``, and the category rule of the mode (§5.3).  ``strict`` needs an
        exact category; ``adjacent`` accepts a precedence-adjacent one; ``agnostic`` ignores it."""
        m = mode or self.mode
        out = []
        for p in self.pairs:
            if p.d > self.tau:
                continue
            if m == STRICT and not p.category_exact:
                continue
            if m == ADJACENT and not (p.category_exact or p.category_adjacent):
                continue
            out.append(p)
        return out


def match(preds: Sequence[Event], golds: Sequence[Event], *, tau: Optional[float] = None,
          duration_s: Optional[float] = None, contract: Optional[Dict[str, Any]] = None,
          mode: str = STRICT) -> Assignment:
    """One-to-one assignment of predictions to gold events, Hungarian on ``1 - W`` over pairs
    with ``W > 0`` and compatible category and entity (§5.3)."""
    c = contract or load_contract()
    mcfg = c.get("matching") or {}
    tau = float(tau if tau is not None else (mcfg.get("tau_s") or 0.5))
    cutoff = float(mcfg.get("witness_cutoff_taus") or 2.0)
    iou_floor = float(mcfg.get("iou_floor") or 0.1)
    n_gold_instances = len({(g.entity.entity_id or "%s|%s" % (g.entity.cls, g.entity.instance))
                            for g in golds})

    n, m = len(preds), len(golds)
    if n == 0 or m == 0:
        return Assignment([], list(range(n)), list(range(m)), tau, mode)

    cost = [[_NO_MATCH] * m for _ in range(n)]
    meta: Dict[Tuple[int, int], Pair] = {}
    for i, p in enumerate(preds):
        t_pred = p.t if p.t is not None else p.anchor
        if t_pred is None:
            continue
        for j, g in enumerate(golds):
            ok, extra, grounding = compatible(p, g, contract=c,
                                              n_gold_instances=n_gold_instances, mode=mode)
            if not ok:
                continue
            W, d = witness_score(t_pred, g, tau=tau, cutoff_taus=cutoff, duration_s=duration_s)
            if W <= 0.0:
                continue
            cost[i][j] = (1.0 - W) + extra
            meta[(i, j)] = Pair(pred=i, gold=j, W=W, d=d,
                                iou=boundary_score(p, g, iou_floor=iou_floor),
                                grounding=grounding,
                                category_exact=(p.category == g.category),
                                category_adjacent=categories_adjacent(p.category, g.category, c))

    rows, cols = _assign(cost)
    pairs = [meta[(i, j)] for i, j in zip(rows, cols) if (i, j) in meta]
    taken_p = {p.pred for p in pairs}
    taken_g = {p.gold for p in pairs}
    return Assignment(pairs=pairs,
                      unmatched_pred=[i for i in range(n) if i not in taken_p],
                      unmatched_gold=[j for j in range(m) if j not in taken_g],
                      tau=tau, mode=mode)


def _assign(cost: List[List[float]]) -> Tuple[List[int], List[int]]:
    """Hungarian when scipy is there, a deterministic greedy fallback when it is not.  The
    fallback is only ever a tie-break difference on tiny matrices; it is never silent — the
    reward suite covers both paths."""
    try:
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415
        import numpy as np                                # noqa: PLC0415
        rows, cols = linear_sum_assignment(np.asarray(cost, dtype=float))
        keep = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[int(r)][int(c)] < _NO_MATCH]
        return [r for r, _ in keep], [c for _, c in keep]
    except Exception:                                      # pragma: no cover - environment
        order = sorted(((cost[i][j], i, j) for i in range(len(cost))
                        for j in range(len(cost[0])) if cost[i][j] < _NO_MATCH))
        used_r, used_c, rr, cc = set(), set(), [], []
        for _, i, j in order:
            if i in used_r or j in used_c:
                continue
            used_r.add(i)
            used_c.add(j)
            rr.append(i)
            cc.append(j)
        return rr, cc


# =================================================================================================
# Metrics (§6.1)
# =================================================================================================

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": self.precision,
                "recall": self.recall, "f1": self.f1}


def counts(assignment: Assignment, n_pred: int, n_gold: int, *, mode: Optional[str] = None,
           exhaustive: bool = True) -> Counts:
    """Event counts under one mode.

    ``exhaustive=False`` is the **partial-annotation rule** (§2.1, §5.2): a Physion row lists one
    item, which is not a claim that the others are absent, so unmatched predictions are NOT false
    positives there.  Precision is only ever computed on audited rows.
    """
    tp = len(assignment.true_positives(mode))
    fn = max(0, n_gold - tp)
    fp = max(0, n_pred - tp) if exhaustive else 0
    return Counts(tp=tp, fp=fp, fn=fn)


def recall_at_tau(assignment: Assignment, n_gold: int, *, mode: Optional[str] = None) -> float:
    if n_gold == 0:
        return float("nan")
    return len(assignment.true_positives(mode)) / n_gold


def boundary_stats(assignment: Assignment, *, hit_s: float = 0.5) -> Dict[str, float]:
    """Mean IoU over span-to-span matched pairs and hit@``hit_s`` on their endpoints."""
    ious = [p.iou for p in assignment.pairs if p.iou is not None]
    hits = [1.0 if (p.iou is not None and p.d <= hit_s) else 0.0 for p in assignment.pairs
            if p.iou is not None]
    return {"n": len(ious),
            "iou": (sum(ious) / len(ious)) if ious else float("nan"),
            "hit": (sum(hits) / len(hits)) if hits else float("nan")}


def fp_per_minute(n_false_positives: int, duration_s: float) -> float:
    return (n_false_positives * 60.0 / duration_s) if duration_s > 0 else float("nan")


def fp_score(fp_min: float, *, cap: float = 2.0) -> float:
    """§6.1: ``max(0, 1 - FP/min / 2)`` — a bounded, monotone term for the selection score."""
    if fp_min != fp_min:                       # NaN
        return float("nan")
    return max(0.0, 1.0 - fp_min / cap)


def category_confusion(assignment: Assignment, preds: Sequence[Event],
                       golds: Sequence[Event]) -> Dict[Tuple[str, str], int]:
    """Gold category -> predicted category over AGNOSTIC-matched pairs (§6.1): the confusion a
    category-gated matcher can never show you."""
    out: Dict[Tuple[str, str], int] = {}
    for p in assignment.pairs:
        key = (golds[p.gold].category, preds[p.pred].category)
        out[key] = out.get(key, 0) + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Severity correlation (§6.1).  Plain ranks with ties averaged; no scipy dependency."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return float("nan")
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


__all__ = [
    "ADJACENT", "AGNOSTIC", "CLASS_LEVEL", "GROUNDED", "STRICT",
    "Assignment", "Counts", "Pair",
    "boundary_score", "boundary_stats", "categories_adjacent", "category_confusion",
    "compatible", "counts", "entity_compatible", "fp_per_minute", "fp_score", "gold_distance",
    "match", "recall_at_tau", "spearman", "witness_score",
]
