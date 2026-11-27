"""
Construct-separated scores with intervals (§5.3).

Per check: one contribution (``obs``) and at most one uncertainty term
(``unr`` / ``una``), each carrying the check's own effective weight
``W_p · v_i``. Groups and phenomena are roll-ups by summation — no member's
mass is discarded and no average re-weights members. The denominator is
the PLANNED mass fixed at the freeze; unresolved and unavailable mass
widen the interval, they never move weight onto surviving checks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from evaluation.agentic.schema import (
    CONSTRUCTS, LEVELS, RF, ST_NOT_COMPARABLE, ST_OBSERVED, ST_UNAVAILABLE, ST_UNRESOLVED,
    CheckResult, ConstructScore, FrozenAgenda,
)

EPS = 1e-12


def check_terms(frozen: FrozenAgenda, results: Dict[str, CheckResult],
                promotions: Optional[Dict[str, str]] = None,
                verdict: Optional[str] = None, gate_calibrated: bool = True) -> Dict[str, Dict[str, Any]]:
    """Per scored check: W, v, status, obs / unr / una / nc terms (§5.3, §5.6.4).

    ``promotions`` (§5.8, the ++ variant) maps a primary check id to the fallback whose result
    scores the primary's mass; idle fallbacks carry no mass and no term. ``verdict`` re-applies the
    semantic gate for the variant: a gating verdict forfeits every RF detail check, any other
    verdict clears the ``semantic_undecided`` flag.
    """
    terms: Dict[str, Dict[str, Any]] = {}
    agenda = frozen.agenda
    promotions = dict(promotions or {})
    promoted = set(promotions.values())
    gates = bool(verdict == "different_outcome" and gate_calibrated)
    for c in frozen.scored_checks():
        if c.is_fallback and c.id not in promoted:
            continue                                      # idle fallback: no mass, no term
        p = agenda.phenomenon_by_id(c.phenomenon)
        W = float(p.effective_weight or 0.0) if p else 0.0
        v = float(c.weight_in_phenomenon)
        mass = W * v
        r = results.get(c.id)
        source = c.id
        if c.id in promotions:                            # the primary's mass, the fallback's result
            source = promotions[c.id]
            r = results.get(source)
        elif c.is_fallback:
            continue                                      # promoted: scored under its primary's id
        status = r.status if r is not None else ST_UNAVAILABLE
        score = r.score if r is not None else None
        if verdict is not None and c.gated_by_semantics:
            if gates:
                status, score = ST_NOT_COMPARABLE, None
            elif status == ST_NOT_COMPARABLE:
                status, score = ST_UNAVAILABLE, None      # forfeited in the base run, never executed
        obs = unr = una = nc = 0.0
        if status == ST_OBSERVED and score is not None:
            obs = mass * float(score)
        elif status == ST_NOT_COMPARABLE:
            nc = mass                                     # forfeited: 0 in both bounds, covered
        elif status == ST_UNRESOLVED or (status == ST_OBSERVED and score is None):
            unr = mass
            status = ST_UNRESOLVED
        else:
            una = mass
            status = ST_UNAVAILABLE if status != "not_applicable" else status
        terms[c.id] = {
            "source": source,
            "check_id": c.id, "phenomenon": c.phenomenon, "construct": c.construct,
            "level": c.level,
            "group": c.dependency_group, "W": W, "v": v, "mass": mass, "status": status,
            "score": score, "obs": obs, "unr": unr, "una": una, "nc": nc,
            "reason": r.reason if r is not None else "no_result",
            "provisional": bool(r.provisional) if r is not None else False,
            "warped": bool(r.warped) if r is not None else False,
            "semantic_undecided": (bool(r.semantic_undecided) if r is not None else False)
            if verdict is None else bool(c.gated_by_semantics and verdict == "undecidable"),
        }
    return terms


def _interval(S: float, U: float, V: float, planned: float) -> Dict[str, Optional[float]]:
    """Not-comparable mass is absent on purpose: it counts as 0 in both bounds and is covered (§5.6.4)."""
    if planned <= EPS:
        return {"lower": None, "upper": None, "coverage": None}
    return {
        "lower": max(0.0, min(1.0, S / planned)),
        "upper": max(0.0, min(1.0, (S + U + V) / planned)),
        "coverage": max(0.0, min(1.0, (planned - U - V) / planned)),
    }


def score_construct(frozen: FrozenAgenda, results: Dict[str, CheckResult], construct: str,
                    terms: Optional[Dict[str, Dict[str, Any]]] = None) -> ConstructScore:
    terms = terms if terms is not None else check_terms(frozen, results)
    m = frozen.masses.get(construct)
    cs = ConstructScore(construct=construct)
    if m is None or m.absent:
        cs.absent = True
        return cs
    cs.planned = float(m.planned)
    cs.not_applicable_mass = float(m.not_applicable)
    cs.unmeasurable_mass = float(m.unmeasurable)
    cs.essential_unmeasurable = bool(m.essential_unmeasurable)
    cs.provisional = bool(m.provisional)
    cs.floors_missing = bool(m.floors_missing)
    for t in terms.values():
        if t["construct"] != construct:
            continue
        cs.S += t["obs"]
        cs.U += t["unr"]
        cs.V += t["una"]
        cs.N += t["nc"]
    cs.unresolved_mass, cs.unavailable_mass, cs.not_comparable_mass = cs.U, cs.V, cs.N
    if cs.planned <= EPS:
        cs.absent = True                          # no scored phenomenon at all in this construct
        return cs
    iv = _interval(cs.S, cs.U, cs.V, cs.planned)
    cs.lower, cs.upper, cs.coverage = iv["lower"], iv["upper"], iv["coverage"]
    if cs.coverage is not None and cs.coverage <= EPS:
        cs.no_evidence = True
        cs.lower, cs.upper = 0.0, 1.0
    if construct == RF:
        cs.levels = level_rollup(terms, construct)
    # essential phenomena with no observed check block a clean pass
    for p in frozen.agenda.phenomena_of(construct):
        if not p.essential:
            continue
        ids = {c.id for c in frozen.agenda.checks_of(p.id)}
        observed = any(t["status"] == ST_OBSERVED for cid, t in terms.items() if cid in ids)
        if not observed:
            cs.pass_blocked = True
    if cs.essential_unmeasurable:
        cs.pass_blocked = True
    return cs


def score_all(frozen: FrozenAgenda, results: Dict[str, CheckResult],
              promotions: Optional[Dict[str, str]] = None, verdict: Optional[str] = None,
              gate_calibrated: bool = True) -> Dict[str, ConstructScore]:
    terms = check_terms(frozen, results, promotions, verdict, gate_calibrated)
    return {c: score_construct(frozen, results, c, terms) for c in CONSTRUCTS}


def _rollup(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    S = sum(t["obs"] for t in items)
    U = sum(t["unr"] for t in items)
    V = sum(t["una"] for t in items)
    N = sum(t.get("nc", 0.0) for t in items)
    mass = sum(t["mass"] for t in items)
    iv = _interval(S, U, V, mass)
    statuses = [t["status"] for t in items]
    if all(s == ST_OBSERVED for s in statuses):
        status = "observed"
    elif any(s == ST_OBSERVED for s in statuses):
        status = "partially_observed"
    elif statuses and all(s == ST_NOT_COMPARABLE for s in statuses):
        status = "not_comparable"
    elif any(s == ST_UNRESOLVED for s in statuses):
        status = "unresolved"
    else:
        status = "unavailable"
    return {"mass": mass, "S": S, "U": U, "V": V, "N": N, "status": status, "checks": [t["check_id"] for t in items],
            "reasons": {t["check_id"]: t["reason"] for t in items if t["status"] != ST_OBSERVED}, **iv}


def level_rollup(terms: Dict[str, Dict[str, Any]], construct: str = RF) -> Dict[str, Dict[str, Any]]:
    """Per-level (semantic / dynamics / appearance) roll-up of one construct (§5.6.7)."""
    out: Dict[str, Dict[str, Any]] = {}
    for level in LEVELS:
        items = [t for t in terms.values() if t["construct"] == construct and t.get("level") == level]
        if not items:
            out[level] = {"mass": 0.0, "status": "not_planned", "checks": []}
            continue
        entry = _rollup(items)
        entry["warped"] = any(t.get("warped") for t in items)
        entry["semantic_undecided"] = any(t.get("semantic_undecided") for t in items)
        out[level] = entry
    return out


def group_rollup(terms: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for t in terms.values():
        groups.setdefault(f"{t['phenomenon']}/{t['group']}", []).append(t)
    return {k: _rollup(v) for k, v in groups.items()}


def phenomenon_rollup(frozen: FrozenAgenda, terms: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in frozen.agenda.phenomena:
        items = [t for t in terms.values() if t["phenomenon"] == p.id]
        entry = _rollup(items) if items else {"mass": 0.0, "status": "not_scored", "checks": []}
        entry.update({"type": p.type, "construct": p.construct, "essential": p.essential,
                      "fixed": p.fixed, "effective_weight": p.effective_weight})
        if entry.get("status") == "observed" and entry.get("lower") is not None:
            entry["verdict"] = "pass" if entry["lower"] >= 0.66 else ("partial" if entry["lower"] >= 0.33 else "observed_failure")
        out[p.id] = entry
    return out
