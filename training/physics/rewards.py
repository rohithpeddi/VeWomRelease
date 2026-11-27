"""The reward (``setup/MLLM_FT_PHYSICS.md`` §5.2), and nothing else.

    every R_k in [-1, 1];  P_len = min(0.25, 1e-3 * max(0, think_tokens - 128))
    valid:   R = sum_{k in V} w_k R_k / sum_{k in V} w_k - P_len   in [-1.25, 1]
    invalid: R = -2

Four properties are load-bearing, and the adversarial suite
(``evaluation/tests/test_physics_rewards.py``) exists to keep them true:

1. **invalid is strictly below every valid answer.**  -2 < -1.25.  Emitting nothing parseable
   can never be the best move.
2. **only the terms the row supervises are averaged.**  ``V`` is the intersection of the
   schema's term list (§1.2) and the terms the row's gold can actually carry.  A term that is
   not in ``V`` is absent, not zero — averaging in a zero would let a model buy a term it was
   never asked for.
3. **unmatched predictions are free on partial rows.**  A Physion annotation lists one item; the
   others are unannotated, not absent.  ``prec`` and the false-positive half of ``count`` exist
   only on exhaustive rows (§2.1, §5.2).
4. **the explanation is scored for STRUCTURE only.**  Whether the physics is right is a human
   judgement (§6.2).  A learned correctness judge inside the reward would be gamed, so it is
   not here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from training.physics import matching as M
from training.physics.contracts import (Event, Parsed, load_contract, parse, schema_spec)
from training.physics.rows import Row

REPO_ROOT = Path(__file__).resolve().parents[2]
GRPO_CONFIG = REPO_ROOT / "configs" / "training" / "physics_grpo.yaml"

TERMS = ("loc", "span", "prec", "cat", "sev", "count", "verify", "contrast", "probe", "rank",
         "expl_struct", "prov", "seam", "decision")


def resc(x: float) -> float:
    """``resc(x) = 2x - 1``: a [0, 1] score becomes a [-1, 1] reward (§5.2)."""
    return 2.0 * float(x) - 1.0


@lru_cache(maxsize=4)
def load_reward_config(path: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path) if path else GRPO_CONFIG
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return dict(cfg.get("reward") or {})


@dataclass
class Reward:
    """One scored output.  Every term is kept, so a training curve can be read term by term."""

    total: float
    valid: bool
    reason: Optional[str] = None
    terms: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    p_len: float = 0.0
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"total": self.total, "valid": self.valid, "reason": self.reason,
                "terms": dict(self.terms), "p_len": self.p_len, "detail": dict(self.detail)}


# =================================================================================================
# Entry point
# =================================================================================================

def score(output: Any, row: Row, *, contract: Optional[Dict[str, Any]] = None,
          reward_cfg: Optional[Dict[str, Any]] = None,
          token_counter: Optional[Callable[[str], int]] = None) -> Reward:
    """Score one model output against one row.  ``output`` is raw text or an already-parsed
    :class:`~training.physics.contracts.Parsed`."""
    c = contract or load_contract()
    rc = reward_cfg or load_reward_config()
    weights = {k: float(v) for k, v in (rc.get("weights") or {}).items()}

    parsed = output if isinstance(output, Parsed) else parse(
        str(output), schema_id=row.schema_id, duration_s=row.duration_s, contract=c,
        token_counter=token_counter, explanation=row.supervises_explanation)

    if not parsed.valid:
        return Reward(total=float(rc.get("invalid", -2.0)), valid=False, reason=parsed.reason,
                      detail={"invalid_detail": parsed.detail})

    terms, detail = _terms(parsed, row, c, rc)
    active = [k for k in terms if k in weights]
    if not active:
        # A row with no scoreable term is a build error, not a model failure; make it loud.
        return Reward(total=0.0, valid=True, reason="no_active_terms", terms=terms,
                      weights=weights, detail=detail)

    tcfg = (c.get("output") or {}).get("think") or {}
    per_token = float(tcfg.get("penalty_per_token", 1e-3))
    cap = float(tcfg.get("penalty_cap", 0.25))
    budget = int(tcfg.get("max_tokens", 128))
    p_len = min(cap, per_token * max(0, parsed.think_tokens - budget))

    num = sum(weights[k] * terms[k] for k in active)
    den = sum(weights[k] for k in active)
    total = num / den - p_len

    floor = float(rc.get("valid_floor", -1.25))
    if total < floor - 1e-9:                     # an invariant, not a clamp: report the bug
        detail["floor_violation"] = total
        total = floor
    return Reward(total=total, valid=True, terms=terms,
                  weights={k: weights[k] for k in active}, p_len=p_len, detail=detail)


# =================================================================================================
# The terms
# =================================================================================================

def _terms(parsed: Parsed, row: Row, c: Dict[str, Any],
           rc: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    allowed = set(row.reward_terms(c))
    spec = schema_spec(row.schema_id, c)
    tau = float((c.get("matching") or {}).get("tau_s") or 0.5)
    terms: Dict[str, float] = {}
    detail: Dict[str, Any] = {}

    preds = list(parsed.events)
    golds = list(row.events)

    # -- verdict decision (OPT-IN: active only when the reward config weights "decision") -------
    # The §5.2 verdict reward is the mean of `cat` and `sev`, so the clean/anomalous call itself
    # is never scored, and `sev` pays partial credit ACROSS the decision boundary (answering
    # "clean" on a severity-1 anomaly earns sev = +0.6).  The call then drifts toward whichever
    # side the category accuracy favours -- every RL run but one drifted (2026-10-05).  With the
    # term on, the call is scored on its own and a wrong call forfeits the severity credit.
    decision = None
    if row.schema_id == "verdict" and "decision" in (rc.get("weights") or {}):
        decision = _decision(parsed, row)
        terms["decision"] = decision

    # -- the schema-level decisions first: they can zero out the event terms ------------------
    if "verify" in allowed:
        v, gate = _verify(parsed, row)
        terms["verify"] = v
        detail["verify_gate"] = gate
        if not gate:                         # nothing to localise on a correct "absent"
            preds = []
    if "contrast" in allowed:
        terms["contrast"] = _contrast(parsed, row)
        detail["contrast_choice"] = parsed.payload.get("implausible")
    if "probe" in allowed:
        terms["probe"] = _probe(parsed, row)
        return terms, detail                  # probes carry no event terms (§1.2)
    if "rank" in allowed:
        terms["rank"] = _rank(parsed, row)
        return terms, detail
    if "prov" in allowed or "seam" in allowed:
        terms.update(_extension(parsed, row))

    # -- matching, once, for every event term --------------------------------------------------
    if row.schema_id == "region_one":
        golds = [g for g in ([row.designated()] if row.designated() else golds)]
    assignment = M.match(preds, golds, tau=tau, duration_s=row.duration_s, contract=c)
    detail["n_pred"], detail["n_gold"] = len(preds), len(golds)
    detail["matched"] = [(p.pred, p.gold, round(p.W, 3), round(p.d, 3)) for p in assignment.pairs]

    # -- loc ------------------------------------------------------------------------------------
    if "loc" in allowed and (golds or preds):
        terms["loc"] = _loc(preds, golds, assignment, row, spec, tau, c)

    # -- span ------------------------------------------------------------------------------------
    if "span" in allowed and any(g.span is not None for g in golds):
        ious = [p.iou for p in assignment.pairs if p.iou is not None]
        terms["span"] = resc(sum(ious) / len(ious)) if ious else resc(0.0)

    # -- prec (exhaustive rows only) ---------------------------------------------------------
    if "prec" in allowed and row.exhaustive:
        w_tau = math.exp(-0.5)               # W at d = tau: the threshold of "assigned close"
        matched = {p.pred for p in assignment.pairs if p.W >= w_tau - 1e-9}
        unmatched = len(preds) - len(matched)
        terms["prec"] = -(unmatched / max(1, len(preds)))

    # -- cat -------------------------------------------------------------------------------------
    if "cat" in allowed:
        cat = _cat(parsed, row, assignment, preds, golds)
        if cat is not None:
            terms["cat"] = cat

    # -- sev -------------------------------------------------------------------------------------
    if "sev" in allowed:
        sev = _sev(parsed, row, assignment, preds, golds, rc)
        if sev is not None:
            terms["sev"] = sev

    if decision is not None and decision < 0 and "sev" in terms and rc.get("verdict_gate_sev", True):
        terms["sev"] = resc(0.0)             # no severity credit for a wrong clean/anomalous call

    # -- count -----------------------------------------------------------------------------------
    if "count" in allowed and (row.exhaustive or row.is_clean):
        terms["count"] = _count(len(preds), len(golds), row, rc)

    # -- expl_struct -------------------------------------------------------------------------
    # Only a row that was shown the full four-part rubric is graded on it (§1.2, §2.2): a
    # partial row supervises `observed` alone, and scoring it for a missing `alternatives` would
    # punish the model for an absence the DATA has, not the answer.
    if ("expl_struct" in allowed and spec.get("explanation")
            and row.supervises_explanation in (None, True)):
        val, checks = explanation_reward(preds, golds, assignment, row, c, tau)
        if val is not None:
            terms["expl_struct"] = val
            detail["expl_checks"] = checks

    return terms, detail


def _loc(preds: Sequence[Event], golds: Sequence[Event], assignment: M.Assignment, row: Row,
         spec: Dict[str, Any], tau: float, c: Dict[str, Any]) -> float:
    """§5.2.  ``resc(mean_gold W)``; ``salient_one`` takes ``max_gold W`` because a partial row
    lists one item and the model was asked for one — scoring the mean would punish it for the
    gold events the question did not ask about."""
    if not preds:
        return resc(0.0)
    if spec.get("best_match") and preds:
        best = 0.0
        for g in golds:
            W, _ = M.witness_score(preds[0].t or 0.0, g, tau=tau, duration_s=row.duration_s)
            ok, _, _ = M.compatible(preds[0], g, contract=c)
            if ok:
                best = max(best, W)
        return resc(best)
    if not golds:
        return resc(0.0)
    by_gold = assignment.by_gold()
    total = sum(by_gold[j].W if j in by_gold else 0.0 for j in range(len(golds)))
    return resc(total / len(golds))


def _decision(parsed: Parsed, row: Row) -> float:
    """``+1`` when the verdict's clean/anomalous call matches the clip, else ``-1``.  The call is
    the ``anomalous`` key (v4 verdict schema; the parser ties it to ``severity > 0``), falling
    back to ``severity > 0`` for an older schema; the gold is ``clip_severity > 0``."""
    said = parsed.payload.get("anomalous")
    if said is None:
        said = int(parsed.payload.get("severity") or 0) > 0
    if row.clip_severity is not None:
        gold = int(row.clip_severity) > 0
    else:
        gold = not row.is_clean
    return 1.0 if bool(said) == gold else -1.0


def _cat(parsed: Parsed, row: Row, assignment: M.Assignment, preds: Sequence[Event],
         golds: Sequence[Event]) -> Optional[float]:
    """``resc(1 exact, 0.5 adjacent, 0)``.

    On event rows the matcher already requires an exact-or-adjacent category (§5.3), so the 0
    branch is reachable only through ``verdict``'s ``dominant_category`` — which is exactly the
    row that asks for a category with no event to match it to.
    """
    if row.schema_id == "verdict":
        pred_dom = parsed.payload.get("dominant_category")
        gold_dom = row.dominant_category
        if gold_dom is None and pred_dom is None:
            return resc(1.0)
        if gold_dom is None or pred_dom is None:
            return resc(0.0)
        if pred_dom == gold_dom:
            return resc(1.0)
        return resc(0.5) if M.categories_adjacent(pred_dom, gold_dom) else resc(0.0)
    if not assignment.pairs:
        return None
    vals = [1.0 if p.category_exact else (0.5 if p.category_adjacent else 0.0)
            for p in assignment.pairs]
    return resc(sum(vals) / len(vals))


def _sev(parsed: Parsed, row: Row, assignment: M.Assignment, preds: Sequence[Event],
         golds: Sequence[Event], rc: Dict[str, Any]) -> Optional[float]:
    scale = float(rc.get("sev_scale", 5.0))
    if row.is_clean or (row.clip_severity == 0 and not golds):
        pred_sev = parsed.payload.get("severity")
        if pred_sev is None and preds:
            pred_sev = max(int(e.severity or 0) for e in preds)
        return resc(1.0 if (pred_sev in (0, None) and not preds) else 0.0)
    if row.schema_id in ("full_audit", "anomaly_list", "verdict", "full_audit_ext"):
        pred_sev = parsed.payload.get("severity")
        if pred_sev is None or row.clip_severity is None:
            return None
        return resc(max(0.0, 1.0 - abs(int(pred_sev) - int(row.clip_severity)) / scale))
    pairs = assignment.pairs
    if not pairs:
        return None
    deltas = []
    for p in pairs:
        ps, gs = preds[p.pred].severity, golds[p.gold].severity
        if ps is None or gs is None:
            continue
        deltas.append(abs(int(ps) - int(gs)))
    if not deltas:
        return None
    return resc(max(0.0, 1.0 - (sum(deltas) / len(deltas)) / scale))


def _count(n_pred: int, n_gold: int, row: Row, rc: Dict[str, Any]) -> float:
    """``max(-1, -0.2 * max(0, n_pred - n_gold - 1))``; clean rows ``max(-1, -0.5 * n_pred)``.

    Capped at -1: without the cap a single flood of events would swamp every other term and the
    reward would stop being bounded (§B.4).  One extra event is free, which is the tolerance an
    annotation with a missed item needs.
    """
    if row.is_clean or n_gold == 0:
        return max(-1.0, -float(rc.get("count_penalty_clean", 0.5)) * n_pred)
    extra = max(0, n_pred - n_gold - 1)
    return max(-1.0, -float(rc.get("count_penalty_per_extra", 0.2)) * extra)


def _verify(parsed: Parsed, row: Row) -> Tuple[float, bool]:
    """``+1 / -1``; an **ambiguous** window (the annotators disagreed on presence) scores 0 —
    the model is not punished for a call the humans could not make (§2.3, §5.2)."""
    said = bool(parsed.payload.get("present"))
    if row.ambiguous:
        return 0.0, said
    if row.present is None:
        return 0.0, said
    correct = (said == bool(row.present))
    return (1.0 if correct else -1.0), (said and bool(row.present))


def _contrast(parsed: Parsed, row: Row) -> float:
    said = parsed.payload.get("implausible")
    if row.implausible is None:
        return 0.0
    return 1.0 if said == row.implausible else -1.0


def _probe(parsed: Parsed, row: Row) -> float:
    """§5.2.

    ``+1`` when ``explained`` matches gold — ``true`` with the cause visible, ``"uncertain"``
    with the cause cropped *and* ``offscreen_interaction`` marked plausible.
    ``-1`` when it asserts a violation on a plausible window, or asserts ``true`` without the
    cause.  ``0`` otherwise.  The point of the row is that the right answer CHANGES with the
    evidence; a model that answers the same way both times cannot score +1 on both halves.
    """
    said = parsed.payload.get("explained")
    alts = parsed.payload.get("alternatives") or []
    plausible_offscreen = any(str(a.get("cause")) == "offscreen_interaction" and a.get("plausible")
                              for a in alts if isinstance(a, dict))
    asserts_violation = (said is False)
    cause_visible = bool(row.cause_visible)

    if asserts_violation:
        return -1.0                       # the window is plausible by construction (§2.4)
    if cause_visible:
        if said is True:
            return 1.0
        return 0.0
    # cause cropped
    if said is True:
        return -1.0                       # claims an explanation it cannot see
    if said == "uncertain":
        return 1.0 if plausible_offscreen else 0.0
    return 0.0


def _rank(parsed: Parsed, row: Row) -> float:
    """``+1 / -1``, ``tie`` 0.  Per-scene normalisation is applied by the trainer over the
    group, not here: one row cannot normalise itself."""
    said = parsed.payload.get("prefer")
    if row.prefer is None or said == "tie":
        return 0.0
    return 1.0 if said == row.prefer else -1.0


def _extension(parsed: Parsed, row: Row) -> Dict[str, float]:
    """§E.  ``prov`` is class balanced so a constant policy scores 0 on it; ``seam`` decays with
    the start error and requires the end within 1 s."""
    out: Dict[str, float] = {}
    if row.provenance is not None:
        out["prov"] = 1.0 if parsed.payload.get("provenance") == row.provenance else -1.0
    if row.generated_span is not None:
        sp = parsed.payload.get("generated_span")
        if not sp:
            out["seam"] = resc(0.0)
        else:
            d_start = abs(float(sp[0]) - float(row.generated_span[0]))
            d_end = abs(float(sp[1]) - float(row.generated_span[1]))
            out["seam"] = resc(math.exp(-d_start / 1.0) * (1.0 if d_end <= 1.0 else 0.0))
    return out


# =================================================================================================
# expl_struct — verifiable structure only (§5.2)
# =================================================================================================

_TIME_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|secs\b|second|seconds)")
# Clause boundaries for the admissibility check.  Causal connectives are deliberately NOT
# boundaries: splitting on "because" would put the forbidden word between two clauses and the
# check would never see it.
_CLAUSE_RE = re.compile(r"[,;]| and | but | while ")


@lru_cache(maxsize=4)
def _compiled_forbidden(contract_id: str) -> Tuple[Tuple[Any, ...], Tuple[str, ...]]:
    c = load_contract()
    ex = (c.get("explanation") or {})
    pats = tuple(re.compile(p, re.IGNORECASE) for p in (ex.get("forbidden_observed_patterns") or []))
    quals = tuple(str(q).lower() for q in (ex.get("visibility_qualifiers") or []))
    return pats, quals


def observed_is_admissible(observed: str, contract: Optional[Dict[str, Any]] = None) -> bool:
    """§1.1.  ``observed`` may state only what the frames show.  "No force acted on the cup" is
    a claim about a cause nobody can see; "the cup changes position while continuously visible
    and nothing visible touches it" is a claim about the frames.  A forbidden pattern is
    forgiven only when its own clause is qualified to what is visible."""
    pats, quals = _compiled_forbidden("v1")
    text = observed or ""
    for clause in _CLAUSE_RE.split(text):
        for pat in pats:
            if pat.search(clause):
                low = clause.lower()
                if not any(q in low for q in quals):
                    return False
    return True


def violation_names_quantity(violation: str, mechanism: str,
                             contract: Optional[Dict[str, Any]] = None) -> bool:
    """The ``violation`` must name the quantity its mechanism is about — contact, support,
    orientation, count, speed, geometry (§5.2).  C8 has no defining quantity, so it passes."""
    c = contract or load_contract()
    table = ((c.get("explanation") or {}).get("mechanism_quantities") or {})
    words = table.get(str(mechanism or "").lower())
    if words is None:
        return True                      # free-text C8 mechanism
    if not words:
        return True
    low = (violation or "").lower()
    return any(str(w).lower() in low for w in words)


def observed_names_entity(observed: str, entity) -> bool:
    low = (observed or "").lower()
    candidates = [entity.cls] + ([entity.instance] if entity.instance else []) + \
                 list(entity.aliases or ())
    for cand in candidates:
        cand = (cand or "").strip().lower()
        if not cand:
            continue
        if cand in low:
            return True
        tokens = [t for t in re.split(r"\W+", cand) if len(t) > 2]
        if tokens and all(t in low for t in tokens):
            return True
    return False


def observed_names_time(observed: str, *, anchor: Optional[float], span: Optional[Sequence[float]],
                        tau: float) -> bool:
    times = [float(x) for x in _TIME_RE.findall(observed or "")]
    if not times:
        return False
    lo, hi = (span[0], span[1]) if span else (anchor, anchor)
    if lo is None or hi is None:
        return False
    return any(lo - tau <= t <= hi + tau for t in times)


def explanation_reward(preds: Sequence[Event], golds: Sequence[Event],
                       assignment: M.Assignment, row: Row, c: Dict[str, Any],
                       tau: float) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """``resc`` of the fraction of structural checks passed, over the matched events.

    Checks 1 and 2 compare the explanation with the event it was matched to; an unmatched
    prediction cannot fail them (it is already paying through ``loc``), so they are skipped and
    the fraction is taken over the checks that apply.
    """
    scored: List[Dict[str, Any]] = []
    by_pred = assignment.by_pred()
    for i, p in enumerate(preds):
        if p.explanation is None:
            continue
        pair = by_pred.get(i)
        gold = golds[pair.gold] if pair is not None else None
        checks: Dict[str, bool] = {}
        if gold is not None:
            checks["observed_names_entity"] = observed_names_entity(p.explanation.observed,
                                                                    gold.entity)
            checks["observed_names_time"] = observed_names_time(
                p.explanation.observed,
                anchor=(gold.t if gold.t is not None else p.t),
                span=gold.span, tau=tau)
        checks["violation_names_quantity"] = violation_names_quantity(
            p.explanation.violation, p.mechanism, c)
        checks["observed_admissible"] = observed_is_admissible(p.explanation.observed, c)
        checks["alternatives_present"] = bool(p.explanation.alternatives)
        if row.gold_alternative:
            checks["gold_alternative_marked"] = any(
                a.cause == row.gold_alternative and a.plausible
                for a in p.explanation.alternatives)
        scored.append({"pred": i, "checks": checks})

    if not scored:
        return None, scored
    passed = sum(sum(1 for v in s["checks"].values() if v) for s in scored)
    total = sum(len(s["checks"]) for s in scored)
    return (resc(passed / total) if total else None), scored


# =================================================================================================
# Monitoring (§5.2: "total reward of valid constant policies logged each step")
# =================================================================================================

def constant_policies(row: Row, contract: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """The degenerate answers a group-relative objective will find if they pay: always empty,
    always "present", always "A".  Their reward is logged every step so a plateau at one of
    them is visible in the curve instead of in the final numbers."""
    c = contract or load_contract()
    out: Dict[str, str] = {}
    sid = row.schema_id
    if sid in ("full_audit", "anomaly_list"):
        out["empty"] = '{"anomalies": [], "severity": 0, "dominant_category": null}'
    if sid == "verify_window":
        out["always_present"] = None        # needs an event; filled by the caller with a template
        out["always_absent"] = '{"present": false, "why_plausible": "nothing implausible"}'
        out = {k: v for k, v in out.items() if v}
    if sid == "verdict":
        out["always_clean"] = '{"anomalous": false, "severity": 0, "dominant_category": null}'
    if sid == "contrast":
        out["always_A"] = None
    if sid == "pairwise":
        out["always_tie"] = '{"prefer": "tie", "reason": "no visible difference"}'
        out["always_A"] = '{"prefer": "A", "reason": "constant"}'
    return {k: v for k, v in out.items() if v}


def constant_policy_report(rows: Sequence[Row], *, contract: Optional[Dict[str, Any]] = None,
                           reward_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """Mean reward of each constant policy over the rows it applies to."""
    sums: Dict[str, List[float]] = {}
    for row in rows:
        for name, text in constant_policies(row, contract).items():
            r = score(text, row, contract=contract, reward_cfg=reward_cfg)
            sums.setdefault(name, []).append(r.total)
    return {k: sum(v) / len(v) for k, v in sums.items() if v}


__all__ = ["Reward", "TERMS", "constant_policies", "constant_policy_report",
           "explanation_reward", "load_reward_config", "observed_is_admissible",
           "observed_names_entity", "observed_names_time", "resc", "score",
           "violation_names_quantity"]
