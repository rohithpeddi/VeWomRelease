"""
Inquiry loop — the ``++`` evaluator variant (setup/AGENTIC_EVALUATION.md §5.8, r3.19 / r3.20).

Phase B is single-pass: execute → blind observation → one reconcile call → assemble. When the
code verdict is ``undecidable``, when the Verifier's blind outcome reading contradicts the code
verdict, or when a semantic check is unresolved for a named reason (the generated side's vocabulary
lacks the actors) or dissents from the other level-S checks, nothing looks again. The inquiry loop
is the bounded second look. It is:

* **Controller-owned, Verifier-driven.** The Verifier proposes TYPED actions from a fixed
  vocabulary; the Controller executes them. There are no free-form tool calls.
* **Powerless over the agenda.** Every fallback check it may promote is already in the frozen
  agenda (``role: fallback``, mass 0, executed and calibrated for every candidate like any fixed
  check), so §6.1 holds: the loop selects among pre-declared, pre-calibrated measurements; it
  measures nothing new.
* **A separate variant.** The base report is untouched; the loop produces ``report.variants["pp"]``
  and ``report.inquiry``. Base and ``++`` numbers never share a column.

Actions
-------
``requery``     ``{"action": "requery", "check": <primary id>, "with": <fallback id>}`` — score the
                primary's mass with its fallback's (observed, calibrated) result. Eligible when the
                primary is unresolved for a named reason, or (``dissent_promotions``) when it is
                observed but votes against the other level-S checks; the reason is recorded.
``look_again``  ``{"action": "look_again", "start_frac": 0.5, "end_frac": 1.0, "frames": 8}`` — a
                new evidence grid over that fraction of BOTH futures (fraction-matched, tempo-free),
                with a crop of the main actor beside every frame, shown blind (A/B), answered with
                the outcome question (one model call). Frames the source cannot decode are clamped
                away and reported (``frames_unavailable``).
``ask``         ``{"action": "ask", "checks": [<check id>...]}`` — the cached result detail of those
                checks (which relations / onsets each side showed, which the generation missed) and
                their distilled tool facts are handed to the next round (no model call).
``stop``        ``{"action": "stop", "outcome": "same|different|stalled|unclear", "confidence": 0.0,
                "note": "..."}`` — ends the loop.

Verdict rule of the variant (code-owned, ``inquiry_v2``):

1. the §5.6.1 rule is re-applied with promoted fallbacks in place of their primaries;
2. a reading of the Verifier counts only when it is **confirmed**: two looks (independent frame
   samples and A/B orders — the second is taken automatically when a first look or a ``stop`` is
   decisive) agree on the outcome and both reach ``min_confidence``;
3. if the code verdict is still ``undecidable``, a confirmed reading breaks the tie unless the
   blind stage-1 readings of the level-S checks disagree by confidence-weighted majority, or an
   out-of-range tempo blocks ``same_event`` (``verdict_source: verifier_inquiry``);
4. if the code verdict is decided and a confirmed reading contradicts it, the variant **demotes** it
   to ``undecidable`` (``allow_demotion``) — the loop widens uncertainty on a decided verdict, it
   never flips one.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from evaluation.agentic.parser import ParseError, extract_json
from evaluation.agentic.schema import (
    SEM_DIFFERENT_OUTCOME, SEM_SAME_EVENT, SEM_UNDECIDABLE, ST_OBSERVED, Check, CheckFinding, CheckResult,
    FrozenAgenda, SemanticVerdict, TempoEstimate,
)
from evaluation.agentic.semantic import apply_tempo, semantic_verdict

logger = logging.getLogger(__name__)

INQUIRY_VERSION = "inquiry_v3"
INQUIRY_FILE = "agentic_inquiry.yaml"
ACTIONS = ("requery", "look_again", "ask", "stop")
OUTCOME_TO_VERDICT = {"same": SEM_SAME_EVENT, "different": SEM_DIFFERENT_OUTCOME, "stalled": SEM_DIFFERENT_OUTCOME}
DETAIL_KEYS = ("reason", "orig_transitions", "missing", "extra", "orig_onsets", "gen_onsets", "missing_pairs",
               "extra_pairs", "num_orig_transitions", "num_gen_transitions", "num_orig_edges", "num_gen_edges",
               "stasis_ratio", "raw_mean_cosine", "label_jaccard", "orig_labels", "gen_labels")

# type of the Controller's look callable: (start_frac, end_frac, n_frames, salt) -> (image, pairs, info)
LookFn = Callable[[float, float, int, int], Tuple[Optional[Path], List[Tuple[int, int]], Dict[str, Any]]]


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


_DEFAULT_CFG: Dict[str, Any] = {
    "max_rounds": 2,
    "min_confidence": 0.7,
    "look_frames": 8,
    "max_looks": 2,
    "require_second_look": True,
    "stage1_rule": "weighted_majority",         # weighted_majority | unanimous | ignore
    "allow_demotion": True,
    # r4.0 (§5a.6): a primary is replaced because its MEASUREMENT is demonstrably broken, not
    # because it disagrees — the dissenting check may be the one that saw the real failure.
    "dissent_promotions": False,
    "measurement_problem_promotions": True,
    "min_label_overlap": 0.2,
    "crop_actor": True,
    "triggers": {"undecidable": True, "outcome_conflict": True, "unresolved_with_fallback": True},
    "unresolved_reasons": ["label_vocabulary_mismatch", "no_usable_evidence_in_window", "missing_cache"],
}


def load_inquiry_cfg(config_dir: Optional[Path] = None) -> Dict[str, Any]:
    from evaluation.agentic.manifests import CONFIG_DIR
    import yaml

    path = Path(config_dir or CONFIG_DIR) / INQUIRY_FILE
    cfg = dict(_DEFAULT_CFG)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        cfg.update({k: v for k, v in loaded.items() if k in _DEFAULT_CFG})
        if isinstance(loaded.get("triggers"), dict):
            cfg["triggers"] = {**_DEFAULT_CFG["triggers"], **loaded["triggers"]}
    return cfg


def inquiry_version(cfg: Dict[str, Any], prompts: Dict[str, str]) -> str:
    payload = {"version": INQUIRY_VERSION, "cfg": cfg,
               "prompts": {k: prompts.get(k, "") for k in ("inquiry_round", "inquiry_look")}}
    return "inq_" + hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------


@dataclass
class InquiryRecord:
    enabled: bool = True
    version: str = INQUIRY_VERSION
    triggered: List[str] = field(default_factory=list)
    eligibility: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # primary -> {fallbacks, reason}
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    promotions: Dict[str, str] = field(default_factory=dict)     # primary check id -> fallback check id
    promotion_reasons: Dict[str, str] = field(default_factory=dict)
    looks: List[Dict[str, Any]] = field(default_factory=list)
    confirmed_reading: str = ""             # outcome two looks agreed on ("" when unconfirmed)
    stop: Dict[str, Any] = field(default_factory=dict)
    verdict_base: str = ""
    verdict_pp: str = ""
    verdict_source: str = "code"            # code | verifier_inquiry
    reason: str = ""
    verifier_calls: int = 0
    executed_late: List[str] = field(default_factory=list)      # gated checks executed for the variant only

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------
# fallbacks, dissent and triggers
# --------------------------------------------------------------------------


def fallback_map(frozen: FrozenAgenda) -> Dict[str, List[Check]]:
    """primary check id -> its fallback checks that survived the freeze (usable calibration)."""
    scored = {c.id for c in frozen.scored_checks()}
    out: Dict[str, List[Check]] = {}
    for c in frozen.agenda.checks:
        if c.is_fallback and c.fallback_for and c.id in scored:
            out.setdefault(c.fallback_for, []).append(c)
    return out


def _named_unresolved(res: Optional[CheckResult], reasons: Sequence[str]) -> bool:
    if res is None or res.status == ST_OBSERVED:
        return False
    text = str(res.reason or "")
    return any(r in text for r in reasons)


def votes(verdict: SemanticVerdict) -> Dict[str, str]:
    """Per level-S check: same | different | none, from the verdict's own scores and thresholds."""
    out: Dict[str, str] = {}
    for cid, score in (verdict.scores or {}).items():
        thr = (verdict.check_thresholds or {}).get(cid) or {}
        if score is None or thr.get("source") == "no_headroom":
            out[cid] = "none"
        elif float(score) >= float(thr.get("tau_same", 0.6)):
            out[cid] = "same"
        elif float(score) <= float(thr.get("tau_diff", 0.3)):
            out[cid] = "different"
        else:
            out[cid] = "none"
    return out


def dissenting(verdict: SemanticVerdict, min_others: int = 2, majority: float = 0.6) -> List[str]:
    """Checks whose vote goes against the majority of the OTHER voting checks."""
    v = votes(verdict)
    voters = {cid: d for cid, d in v.items() if d in ("same", "different")}
    out = []
    for cid, d in voters.items():
        others = [x for k, x in voters.items() if k != cid]
        if len(others) < min_others:
            continue
        for direction in ("same", "different"):
            share = sum(1 for x in others if x == direction) / len(others)
            if share >= majority and d != direction:
                out.append(cid)
    return out


def measurement_problem(check: Optional[Check], res: Optional[CheckResult], reasons: Sequence[str],
                        cfg: Optional[Dict[str, Any]] = None) -> str:
    """A DEMONSTRATED defect in how this check was measured on this candidate ("" when there is none).

    §5a.6: the ``++`` loop may replace a primary with its fallback only when the primary's own
    measurement is broken — the wrong identity, too few samples, a vocabulary that never sought
    the actors, no reference evidence to compare against.  Disagreement is not a defect: on 6369
    the two person-filtered relation checks that dissented were the ones reading the actor, and
    promoting their scene-wide fallbacks replaced the measurement that was looking at the event
    with one that was looking at the room.
    """
    if res is None:
        return "no_result"
    if _named_unresolved(res, reasons):
        return f"unresolved:{str(res.reason or '').split(':')[0]}"
    detail = res.detail if isinstance(res.detail, dict) else {}
    overlap = detail.get("label_jaccard")
    if isinstance(overlap, (int, float)) and float(overlap) < float((cfg or {}).get("min_label_overlap", 0.2)):
        return f"vocabulary_gap:{float(overlap):.2f}"
    if res.match_outcome in ("not_performed", "ambiguous"):
        return f"identity_unresolved:{res.match_outcome}"
    actor = detail.get("actor_match") if isinstance(detail.get("actor_match"), dict) else None
    if actor and str(actor.get("status", "")) in ("ambiguous", "absent"):
        return f"identity_unresolved:{actor.get('status')}"
    if check is not None and res.status == ST_OBSERVED and res.samples < max(1, int(check.min_samples)):
        return f"insufficient_samples:{res.samples}<{check.min_samples}"
    for key in ("num_orig_onsets", "num_orig_transitions", "num_orig_edges"):
        n = detail.get(key)
        if isinstance(n, (int, float)) and int(n) == 0:
            return f"no_reference_evidence:{key}"
    return ""


def eligible_promotions(frozen: FrozenAgenda, results: Dict[str, CheckResult], reasons: Sequence[str],
                        verdict: Optional[SemanticVerdict] = None, dissent: bool = False,
                        cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """primary -> {"fallbacks": [...], "reason": <why>}.

    A primary is eligible when its measurement is demonstrably broken (``measurement_problem``)
    and a fallback was observed.  ``dissent`` re-enables the r3.20 rule (off by default in r4.0).
    """
    out: Dict[str, Dict[str, Any]] = {}
    cfg = dict(cfg or {})
    by_id = {c.id: c for c in frozen.agenda.checks}
    dissenters = set(dissenting(verdict)) if (dissent and verdict is not None) else set()
    use_problems = bool(cfg.get("measurement_problem_promotions", True))
    for primary, fbs in fallback_map(frozen).items():
        why = measurement_problem(by_id.get(primary), results.get(primary), reasons, cfg) if use_problems else ""
        if not why and primary in dissenters:
            why = "dissent"
        if not why:
            continue
        ok = [fb.id for fb in fbs if results.get(fb.id) is not None and results[fb.id].status == ST_OBSERVED
              and results[fb.id].score is not None]
        if ok:
            out[primary] = {"fallbacks": ok, "reason": why}
    return out


def stage1_outcomes(findings: Dict[str, CheckFinding], checks: Sequence[Check]) -> Dict[str, Tuple[str, float]]:
    """check id -> (blind outcome reading, stage-1 confidence) for the level-S checks."""
    out: Dict[str, Tuple[str, float]] = {}
    for c in checks:
        f = findings.get(c.id)
        if f is not None and f.observation is not None and f.observation.outcome:
            conf = f.observation.confidence_stage1
            out[c.id] = (f.observation.outcome, float(conf) if conf is not None else 0.5)
    return out


def triggers(verdict: SemanticVerdict, findings: Dict[str, CheckFinding], promotions: Dict[str, Any],
             cfg: Dict[str, Any]) -> List[str]:
    t = cfg.get("triggers") or {}
    fired: List[str] = []
    if t.get("undecidable", True) and verdict.verdict == SEM_UNDECIDABLE:
        fired.append("undecidable")
    if t.get("outcome_conflict", True) and any(f.reconciliation.get("outcome_conflict") for f in findings.values()):
        fired.append("outcome_conflict")
    if t.get("unresolved_with_fallback", True) and promotions:
        # r4.0: the trigger is named after the problem that made a primary eligible
        fired.append("dissent_with_fallback" if all(v.get("reason") == "dissent" for v in promotions.values())
                     else "measurement_problem_with_fallback")
    return fired


# --------------------------------------------------------------------------
# the variant's verdict
# --------------------------------------------------------------------------


def results_with_promotions(results: Dict[str, CheckResult], promotions: Dict[str, str]) -> Dict[str, CheckResult]:
    """The primary ids map onto their promoted fallbacks' results (for the semantic rule only)."""
    out = dict(results)
    for primary, fb in promotions.items():
        if fb in results:
            out[primary] = results[fb]
    return out


def confirmed_reading(looks: Sequence[Dict[str, Any]], stop: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[str, str]:
    """``(outcome, why)``: the outcome two confident looks agree on (and the stop, when decisive,
    does not contradict); ``""`` when nothing is confirmed."""
    min_conf = float(cfg.get("min_confidence", 0.7))

    def _conf(x: Any) -> float:
        try:
            return float(x)
        except (TypeError, ValueError):
            return 0.0

    good = [l for l in looks if OUTCOME_TO_VERDICT.get(str(l.get("outcome", ""))) and _conf(l.get("confidence")) >= min_conf]
    stop_out = str(stop.get("outcome") or "")
    stop_ok = OUTCOME_TO_VERDICT.get(stop_out) is not None and _conf(stop.get("confidence")) >= min_conf
    if not cfg.get("require_second_look", True):
        if stop_ok:
            return stop_out, "stop (second look not required)"
        return (good[0]["outcome"], "one look") if good else ("", "no confident reading")
    by_verdict: Dict[str, List[str]] = {}
    for l in good:
        by_verdict.setdefault(OUTCOME_TO_VERDICT[str(l["outcome"])], []).append(str(l["outcome"]))
    agreeing = [(v, outs) for v, outs in by_verdict.items() if len(outs) >= 2]
    if not agreeing:
        return "", f"{len(good)} confident look(s), two agreeing needed"
    target_v, outs = agreeing[0]
    if stop_ok and OUTCOME_TO_VERDICT.get(stop_out) != target_v:
        return "", f"stop '{stop_out}' contradicts the two agreeing looks ({outs})"
    return outs[-1], f"two looks agree ({outs})"


def stage1_blocks(stage1: Dict[str, Tuple[str, float]], target: str, rule: str) -> Tuple[bool, str]:
    """Do the blind stage-1 readings block a tie-break towards ``target``?"""
    if rule == "ignore" or not stage1:
        return False, ""
    agree = [(c, o, w) for c, (o, w) in stage1.items() if OUTCOME_TO_VERDICT.get(o) == target]
    disagree = [(c, o, w) for c, (o, w) in stage1.items() if OUTCOME_TO_VERDICT.get(o) not in (None, target)]
    if not disagree:
        return False, ""
    if rule == "unanimous":
        return True, "blind stage-1 readings disagree: " + ", ".join(f"{c}={o}" for c, o, _ in disagree)
    wa, wd = sum(w for _, _, w in agree), sum(w for _, _, w in disagree)
    if wd > wa:
        return True, (f"blind stage-1 readings disagree by weighted majority ({wd:.2f} vs {wa:.2f}): "
                      + ", ".join(f"{c}={o}@{w:.2f}" for c, o, w in disagree))
    return False, ""


def variant_verdict(sem_checks: Sequence[Check], results: Dict[str, CheckResult], promotions: Dict[str, str],
                    frozen: FrozenAgenda, sem_cfg: Dict[str, Any], gate_calibrated: bool, tempo: Optional[TempoEstimate],
                    stop: Dict[str, Any], stage1: Dict[str, Tuple[str, float]], cfg: Dict[str, Any],
                    looks: Optional[Sequence[Dict[str, Any]]] = None) -> Tuple[SemanticVerdict, str, str, str]:
    """``(verdict, source, reason, confirmed_outcome)`` for the ``++`` variant (module docstring)."""
    records = dict(frozen.calibration)
    for primary, fb in promotions.items():                 # the fallback's own thresholds apply
        if fb in records:
            records[primary] = records[fb]
    v = semantic_verdict(sem_checks, results_with_promotions(results, promotions), sem_cfg,
                         gate_calibrated=gate_calibrated, records=records)
    v = apply_tempo(v, tempo)
    outcome, why_c = confirmed_reading(list(looks or []), stop, cfg)
    target = OUTCOME_TO_VERDICT.get(outcome)
    if v.verdict != SEM_UNDECIDABLE:
        if target is not None and target != v.verdict and cfg.get("allow_demotion", True):
            old = v.verdict
            v.verdict = SEM_UNDECIDABLE
            v.reason = f"{old} demoted: confirmed verifier reading '{outcome}' ({why_c})"
            return v, "verifier_inquiry", v.reason, outcome
        return v, "code", "code rule decided" + (" with promotions" if promotions else ""), outcome
    if target is None:
        return v, "code", f"no confirmed verifier reading ({why_c})", outcome
    blocked, why_b = stage1_blocks(stage1, target, str(cfg.get("stage1_rule", "weighted_majority")))
    if blocked:
        return v, "code", why_b, outcome
    if tempo is not None and target == SEM_SAME_EVENT and getattr(tempo, "status", "") == "out_of_range":
        return v, "code", "same_event blocked by an out-of-range tempo", outcome
    v.verdict = target
    v.reason = f"undecidable by code; confirmed verifier reading '{outcome}' ({why_c})"
    return v, "verifier_inquiry", v.reason, outcome


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------


def _state_payload(frozen: FrozenAgenda, sem_checks: Sequence[Check], results: Dict[str, CheckResult],
                   verdict: SemanticVerdict, tempo: Optional[TempoEstimate], eligibility: Dict[str, Dict[str, Any]],
                   stage1: Dict[str, Tuple[str, float]], conflicts: List[str], chosen: Dict[str, str]) -> Dict[str, Any]:
    vote = votes(verdict)
    checks = []
    for c in sem_checks:
        r = results.get(c.id)
        entry = {"id": c.id, "metric": c.metric, "status": r.status if r else "missing",
                 "score": None if r is None or r.score is None else round(float(r.score), 3),
                 "vote": vote.get(c.id, "none"), "reason": (r.reason if r else "no_result") or "",
                 "thresholds": verdict.check_thresholds.get(c.id),
                 "stage1_outcome": stage1.get(c.id, ("", 0.0))[0]}
        if c.id in eligibility:
            entry["promotion_reason"] = eligibility[c.id]["reason"]
            entry["fallbacks"] = []
            for fb_id in eligibility[c.id]["fallbacks"]:
                fr = results.get(fb_id)
                fb = next((x for x in frozen.agenda.checks if x.id == fb_id), None)
                entry["fallbacks"].append({"id": fb_id, "metric": fb.metric if fb else "",
                                           "rationale": fb.rationale if fb else "",
                                           "score": None if fr is None or fr.score is None else round(float(fr.score), 3),
                                           "promoted": chosen.get(c.id) == fb_id})
        checks.append(entry)
    return {"verdict": verdict.verdict, "verdict_reason": verdict.reason,
            "tempo": {"status": tempo.status, "ratio": tempo.ratio} if tempo else None,
            "semantic_checks": checks, "outcome_conflicts_on": conflicts, "promotions_so_far": dict(chosen)}


def _parse_actions(raw: Any) -> Tuple[List[Dict[str, Any]], str]:
    try:
        data = extract_json(raw)
    except ParseError:
        return [], "unparseable"
    acts = data.get("actions")
    if isinstance(data.get("action"), str) and acts is None:
        acts = [data]
    if not isinstance(acts, list):
        return [], "no actions"
    out = []
    for a in acts:
        if isinstance(a, dict) and str(a.get("action", "")).lower() in ACTIONS:
            a = dict(a)
            a["action"] = str(a["action"]).lower()
            out.append(a)
    return out, str(data.get("reasoning", ""))[:600]


def _do_look(rec: InquiryRecord, verifier: Any, look: LookFn, s: float, e: float, n: int, salt: int,
             crops: bool) -> Dict[str, Any]:
    image, pairs, info = look(s, e, n, salt)
    entry: Dict[str, Any] = {"start_frac": s, "end_frac": e, "frames": len(pairs), "salt": salt, **(info or {})}
    if image is None:
        entry.update({"outcome": "", "confidence": None, "note": "frames_unavailable"})
        rec.looks.append(entry)
        return entry
    answer = verifier.look(image, s, e, len(pairs), crops=crops and bool(info.get("crops")))
    rec.verifier_calls += 1
    entry.update({"image": str(image), **answer})
    rec.looks.append(entry)
    return entry


def run_inquiry(
    *, frozen: FrozenAgenda, results: Dict[str, CheckResult], findings: Dict[str, CheckFinding],
    verdict: SemanticVerdict, tempo: Optional[TempoEstimate], sem_cfg: Dict[str, Any], cfg: Dict[str, Any],
    verifier: Any, look: LookFn, facts: Callable[[str], str], base_align: Any = None,
) -> Tuple[InquiryRecord, Dict[str, str], SemanticVerdict, str]:
    """Run the loop for one candidate. ``look(start_frac, end_frac, frames, salt)`` renders a blind
    grid over that fraction of both futures (``salt`` varies the sample) and returns
    ``(image_path, pairs, info)``; ``facts(check_id)`` returns the cached evidence of a check.
    Returns the record, the promotions, the variant verdict and its source."""
    rec = InquiryRecord(verdict_base=verdict.verdict)
    sem_checks = [c for c in frozen.scored_checks() if c.is_semantic and not c.is_fallback]
    stage1 = stage1_outcomes(findings, sem_checks)
    conflicts = [cid for cid, f in findings.items() if f.reconciliation.get("outcome_conflict")]
    eligibility = eligible_promotions(frozen, results, cfg.get("unresolved_reasons") or [], verdict,
                                      bool(cfg.get("dissent_promotions", False)), cfg)
    rec.eligibility = eligibility
    rec.triggered = triggers(verdict, findings, eligibility, cfg)
    if not rec.triggered:
        rec.reason = "no trigger"
        rec.verdict_pp = verdict.verdict
        return rec, {}, verdict, "code"

    max_looks = int(cfg.get("max_looks", 2))
    crops = bool(cfg.get("crop_actor", True))
    chosen: Dict[str, str] = {}
    stop: Dict[str, Any] = {}
    extra_facts: Dict[str, str] = {}
    for r in range(int(cfg.get("max_rounds", 2))):
        state = _state_payload(frozen, sem_checks, results, verdict, tempo, eligibility, stage1, conflicts, chosen)
        look_notes = [{"window_frac": [l["start_frac"], l["end_frac"]], "outcome": l.get("outcome"),
                       "confidence": l.get("confidence"), "note": l.get("note")} for l in rec.looks]
        raw = verifier.inquire(state, look_notes, extra_facts, round_index=r,
                               rounds_left=int(cfg.get("max_rounds", 2)) - r - 1,
                               can_look=len(rec.looks) < max_looks)
        rec.verifier_calls += 1
        actions, reasoning = _parse_actions(raw)
        executed: List[Dict[str, Any]] = []
        extra_facts = {}
        stopped = False
        for a in actions:
            kind = a["action"]
            if kind == "requery":
                primary, fb = str(a.get("check", "")), str(a.get("with", ""))
                ok = fb in ((eligibility.get(primary) or {}).get("fallbacks") or [])
                if ok:
                    chosen[primary] = fb
                    rec.promotion_reasons[primary] = eligibility[primary]["reason"]
                executed.append({**a, "accepted": ok, "why": "" if ok else "not an eligible fallback for that check"})
            elif kind == "look_again":
                if len(rec.looks) >= max_looks:
                    executed.append({**a, "accepted": False, "why": "look budget spent"})
                    continue
                try:
                    s = max(0.0, min(1.0, float(a.get("start_frac", 0.5))))
                    e = max(s + 0.05, min(1.0, float(a.get("end_frac", 1.0))))
                    n = max(2, min(12, int(a.get("frames", cfg.get("look_frames", 8)))))
                except (TypeError, ValueError):
                    executed.append({**a, "accepted": False, "why": "bad window"})
                    continue
                entry = _do_look(rec, verifier, look, s, e, n, salt=len(rec.looks), crops=crops)
                executed.append({**a, "accepted": bool(entry.get("image")), "outcome": entry.get("outcome"),
                                 "confidence": entry.get("confidence"),
                                 "why": "" if entry.get("image") else "frames_unavailable"})
            elif kind == "ask":
                ids = [str(x) for x in (a.get("checks") or [])][:4]
                for cid in ids:
                    extra_facts[cid] = facts(cid)
                executed.append({**a, "accepted": bool(ids), "checks": ids})
            elif kind == "stop":
                stop = {"outcome": str(a.get("outcome", "unclear")).lower(), "confidence": a.get("confidence"),
                        "note": str(a.get("note", ""))[:400]}
                executed.append({**a, "accepted": True})
                stopped = True
                break
        rec.rounds.append({"round": r, "reasoning": reasoning, "actions": executed})
        if stopped:
            break
    # confirmation: a decisive reading needs a second, independently sampled look before it counts
    if cfg.get("require_second_look", True):
        decisive = OUTCOME_TO_VERDICT.get(str(stop.get("outcome") or "")) is not None or any(
            OUTCOME_TO_VERDICT.get(str(l.get("outcome") or "")) for l in rec.looks)
        if decisive:
            last = next((l for l in reversed(rec.looks) if l.get("image")), None)
            s, e = (last["start_frac"], last["end_frac"]) if last else (0.5, 1.0)
            n = int(last["frames"]) if last else int(cfg.get("look_frames", 8))
            while len(rec.looks) < max_looks and confirmed_reading(rec.looks, stop, cfg)[0] == "":
                entry = _do_look(rec, verifier, look, s, e, max(2, n), salt=len(rec.looks), crops=crops)
                entry["auto"] = True
                if not entry.get("image"):
                    break
    if not stop and rec.looks:
        last = rec.looks[-1]
        stop = {"outcome": last.get("outcome", "unclear"), "confidence": last.get("confidence"), "note": "from last look"}
    rec.stop = stop
    rec.promotions = dict(chosen)
    gate = (frozen.capabilities.get("semantic_gate") or {})
    v_pp, source, why, confirmed = variant_verdict(sem_checks, results, chosen, frozen, sem_cfg,
                                                   bool(gate.get("calibrated", False)), tempo, stop, stage1, cfg,
                                                   looks=rec.looks)
    rec.confirmed_reading = confirmed
    rec.verdict_pp, rec.verdict_source, rec.reason = v_pp.verdict, source, why
    return rec, chosen, v_pp, source
