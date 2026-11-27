"""
Versioned status rules (§3.3): the code-owned decisions that make the
aggregate deterministic given (caches, frozen agenda, evaluator version).

``STATUS_RULES_VERSION`` is part of ``evaluator_version``; any change to a
rule here bumps it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from evaluation.agentic.schema import (
    CA, MATCH_AMBIGUOUS, MATCH_LABEL_LEVEL, MATCH_MATCHED, MATCH_NONE, MATCH_NOT_PERFORMED,
    MATCH_UNMATCHED_GEN, MATCH_UNMATCHED_ORIG, PP, RF, SKILL_MODE_CANDIDATE,
    ST_NOT_COMPARABLE, ST_OBSERVED, ST_UNAVAILABLE, ST_UNRESOLVED, VERDICT_PARTIAL_T, VERDICT_PASS_T,
    Check, CheckResult, FrozenAgenda,
)

# v4: `not_comparable` (RF detail forfeited by a different_outcome verdict, §5.6.4) passes through untouched
STATUS_RULES_VERSION = "status_rules_v4"

# reasons that mean "evaluation unavailable" rather than "undecidable"
UNAVAILABLE_REASONS = ("missing_cache", "tool_failure", "missing_text", "cache missing",
                       "not computed", "missing")


def verdict_from_score(score: Optional[float], pass_t: float = VERDICT_PASS_T,
                       partial_t: float = VERDICT_PARTIAL_T) -> str:
    if score is None:
        return ""
    if score >= pass_t:
        return "pass"
    if score >= partial_t:
        return "partial"
    return "fail"


def _looks_unavailable(reason: str) -> bool:
    r = (reason or "").lower()
    return any(tok in r for tok in UNAVAILABLE_REASONS)


def assign_status(check: Check, result: CheckResult) -> Tuple[str, str]:
    """Phase-B status by scope + construct + kind (§3.3 evidence table).

    Returns (status, reason). Never reads the Verifier's finding.
    """
    # 0. forfeited by the semantic gate (§5.6.4): decided before execution, never re-derived here
    if result.status == ST_NOT_COMPARABLE:
        return ST_NOT_COMPARABLE, result.reason or "different_outcome"
    # 1. explicit unavailability set by the executor
    if result.status == ST_UNAVAILABLE and (result.reason or _looks_unavailable(result.reason)):
        return ST_UNAVAILABLE, result.reason or "missing_cache"
    if result.value is None and result.anchored is None:
        if _looks_unavailable(result.reason):
            return ST_UNAVAILABLE, result.reason
        return ST_UNRESOLVED, result.reason or "no_value"

    # 2. samples on the scored window at the coarser sampling
    if result.samples < max(1, int(check.min_samples)):
        return ST_UNRESOLVED, f"insufficient_samples:{result.samples}<{check.min_samples}"

    # 3. sides required by the manifest (never inferred from the construct)
    if check.sides == "both":
        if result.sides_present.get("orig") is False:
            return ST_UNAVAILABLE, "missing_cache:orig"
        if result.sides_present.get("gen") is False:
            return ST_UNAVAILABLE, "missing_cache:gen"
    elif check.sides == "candidate":
        if result.sides_present.get("gen") is False:
            return ST_UNAVAILABLE, "missing_cache:gen"

    # 4. instance matching only where the scope + construct require it. When it is
    #    required, correspondence must have been ESTABLISHED: "not performed" and
    #    "label level" are not enough (review finding 3).
    if check.requires_instance_match:
        if result.match_outcome == MATCH_MATCHED:
            pass
        elif result.match_outcome == MATCH_UNMATCHED_GEN and check.presence_check:
            pass  # the designated presence check reads absence as an outcome
        elif result.match_outcome in (MATCH_UNMATCHED_GEN, MATCH_AMBIGUOUS, MATCH_UNMATCHED_ORIG):
            return ST_UNRESOLVED, f"instance_{result.match_outcome}"
        elif result.match_outcome == MATCH_NOT_PERFORMED:
            return ST_UNRESOLVED, "matching_not_performed"
        elif result.match_outcome == MATCH_LABEL_LEVEL:
            return ST_UNRESOLVED, "instance_scope_resolved_at_label_level"
        else:
            return ST_UNRESOLVED, f"matching_{result.match_outcome or 'missing'}"
        # correspondence alone is not enough: the caches the metric READ must have been
        # filtered to that instance (review-2 finding 1)
        if result.scope_level and result.scope_level != "instance":
            return ST_UNRESOLVED, f"instance_scope_not_enforced:{result.scope_level}"

    # 5. PP skill: the named instance must exist on the candidate side (distinct from a missing cache)
    if check.kind == "skill" and check.skill_mode == SKILL_MODE_CANDIDATE:
        if result.detail.get("instance_present") is False:
            return ST_UNRESOLVED, "instance_absent_on_candidate"
        if result.detail.get("verdict") in (None, "indeterminate"):
            return ST_UNRESOLVED, "skill_indeterminate_on_candidate"

    # 6. RF skill: agreement needs determinate verdicts on both sides
    if check.kind == "skill" and check.skill_mode != SKILL_MODE_CANDIDATE:
        if result.detail.get("agreement") is None:
            return ST_UNRESOLVED, "skill_indeterminate"

    # 7. a value exists and every rule passed
    if result.score is None:
        return ST_UNRESOLVED, result.reason or "no_score"
    return ST_OBSERVED, ""


def apply_status(check: Check, result: CheckResult) -> CheckResult:
    status, reason = assign_status(check, result)
    result.status = status
    if reason:
        result.reason = reason
    result.verdict = verdict_from_score(result.score) if status == ST_OBSERVED else ""
    return result


def propagate_instance_absence(frozen: FrozenAgenda, results: Dict[str, CheckResult]) -> List[str]:
    """Absence is neither automatic failure nor exemption (§3.3).

    For every instance that is unmatched on the candidate side, exactly one
    designated presence check may read that as an outcome; every other
    check depending on the instance becomes ``unresolved``. Returns the
    instances that had no presence check in the agenda (``presence_untested``).
    """
    absent: Dict[str, bool] = {}
    for c in frozen.scored_checks():
        r = results.get(c.id)
        if r is None or r.match_outcome != MATCH_UNMATCHED_GEN:
            continue
        for group in c.objects:
            for inst in group:
                absent[inst] = True
    if not absent:
        return []
    presence_for: Dict[str, List[str]] = {}
    for c in frozen.scored_checks():
        if not c.presence_check:
            continue
        for group in c.objects:
            for inst in group:
                presence_for.setdefault(inst, []).append(c.id)
    untested: List[str] = []
    for inst in sorted(absent):
        if inst not in presence_for:
            untested.append(inst)
        for c in frozen.scored_checks():
            if c.presence_check and c.id in presence_for.get(inst, []):
                continue
            if any(inst in group for group in c.objects):
                r = results.get(c.id)
                if r is not None and r.status == ST_OBSERVED:
                    r.status, r.reason, r.verdict = ST_UNRESOLVED, f"instance_unmatched_gen:{inst}", ""
    return untested
