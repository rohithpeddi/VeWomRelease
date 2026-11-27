"""
Semantic verdict (setup/AGENTIC_EVALUATION.md §5.6.1) and the semantic gate (§5.6.4).

The verdict is a versioned CODE decision over the deterministic scores of the
level-S checks; the Verifier's reading of the same evidence is advisory and
never changes it. ``SEMANTIC_RULES_VERSION`` is part of ``evaluator_version``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.agentic.schema import (
    SEM_DIFFERENT_OUTCOME, SEM_SAME_EVENT, SEM_UNDECIDABLE, ST_OBSERVED, TEMPO_OUT_OF_RANGE,
    CalibrationRecord, Check, CheckResult, SemanticVerdict, TempoEstimate,
)

SEMANTIC_RULES_VERSION = "semantic_rules_v3"

RULES_V2 = "semantic_rules_v2"
RULES_V3 = "semantic_rules_v3"

GATE_CALIBRATED = "calibrated"

# --------------------------------------------------------------------------
# evidence sources (§5a.6, r4.0)
# --------------------------------------------------------------------------
# v2 counted CHECKS. Several level-S checks read the SAME cache through the same perception
# failure: `relation_transition_f1` and `end_state_relation_f1` are both scene-graph edges,
# `clip_trajectory_dtw` and `end_state_clip_similarity` are both CLIP features of the same frames.
# Three CLIP-derived checks agreeing is one measurement agreeing with itself, and under a
# 0.6 majority that is enough to carry a verdict. v3 groups the votes by the evidence they come
# from and takes the majority over SOURCES, so correlated checks cannot masquerade as independent
# confirmation. A source's own checks are folded first (majority inside the group, ties abstain).

SOURCE_OF_METRIC: Dict[str, str] = {
    "event_onset_f1": "contact",
    "event_set_recall": "contact",
    "event_order_score": "contact",
    "relation_transition_f1": "relation",
    "end_state_relation_f1": "relation",
    "scene_graph_set_f1": "relation",
    "scene_graph_triple_f1": "relation",
    "rcc8_relation_f1": "relation",
    "clip_trajectory_dtw": "clip",
    "clip_trajectory_similarity": "clip",
    "end_state_clip_similarity": "clip",
    "vjepa2_global_distance": "vjepa",
    "vjepa2_similarity": "vjepa",
    "video_caption_agreement": "caption",
    "end_pose_agreement": "pose",
}

VOTE_SAME = "same"
VOTE_DIFFERENT = "different"
VOTE_NONE = "none"


def source_of(check: Check) -> str:
    """The evidence family a check's score comes from (its axis is the fallback grouping)."""
    name = getattr(check, "metric", "") or getattr(check, "skill", "")
    src = SOURCE_OF_METRIC.get(name)
    if src:
        return src
    axis = (getattr(check, "axis", "") or "").lower()
    return f"axis_{axis}" if axis else "other"


def semantic_checks(checks: Iterable[Check]) -> List[Check]:
    """The voting level-S checks: fallbacks (§5.8) carry no mass and never vote unless the ++
    inquiry promotes one, in which case the caller substitutes its result under the primary's id."""
    return [c for c in checks if c.is_semantic and not c.is_fallback]


def check_thresholds(record: Optional[CalibrationRecord], cfg: Dict[str, Any]) -> Tuple[float, float, str]:
    """``(tau_same, tau_diff, source)`` for one check (``semantic_rules_v2``).

    Anchored scores put the check's WORST floor at 0 and its ceiling at 1, but the other floor
    lands anywhere in between: on OOPS 6369 the mismatched-segment floor of ``clip_trajectory_dtw``
    sits at 0.41 (a CLIP trajectory of a different future is still mostly similar), while a frozen
    frame sits at 0.57 on ``event_onset_f1``. Fixed global thresholds therefore cannot mean the
    same thing across checks: in the first calibrated pilot every CLIP check voted same_event on
    the mismatch floor's territory and every label check voted different_outcome below any
    reachable "same" -- 14 of 14 cells came out undecidable. v2 sets each check's thresholds from
    its own floors on this segment: ``different`` at or below the highest floor (plus
    ``floor_margin``), ``same`` beyond ``same_fraction`` of the way from that floor to the ceiling.
    A check without a discriminating record keeps the global placeholders.
    """
    tau_same = float(cfg.get("tau_same", 0.6))
    tau_diff = float(cfg.get("tau_diff", 0.3))
    if record is None or not record.usable or record.ceiling is None or record.floor_value is None:
        return tau_same, tau_diff, "global"
    span = float(record.ceiling) - float(record.floor_value)
    if span <= 1e-9:
        return tau_same, tau_diff, "global"
    floors = [float(v) for v in (record.floors or {}).values() if v is not None] or [float(record.floor_value)]
    a_hi = max(0.0, min(1.0, (max(floors) - float(record.floor_value)) / span))
    margin = float(cfg.get("floor_margin", 0.05))
    frac = float(cfg.get("same_fraction", 0.5))
    if 1.0 - a_hi < float(cfg.get("min_same_band", 0.2)):
        # a floor sits (almost) on the ceiling: the check separates the OTHER floor from the ceiling
        # (it calibrates) but has no room above its best floor in which "same" could mean anything
        # -- end_state_relation_f1 on OOPS 6369 puts the frozen frame at 0.86 -- so it does not vote
        return 1.0, 0.0, "no_headroom"
    t_diff = min(1.0, a_hi + margin)
    t_same = max(t_diff, a_hi + (1.0 - a_hi) * frac)
    return t_same, t_diff, "floors"


def semantic_verdict(checks: Sequence[Check], results: Dict[str, CheckResult], cfg: Dict[str, Any],
                     gate_calibrated: bool = True,
                     records: Optional[Dict[str, CalibrationRecord]] = None) -> SemanticVerdict:
    """The versioned semantic rule: ``semantic_rules_v3`` (default) or ``v2``.

    Both score every level-S check against its own calibrated thresholds; they differ in what
    they count. v2 counts checks; v3 counts EVIDENCE SOURCES (§5a.6), because several level-S
    checks read the same cache and their agreement is not independent confirmation.
    """
    version = str((cfg or {}).get("rules_version", SEMANTIC_RULES_VERSION))
    if version == RULES_V2:
        return _verdict_v2(checks, results, cfg, gate_calibrated, records)
    return _verdict_v3(checks, results, cfg, gate_calibrated, records)


def _verdict_v2(checks: Sequence[Check], results: Dict[str, CheckResult], cfg: Dict[str, Any],
                gate_calibrated: bool = True,
                records: Optional[Dict[str, CalibrationRecord]] = None) -> SemanticVerdict:
    """Fold the observed level-S scores into one verdict (``semantic_rules_v2``).

    same_event        : >= min_agree of the observed level-S checks score >= their tau_same
    different_outcome : >= min_agree of the observed level-S checks score <= their tau_diff
    undecidable       : otherwise, or fewer than min_s_checks observed

    Each check's pair of thresholds comes from ``check_thresholds`` (its own calibration record
    when ``records`` carries one, the global placeholders otherwise).
    """
    cfg = dict(cfg or {})
    tau_same = float(cfg.get("tau_same", 0.6))
    tau_diff = float(cfg.get("tau_diff", 0.3))
    min_agree = float(cfg.get("min_agree", 0.6))
    min_n = int(cfg.get("min_s_checks", 2))
    v = SemanticVerdict(rules_version=RULES_V2, gate_calibrated=gate_calibrated,
                        thresholds={"tau_same": tau_same, "tau_diff": tau_diff, "min_agree": min_agree,
                                    "min_s_checks": float(min_n),
                                    "floor_margin": float(cfg.get("floor_margin", 0.05)),
                                    "same_fraction": float(cfg.get("same_fraction", 0.5)),
                                    "min_same_band": float(cfg.get("min_same_band", 0.2))})
    for c in semantic_checks(checks):
        r = results.get(c.id)
        score = r.score if (r is not None and r.status == ST_OBSERVED) else None
        v.scores[c.id] = None if score is None else float(score)
        t_same, t_diff, source = check_thresholds((records or {}).get(c.id), cfg)
        v.check_thresholds[c.id] = {"tau_same": t_same, "tau_diff": t_diff, "source": source}
        if score is None or source == "no_headroom":       # observed but unable to vote on this segment
            continue
        v.n_observed += 1
        if float(score) >= t_same:
            v.n_same += 1
        elif float(score) <= t_diff:
            v.n_different += 1
    if v.n_observed < min_n:
        v.verdict, v.reason = SEM_UNDECIDABLE, f"only {v.n_observed} semantic checks observed (< {min_n})"
    elif v.n_same / v.n_observed >= min_agree:
        v.verdict, v.reason = SEM_SAME_EVENT, f"{v.n_same}/{v.n_observed} >= tau_same"
    elif v.n_different / v.n_observed >= min_agree:
        v.verdict, v.reason = SEM_DIFFERENT_OUTCOME, f"{v.n_different}/{v.n_observed} <= tau_diff"
    else:
        v.verdict, v.reason = SEM_UNDECIDABLE, "semantic checks disagree"
    if not gate_calibrated:
        v.reason = (v.reason + "; " if v.reason else "") + "gate uncalibrated on this segment: never gates"
    return v


def _verdict_v3(checks: Sequence[Check], results: Dict[str, CheckResult], cfg: Dict[str, Any],
                gate_calibrated: bool = True,
                records: Optional[Dict[str, CalibrationRecord]] = None) -> SemanticVerdict:
    """Majority over EVIDENCE SOURCES, not over checks (``semantic_rules_v3``, §5a.6).

    same_event        : >= min_agree of the VOTING sources vote same
    different_outcome : >= min_agree of the voting sources vote different
    undecidable       : otherwise, or fewer than min_sources voting sources

    A source votes with the majority of its own observed checks (a tie inside a source abstains),
    so three CLIP-derived checks are one vote, not three.
    """
    cfg = dict(cfg or {})
    tau_same = float(cfg.get("tau_same", 0.6))
    tau_diff = float(cfg.get("tau_diff", 0.3))
    min_agree = float(cfg.get("min_agree", 0.6))
    min_sources = int(cfg.get("min_sources", 2))
    v = SemanticVerdict(rules_version=RULES_V3, gate_calibrated=gate_calibrated,
                        thresholds={"tau_same": tau_same, "tau_diff": tau_diff, "min_agree": min_agree,
                                    "min_sources": float(min_sources),
                                    "floor_margin": float(cfg.get("floor_margin", 0.05)),
                                    "same_fraction": float(cfg.get("same_fraction", 0.5)),
                                    "min_same_band": float(cfg.get("min_same_band", 0.2))})
    per_source: Dict[str, List[str]] = {}
    for c in semantic_checks(checks):
        r = results.get(c.id)
        score = r.score if (r is not None and r.status == ST_OBSERVED) else None
        v.scores[c.id] = None if score is None else float(score)
        t_same, t_diff, source = check_thresholds((records or {}).get(c.id), cfg)
        v.check_thresholds[c.id] = {"tau_same": t_same, "tau_diff": t_diff, "source": source,
                                    "evidence_source": source_of(c)}
        if score is None or source == "no_headroom":
            continue
        v.n_observed += 1
        vote = VOTE_SAME if float(score) >= t_same else (VOTE_DIFFERENT if float(score) <= t_diff else VOTE_NONE)
        if vote == VOTE_SAME:
            v.n_same += 1
        elif vote == VOTE_DIFFERENT:
            v.n_different += 1
        per_source.setdefault(source_of(c), []).append(vote)

    for src, votes in sorted(per_source.items()):
        n_same = votes.count(VOTE_SAME)
        n_diff = votes.count(VOTE_DIFFERENT)
        if n_same > n_diff:
            v.source_votes[src] = VOTE_SAME
        elif n_diff > n_same:
            v.source_votes[src] = VOTE_DIFFERENT
        else:
            v.source_votes[src] = VOTE_NONE          # a source that contradicts itself abstains
    voting = [s for s, vote in v.source_votes.items() if vote in (VOTE_SAME, VOTE_DIFFERENT)]
    n = len(voting)
    same = sum(1 for s in voting if v.source_votes[s] == VOTE_SAME)
    diff = n - same
    v.n_sources_observed, v.n_sources_same, v.n_sources_different = n, same, diff
    if n < min_sources:
        v.verdict = SEM_UNDECIDABLE
        v.reason = (f"only {n} independent evidence source(s) voted (< {min_sources}); "
                    f"sources={dict(sorted(v.source_votes.items()))}")
    elif same / n >= min_agree:
        v.verdict, v.reason = SEM_SAME_EVENT, f"{same}/{n} evidence sources >= tau_same"
    elif diff / n >= min_agree:
        v.verdict, v.reason = SEM_DIFFERENT_OUTCOME, f"{diff}/{n} evidence sources <= tau_diff"
    else:
        v.verdict = SEM_UNDECIDABLE
        v.reason = f"evidence sources disagree ({dict(sorted(v.source_votes.items()))})"
    if not gate_calibrated:
        v.reason = (v.reason + "; " if v.reason else "") + "gate uncalibrated on this segment: never gates"
    return v


def apply_tempo(verdict: SemanticVerdict, tempo: Optional[TempoEstimate]) -> SemanticVerdict:
    """A same_event reading whose tempo is out of range is not trusted (§5.6.2): forced undecidable.

    A different_outcome verdict is left alone — a different event naturally has no usable tempo.
    """
    if tempo is not None and tempo.status == TEMPO_OUT_OF_RANGE and verdict.verdict == SEM_SAME_EVENT:
        verdict.verdict = SEM_UNDECIDABLE
        verdict.forced_by_tempo = True
        verdict.reason = f"same_event overridden: tempo {tempo.reason}"
    return verdict


def gate_calibration(ceiling: Optional[SemanticVerdict], floors: Dict[str, SemanticVerdict]) -> Tuple[bool, str]:
    """Is the gate trustworthy on this segment (§5.6.6)?

    The ceiling must read ``same_event``; no floor may read ``same_event``; and at least one
    floor must read ``different_outcome`` (the gate must be able to fire on a video known to show
    a different future). A floor that comes out ``undecidable`` (a frozen frame keeps the PNR's
    relations, for instance) does not disqualify the gate: undecidable never forfeits anything.
    """
    if ceiling is None:
        return False, "no ceiling verdict"
    if ceiling.verdict != SEM_SAME_EVENT:
        return False, f"ceiling verdict {ceiling.verdict} ({ceiling.reason})"
    if not floors:
        return False, "no floor verdicts"
    same = [role for role, v in sorted(floors.items()) if v.verdict == SEM_SAME_EVENT]
    if same:
        return False, "floor read as same_event: " + ", ".join(same)
    if not any(v.verdict == SEM_DIFFERENT_OUTCOME for v in floors.values()):
        return False, "no floor read as different_outcome: " + ", ".join(
            f"{role}={v.verdict}" for role, v in sorted(floors.items()))
    return True, GATE_CALIBRATED
