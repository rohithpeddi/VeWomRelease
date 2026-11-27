"""
Per-construct calibration (§3.3, §5.4): calibration records from ceiling /
floor values, deferred (CA) records, anchoring of a raw value.

Everything here is a pure function of numbers; executing the checks on the
calibration pairs is the Controller's job.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from evaluation.agentic.manifests import Manifests
from evaluation.agentic.schema import (
    CAL_CEILING_VALIDATED, CAL_DEFERRED, CAL_DISCRIMINATES, CAL_NOT_APPLICABLE,
    CAL_UNMEASURABLE, MATCH_MATCHED, MATCH_NONE, MATCH_LABEL_LEVEL, CalibrationRecord, Check,
)
from evaluation.scoring.anchors import anchor_score
from evaluation.scoring.common import clamp01


def not_applicable_record(check: Check, reason: str = "subjects absent from the original") -> CalibrationRecord:
    return CalibrationRecord(check_id=check.id, check_hash=check.hash,
                             status=CAL_NOT_APPLICABLE, reason=reason)


def deferred_record(check: Check, policy: Dict[str, Any]) -> CalibrationRecord:
    """Freeze the policy without executing (CA, §3.3)."""
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DEFERRED,
                             reason="calibrated per candidate", deferred_policy=dict(policy or {}))


def calibration_record(
    check: Check,
    ceiling_value: Optional[float],
    floor_values: Dict[str, Optional[float]],
    manifests: Manifests,
    samples_ok: bool = True,
    match_outcome: str = MATCH_NONE,
    floors_available: Optional[bool] = None,
    floor_reasons: Optional[Dict[str, str]] = None,
) -> CalibrationRecord:
    """Calibration status from the ceiling and construct-floor values.

    ``ceiling_value`` is the check's value on (original, ceiling video);
    ``floor_values`` maps floor role -> value on (original, floor video),
    ``None`` when that floor video does not exist OR its evidence failed the
    same eligibility gate Phase B applies (then ``floor_reasons[role]`` says
    why; review-4 finding 3). A floor that exists but is unusable never
    silently turns the check provisional.
    """
    floor_reasons = dict(floor_reasons or {})
    if check.calibration == "deferred":
        policy = (manifests.calibration.get("deferred") or {}).get(check.construct, {})
        return deferred_record(check, policy)

    cfg = manifests.calibration
    min_span = float(cfg.get("min_span", 0.02))
    ceiling_pass = float(cfg.get("ceiling_pass", 0.66))
    if floors_available is None:
        floors_available = manifests.floors_available(check.construct)

    rec = CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_UNMEASURABLE,
                            ceiling=ceiling_value, floors=dict(floor_values), samples_ok=samples_ok,
                            match_outcome=match_outcome, floor_reasons=floor_reasons)
    if ceiling_value is None:
        rec.reason = "unavailable_on_original"
        return rec
    if not samples_ok:
        rec.reason = "insufficient_samples"
        return rec
    if check.requires_instance_match and match_outcome not in (MATCH_MATCHED, MATCH_LABEL_LEVEL, MATCH_NONE):
        rec.reason = "unmatched_on_ceiling"
        return rec
    if ceiling_value < ceiling_pass:
        rec.reason = "fails_ceiling"
        return rec

    present = {k: v for k, v in floor_values.items() if v is not None}
    if not present and floor_reasons:
        rec.reason = "floor_unusable:" + ";".join(f"{k}={v}" for k, v in sorted(floor_reasons.items()))
        return rec
    if not floors_available or not present:
        rec.status, rec.provisional = CAL_CEILING_VALIDATED, True
        rec.reason = "floors_missing"
        return rec

    responses = {k: float(ceiling_value) - float(v) for k, v in present.items()}
    rec.floor_responses = responses
    best = max(responses, key=lambda k: responses[k])
    rec.selected_floor, rec.floor_value, rec.span = best, present[best], responses[best]
    if rec.span >= min_span:
        rec.status, rec.reason = CAL_DISCRIMINATES, ""
    else:
        rec.reason = "collapsed_span"
    return rec


def calibrate_deferred(check: Check, ceiling_value: Optional[float], floor_value: Optional[float],
                       manifests: Manifests) -> CalibrationRecord:
    """Candidate-specific calibration for a deferred check (Phase B)."""
    cfg = manifests.calibration
    min_span = float(cfg.get("min_span", 0.02))
    policy = (cfg.get("deferred") or {}).get(check.construct, {})
    rec = CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_UNMEASURABLE,
                            ceiling=ceiling_value, floors={"deferred_floor": floor_value},
                            deferred_policy=dict(policy))
    if ceiling_value is None or floor_value is None:
        rec.reason = policy.get("missing_input_reason", "missing_text")
        return rec
    rec.span = float(ceiling_value) - float(floor_value)
    rec.selected_floor, rec.floor_value = "deferred_floor", floor_value
    if rec.span >= min_span:
        rec.status = CAL_DISCRIMINATES
    else:
        rec.reason = policy.get("collapsed_reason", "collapsed_span_candidate")
    return rec


def anchor_value(value: Optional[float], record: Optional[CalibrationRecord],
                 min_span: float) -> Optional[float]:
    """Raw value -> anchored value under the check's calibration record.

    ``ceiling_validated`` records have no floor: the raw value is returned
    (clamped) and the caller flags ``provisional``.
    """
    if value is None or record is None:
        return None
    if record.status == CAL_CEILING_VALIDATED:
        return None
    if record.status != CAL_DISCRIMINATES or record.ceiling is None or record.floor_value is None:
        return None
    return anchor_score(float(value), float(record.floor_value), float(record.ceiling), min_span)


def assert_disjoint_corruptions(manifests: Manifests) -> None:
    """Calibration and validation corruption sets must not overlap (§6.5)."""
    overlap = manifests.calibration_corruptions() & manifests.validation_corruptions()
    if overlap:
        raise ValueError(f"calibration/validation corruption lists overlap: {sorted(overlap)}")
