"""
Fixed-set attachment, fixed-mass reservation, weight rescaling and the
freeze (§3.3, §3.4, §5.3).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from evaluation.agentic.manifests import Manifests
from evaluation.agentic.schema import (
    CA, CAL_CEILING_VALIDATED, CAL_NOT_APPLICABLE, CAL_UNMEASURABLE, CONSTRUCTS, PP, RF, VQ,
    CalibrationRecord, Check, ConstructMasses, EvaluationAgenda, FrozenAgenda, Phenomenon,
    Window, is_deferred, is_usable,
)

logger = logging.getLogger(__name__)


class FreezeError(RuntimeError):
    pass


def _fixed_check(raw: Dict, phenomenon_id: str, construct: str, manifests: Manifests) -> Check:
    spec = manifests.metric(raw["metric"]) if raw.get("kind", "metric") == "metric" else None
    window = Window.from_dict(raw.get("window"))
    c = Check(
        id=str(raw["id"]), phenomenon=phenomenon_id, construct=construct,
        kind=str(raw.get("kind", "metric")), axis=str(raw.get("axis") or (spec.axis if spec else "")),
        metric=str(raw.get("metric", "")), skill=str(raw.get("skill", "")),
        skill_mode=str(raw.get("skill_mode", "")), scope=str(raw.get("scope", "global")),
        window=window,
        temporal_support=str(raw.get("temporal_support") or (spec.temporal_support if spec else "window")),
        context_before_s=float(raw.get("context_before_s", spec.context_before_s if spec else 0.0)),
        context_after_s=float(raw.get("context_after_s", spec.context_after_s if spec else 0.0)),
        min_samples=int(raw.get("min_samples", spec.min_samples if spec else 1)),
        alignment_policy=str(raw.get("alignment_policy", spec.alignment_policy if spec else "frame")),
        level=str(spec.level if spec else raw.get("level", "dynamics")),        # authoritative (§5.6)
        tools=list(raw.get("tools") or (spec.needs if spec else [])),
        sides=str(raw.get("sides") or (spec.sides if spec else "both")),
        calibration=str(raw.get("calibration") or (spec.calibration if spec else "anchored")),
        dependency_group=str(raw.get("dependency_group", "")),
        group_weight=float(raw.get("group_weight", 1.0)), member_weight=float(raw.get("member_weight", 1.0)),
        rationale=str(raw.get("rationale", "")), fixed=True,
        presence_check=bool(spec.presence_check) if spec else False,
        requires_actor=bool(spec.requires_actor) if spec else bool(raw.get("requires_actor", False)),
        params=dict(raw.get("params") or {}),
        role=str(raw.get("role", "primary")), fallback_for=str(raw.get("fallback_for", "")),
    )
    return c


def with_fixed(agenda: EvaluationAgenda, manifests: Manifests, include_ca: bool = False) -> EvaluationAgenda:
    """Append the fixed ``always_on`` set (idempotent); the Planner cannot drop or re-weight it."""
    fixed_ids = set()
    cfg = manifests.always_on.get("constructs") or {}
    for construct, entry in cfg.items():
        entry = entry or {}
        if construct == CA and not include_ca:
            continue
        if entry.get("only_with_anticipation") and not include_ca:
            continue
        for p in entry.get("phenomena") or []:
            pid = str(p["id"])
            fixed_ids.add(pid)
            existing = agenda.phenomenon_by_id(pid)
            phen = Phenomenon(id=pid, type=str(p.get("type", pid)), construct=construct,
                              weight=float(p.get("weight", 1.0)), essential=bool(p.get("essential", False)),
                              fixed=True)
            if existing is None:
                agenda.phenomena.append(phen)
            else:
                idx = agenda.phenomena.index(existing)
                agenda.phenomena[idx] = phen                      # restore the fixed definition
            wanted = {str(c["id"]): c for c in p.get("checks") or []}
            fixed_ids.update(wanted)
            agenda.checks = [c for c in agenda.checks if not (c.phenomenon == pid or c.id in wanted)]
            for raw in wanted.values():
                agenda.checks.append(_fixed_check(raw, pid, construct, manifests))
    # a Planner cannot claim a fixed id for its own phenomenon
    agenda.phenomena = [p for p in agenda.phenomena if p.fixed or p.id not in fixed_ids]
    return agenda


def fixed_mass(agenda: EvaluationAgenda, construct: str, manifests: Manifests) -> float:
    entry = manifests.always_on_construct(construct)
    if not entry or not agenda.phenomena_of(construct, fixed=True):
        return 0.0
    f = float(entry.get("fixed_mass", 0.0))
    if agenda.phenomena_of(construct, fixed=False) and "fixed_mass_with_planner_phenomena" in entry:
        f = float(entry["fixed_mass_with_planner_phenomena"])
    return f


def effective_weights(agenda: EvaluationAgenda, manifests: Manifests) -> Dict[str, float]:
    """Set ``Phenomenon.effective_weight`` (W_p) per §5.3; returns fixed mass per construct."""
    out: Dict[str, float] = {}
    for construct in CONSTRUCTS:
        f_c = fixed_mass(agenda, construct, manifests)
        out[construct] = f_c
        fixed = agenda.phenomena_of(construct, fixed=True)
        planner = agenda.phenomena_of(construct, fixed=False)
        fsum = sum(p.weight for p in fixed) or 1.0
        for p in fixed:
            p.effective_weight = f_c * (p.weight / fsum)
        psum = sum(p.weight for p in planner)
        for p in planner:
            p.effective_weight = (1.0 - f_c) * (p.weight / psum if psum > 0 else 0.0)
        if planner and not fixed:
            for p in planner:
                p.effective_weight = p.weight / psum if psum > 0 else 0.0
    return out


def freeze(agenda: EvaluationAgenda, calibration: Dict[str, CalibrationRecord],
           manifests: Manifests, evaluator_version: str,
           fingerprints: Optional[Dict[str, object]] = None,
           capabilities: Optional[Dict[str, object]] = None) -> FrozenAgenda:
    """Reserve fixed mass, rescale, select the scored set, fix masses, hash (§3.3)."""
    missing = [c.id for c in agenda.checks if c.id not in calibration]
    if missing:
        raise FreezeError(f"checks without a calibration record: {missing}")
    fmass = effective_weights(agenda, manifests)

    scored: List[str] = []
    masses: Dict[str, ConstructMasses] = {}
    for construct in CONSTRUCTS:
        m = ConstructMasses(construct=construct, fixed_mass=fmass[construct])
        phenomena = agenda.phenomena_of(construct)
        if not phenomena:
            m.absent = True
            masses[construct] = m
            continue
        m.floors_missing = not manifests.floors_available(construct) and construct != CA
        for p in phenomena:
            W = p.effective_weight or 0.0
            checks = agenda.checks_of(p.id)
            statuses = []
            for c in checks:
                rec = calibration[c.id]
                v = W * c.weight_in_phenomenon
                statuses.append(rec.status)
                if is_usable(rec.status) or is_deferred(rec.status):
                    scored.append(c.id)
                    m.planned += v
                    if rec.status == CAL_CEILING_VALIDATED:
                        m.provisional = True
                elif rec.status == CAL_NOT_APPLICABLE:
                    m.not_applicable += v
                else:
                    m.unmeasurable += v
            # §3.3: EVERY check of an essential phenomenon unmeasurable -> the segment cannot ask it
            if p.essential and statuses and all(s == CAL_UNMEASURABLE for s in statuses):
                m.essential_unmeasurable = True
        masses[construct] = m

    agenda.frozen = True
    agenda.evaluator_version = evaluator_version
    agenda.agenda_sha256 = agenda.compute_sha()
    return FrozenAgenda(agenda=agenda, calibration=dict(calibration), evaluator_version=evaluator_version,
                        agenda_sha256=agenda.agenda_sha256, scored_check_ids=scored, masses=masses,
                        fingerprints=dict(fingerprints or {}), capabilities=dict(capabilities or {}))
