"""
Pairwise comparison outcomes on construct intervals (§5.3): mutually
exclusive win / loss / tie / abstain. Uncertainty is never read as equality.
"""

from __future__ import annotations

from typing import Dict, Optional

from evaluation.agentic.schema import ConstructScore

A_WINS = "A"
B_WINS = "B"
TIE = "tie"
ABSTAIN_COVERAGE = "abstain_coverage"
ABSTAIN_UNCERTAINTY = "abstain_uncertainty"
OUTCOMES = (A_WINS, B_WINS, TIE, ABSTAIN_COVERAGE, ABSTAIN_UNCERTAINTY)


def compare(a: ConstructScore, b: ConstructScore, jnd: float, min_coverage: float = 0.8,
            min_jnd: float = 0.01) -> str:
    """Evaluated in order; exactly one rule fires."""
    jnd = max(float(jnd), float(min_jnd))
    if a.absent or b.absent or a.interval is None or b.interval is None:
        return ABSTAIN_COVERAGE
    if (a.coverage or 0.0) < min_coverage or (b.coverage or 0.0) < min_coverage:
        return ABSTAIN_COVERAGE
    if a.provisional != b.provisional:
        return ABSTAIN_COVERAGE
    # calibration-gap rows never compare (review-2 finding 5)
    for cs in (a, b):
        if cs.pass_blocked or cs.essential_unmeasurable or cs.no_evidence:
            return ABSTAIN_COVERAGE
    la, ua = a.interval
    lb, ub = b.interval
    if la > ub + jnd:
        return A_WINS
    if lb > ua + jnd:
        return B_WINS
    if (ua - lb) <= jnd and (ub - la) <= jnd:
        return TIE
    return ABSTAIN_UNCERTAINTY


def compare_all(a: Dict[str, ConstructScore], b: Dict[str, ConstructScore],
                jnd_by_construct: Dict[str, float], min_coverage: float = 0.8) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for construct in sorted(set(a) | set(b)):
        if construct not in a or construct not in b:
            out[construct] = ABSTAIN_COVERAGE
            continue
        out[construct] = compare(a[construct], b[construct], jnd_by_construct.get(construct, 0.01), min_coverage)
    return out
