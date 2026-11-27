"""
Axes G, H, I — logical-system scoring built on the skill sweeper.

Axis G — Core-knowledge physics (reference-free, generated video only)
    Confidence-weighted pass rates of the deterministic physics skills,
    grouped by logical system:
    - permanence_occlusion    : object_permanence, solidity_violation
    - continuity_conservation : spatiotemporal_continuity, size_constancy
    Coverage (fraction of checks that were determinate) is reported
    separately and NEVER folded into the score — a degenerate video that
    cannot even be evaluated must not score like a clean one.

Axis H — Relational logic (RCC-8)
    - internal (reference-free): rcc8_consistency pass rate on the
      generated video + CNG legality of its relation transitions. A pair
      jumping DC→NTPP without passing EC/PO is a topological teleport.
    - paired: normalised edit similarity between the run-length-compressed
      RCC-8 relation trajectories of original (post-PNR) and generated
      videos, per common object pair.

Axis I — Paired logical agreement (fidelity)
    The same enumerated checks run on both videos; the original's verdict
    acts as ground truth.
    - verdict skills: agreement rate over checks determinate in BOTH.
    - depth_ordering: pairwise-order concordance of the two front-to-back
      orderings (common labels).
    - topological_forecasting: predicted-next-relation agreement.
    - material_consistency: the skill's native cross-video score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluation.scoring.common import safe_mean
from evaluation.scoring.skill_sweeper import (
    ANSWER_SKILLS,
    VERDICT_SKILLS,
    CheckResult,
    enumerate_checks,
    normalize_facts,
    run_checks,
    run_material_consistency,
)

# Logical systems for axis G.
G_SYSTEMS = {
    "permanence_occlusion": ("object_permanence", "solidity_violation"),
    "continuity_conservation": ("spatiotemporal_continuity", "size_constancy"),
}

# RCC-8 Conceptual Neighbourhood Graph (symmetric; self-transitions legal).
_CNG_EDGES = {
    ("DC", "EC"), ("EC", "PO"), ("PO", "TPP"), ("PO", "TPPi"), ("PO", "EQ"),
    ("TPP", "NTPP"), ("TPPi", "NTPPi"), ("TPP", "EQ"), ("TPPi", "EQ"),
}
CNG_ADJACENT = frozenset(
    list(_CNG_EDGES) + [(b, a) for a, b in _CNG_EDGES]
)


def _weighted_pass_rate(results: List[CheckResult]) -> Tuple[Optional[float], float]:
    """(confidence-weighted pass rate over determinate checks, coverage)."""
    determinate = [r for r in results if r.determinate()]
    coverage = len(determinate) / len(results) if results else 0.0
    if not determinate:
        return None, coverage
    weights = np.array([max(r.confidence, 1e-3) for r in determinate])
    passes = np.array([1.0 if r.physics_verdict == "consistent" else 0.0 for r in determinate])
    return float(np.sum(weights * passes) / np.sum(weights)), coverage


# ---------------------------------------------------------------------------
# Axis G
# ---------------------------------------------------------------------------


def compute_axis_g(gen_results: Dict[str, CheckResult]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    by_skill: Dict[str, List[CheckResult]] = {}
    for r in gen_results.values():
        by_skill.setdefault(r.skill, []).append(r)

    for system, skills in G_SYSTEMS.items():
        skill_scores, skill_detail = [], {}
        total_checks = 0
        for skill in skills:
            results = by_skill.get(skill, [])
            total_checks += len(results)
            score, coverage = _weighted_pass_rate(results)
            skill_detail[skill] = {
                "pass_rate": score,
                "coverage": round(coverage, 4),
                "num_checks": len(results),
                "violations": [
                    {"check": r.check_id, "explanation": r.explanation[:200]}
                    for r in results
                    if r.determinate() and r.physics_verdict == "violated"
                ],
            }
            if score is not None:
                skill_scores.append(score)
        metrics[system] = {
            "score": safe_mean(skill_scores),
            "evidence_coverage": min((d["coverage"] for d in skill_detail.values()
                                      if d["num_checks"]), default=0.0),
            "num_checks": total_checks,
            "per_skill": skill_detail,
        }
    return metrics


# ---------------------------------------------------------------------------
# Axis H
# ---------------------------------------------------------------------------


def _relation_trajectories(facts: Dict[str, Any]) -> Dict[str, List[str]]:
    """Per pair, the run-length-compressed RCC-8 relation sequence."""
    frame_rel = facts.get("spatial_relation", {}).get("frame_relations", {}) or {}
    by_pair: Dict[str, List[Tuple[int, str]]] = {}
    for fi, rels in frame_rel.items():
        try:
            f = int(fi)
        except (TypeError, ValueError):
            continue
        for pair, rel in (rels or {}).items():
            by_pair.setdefault(pair, []).append((f, rel))
    out: Dict[str, List[str]] = {}
    for pair, seq in by_pair.items():
        seq.sort()
        compressed: List[str] = []
        for _, rel in seq:
            if not compressed or compressed[-1] != rel:
                compressed.append(rel)
        out[pair] = compressed
    return out


def _cng_legality(trajectories: Dict[str, List[str]]) -> Tuple[Optional[float], int, List[str]]:
    legal, total, violations = 0, 0, []
    for pair, traj in trajectories.items():
        for a, b in zip(traj[:-1], traj[1:]):
            total += 1
            if (a, b) in CNG_ADJACENT:
                legal += 1
            else:
                violations.append(f"{pair}: {a}->{b}")
    if total == 0:
        return None, 0, []
    return legal / total, total, violations[:20]


def _levenshtein(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def compute_axis_h(
    orig_facts: Dict[str, Any],
    gen_facts: Dict[str, Any],
    gen_results: Dict[str, CheckResult],
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}

    # -- internal: rcc8 composition consistency on the generated video ------
    rcc8_results = [r for r in gen_results.values() if r.skill == "rcc8_consistency"]
    score, coverage = _weighted_pass_rate(rcc8_results)
    metrics["rcc8_composition_consistency"] = {
        "score": score,
        "evidence_coverage": coverage,
        "coverage": round(coverage, 4),
        "num_checks": len(rcc8_results),
        "_headline": "internal",
    }

    # -- internal: CNG transition legality on the generated video -----------
    gen_traj = _relation_trajectories(gen_facts)
    legality, num_transitions, violations = _cng_legality(gen_traj)
    metrics["cng_transition_legality"] = {
        "score": legality,
        "num_transitions": num_transitions,
        "illegal_transitions": violations,
        "_headline": "internal",
    }
    if legality is None:
        # Zero RCC-8 transitions (fully static generation, or no
        # spatial-relation cache). If only the legality term dropped out,
        # H_internal would renormalise onto the composition-consistency
        # ceiling (~0.98 vs the ~0.27 legality mean) — a large composite
        # bonus for generating *nothing that moves*. With no relational
        # dynamics to judge, the internal axis has no evidence either
        # way, so drop it entirely and let the headline renormalise.
        metrics["rcc8_composition_consistency"]["score"] = None
        metrics["rcc8_composition_consistency"]["reason"] = (
            "no rcc8 transitions in generated video — internal axis "
            "dropped instead of rewarding a static generation"
        )

    # -- paired: relation-trajectory edit similarity -------------------------
    orig_traj = _relation_trajectories(orig_facts)
    sims = []
    for pair in set(orig_traj) & set(gen_traj):
        a, b = orig_traj[pair], gen_traj[pair]
        if not a or not b:
            continue
        dist = _levenshtein(a, b)
        sims.append(1.0 - dist / max(len(a), len(b)))
    metrics["rcc8_trajectory_similarity"] = {
        "score": safe_mean(sims),
        "num_pairs": len(sims),
        "_headline": "paired",
    }
    return metrics


# ---------------------------------------------------------------------------
# Axis I
# ---------------------------------------------------------------------------


def _ordering_concordance(order_a: List[str], order_b: List[str]) -> Optional[float]:
    """Fraction of concordant pairwise orderings among common labels."""
    common = [x for x in order_a if x in set(order_b)]
    if len(common) < 2:
        return None
    pos_b = {x: i for i, x in enumerate(order_b)}
    concordant, total = 0, 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            total += 1
            if pos_b[common[i]] < pos_b[common[j]]:
                concordant += 1
    return concordant / total if total else None


def compute_axis_i(
    orig_results: Dict[str, CheckResult],
    gen_results: Dict[str, CheckResult],
    orig_facts: Dict[str, Any],
    gen_facts: Dict[str, Any],
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}

    # -- verdict agreement -----------------------------------------------------
    agreements, disagreements = [], []
    for cid, ro in orig_results.items():
        rg = gen_results.get(cid)
        if rg is None or ro.skill not in VERDICT_SKILLS:
            continue
        if not (ro.determinate() and rg.determinate()):
            continue
        agree = ro.physics_verdict == rg.physics_verdict
        agreements.append(1.0 if agree else 0.0)
        if not agree:
            disagreements.append(
                {"check": cid, "orig": ro.physics_verdict, "gen": rg.physics_verdict}
            )
    metrics["verdict_agreement"] = {
        "score": safe_mean(agreements),
        "evidence_coverage": len(agreements) / max(1, sum(
            r.skill in VERDICT_SKILLS and r.determinate() for r in orig_results.values())),
        "num_compared": len(agreements),
        "disagreements": disagreements[:20],
    }

    # -- answer agreement --------------------------------------------------------
    depth_scores, topo_agreements = [], []
    for cid, ro in orig_results.items():
        rg = gen_results.get(cid)
        if rg is None or ro.execution_status != "success" or rg.execution_status != "success":
            continue
        if ro.skill == "depth_ordering" and isinstance(ro.answer, list) and isinstance(rg.answer, list):
            c = _ordering_concordance([str(x) for x in ro.answer], [str(x) for x in rg.answer])
            if c is not None:
                depth_scores.append(c)
        elif ro.skill == "topological_forecasting" and ro.answer is not None and rg.answer is not None:
            ans_o = set(ro.answer) if isinstance(ro.answer, list) else {ro.answer}
            ans_g = set(rg.answer) if isinstance(rg.answer, list) else {rg.answer}
            topo_agreements.append(1.0 if ans_o & ans_g else 0.0)
    metrics["depth_ordering_concordance"] = {
        "score": safe_mean(depth_scores),
        "num_compared": len(depth_scores),
    }
    metrics["topology_forecast_agreement"] = {
        "score": safe_mean(topo_agreements),
        "num_compared": len(topo_agreements),
    }

    # -- native paired material skill ----------------------------------------------
    mat = run_material_consistency(orig_facts, gen_facts)
    if mat is not None and mat.execution_status == "success" and isinstance(mat.answer, (int, float)):
        metrics["material_consistency"] = {
            "score": float(mat.answer),
            "verdict": mat.physics_verdict,
        }
    elif mat is not None and mat.determinate():
        metrics["material_consistency"] = {
            "score": 1.0 if mat.physics_verdict == "consistent" else 0.0,
            "verdict": mat.physics_verdict,
        }
    else:
        metrics["material_consistency"] = {"score": None}
    return metrics


# ---------------------------------------------------------------------------
# Orchestration for one video pair
# ---------------------------------------------------------------------------


def compute_ghi(
    orig_facts_raw: Dict[str, Any],
    gen_facts_raw: Dict[str, Any],
    sweep_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run the sweeper on both videos and score axes G, H and I.

    ``orig_facts_raw`` must already be sliced to the post-PNR window
    (see ``alignment.slice_facts_post_pnr``).
    """
    sweep_params = sweep_params or {}
    orig_facts = normalize_facts(orig_facts_raw)
    gen_facts = normalize_facts(gen_facts_raw)

    kwargs = {
        k: int(sweep_params[k])
        for k in ("max_pairs", "max_triples", "max_screens_per_object")
        if k in sweep_params
    }
    # One check list from the ORIGINAL (the reference defines what must be
    # tested), run against both bundles; plus gen-only checks for anything
    # the generation introduced (hallucinated entities still get physics
    # checks in G). Overlapping check_ids are executed once on the
    # generated bundle and shared between axes G/H and I.
    orig_checks = enumerate_checks(orig_facts, **kwargs)
    gen_checks = enumerate_checks(gen_facts, **kwargs)
    union_checks = {c.check_id: c for c in orig_checks}
    union_checks.update({c.check_id: c for c in gen_checks})

    orig_results = run_checks(orig_facts, orig_checks)
    gen_union = run_checks(gen_facts, list(union_checks.values()))
    gen_results_for_i = {c.check_id: gen_union[c.check_id]
                         for c in orig_checks if c.check_id in gen_union}
    gen_results_own = {c.check_id: gen_union[c.check_id]
                       for c in gen_checks if c.check_id in gen_union}

    return {
        "G": compute_axis_g(gen_results_own),
        "H": compute_axis_h(orig_facts, gen_facts, gen_results_own),
        "I": compute_axis_i(orig_results, gen_results_for_i, orig_facts, gen_facts),
        "_sweep_stats": {
            "orig_checks": len(orig_checks),
            "gen_checks": len(gen_checks),
        },
    }
