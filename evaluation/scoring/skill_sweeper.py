"""
Skill sweeper — exhaustive, question-free execution of the logical skills.

The skills in ``evaluation/skills`` normally run inside the LLM-orchestrated
QA pipeline (``run_evaluation``), which extracts parameters from natural-
language questions. For scoring we instead enumerate every applicable check
directly from the cached tool outputs:

- every tracked object      → spatiotemporal_continuity, size_constancy,
                              object_permanence (when occluded)
- every occlusion event     → solidity_violation (object, candidate screen)
- every related object pair → topological_forecasting, viewpoint_disambiguation
- relation triples          → rcc8_consistency
- all depth-visible labels  → depth_ordering (single answer-mode check)
- object materials          → material_consistency (paired mode only)

Fact bundles are normalised to bare-label keys first (tool caches key
objects as ``label``, ``label_detIdx`` or ``label#N`` depending on the
tool), so identical checks are generated for both videos of a pair —
a prerequisite for the paired-agreement axis (I).
"""

from __future__ import annotations

import copy
import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evaluation.scoring import cache_io
from evaluation.scoring.common import (
    bbox_iou,
    is_degenerate_pair_key,
    norm_label,
    norm_pair_rel,
    rekey_by_label,
)
from evaluation.skills import (
    DepthOrderingSkill,
    MaterialConsistencySkill,
    ObjectPermanenceSkill,
    RCC8ConsistencySkill,
    SizeConstancySkill,
    SolidityViolationSkill,
    SpatiotemporalContinuitySkill,
    TopologicalForecastingSkill,
    ViewpointDisambiguationSkill,
    SkillInput,
)

logger = logging.getLogger(__name__)

# Tools whose caches feed the sweeper.
SWEEP_TOOLS = (
    "object_detector",
    "object_tracker",
    "point_tracker",
    "optical_flow_estimator",
    "depth_estimator",
    "spatial_relation",
    "contact_detector",
    "motion_estimator",
    "material_classifier",
    "scene_graph_builder",
)

_SKILLS = {
    "object_permanence": ObjectPermanenceSkill(),
    "spatiotemporal_continuity": SpatiotemporalContinuitySkill(),
    "size_constancy": SizeConstancySkill(),
    "solidity_violation": SolidityViolationSkill(),
    "depth_ordering": DepthOrderingSkill(),
    "topological_forecasting": TopologicalForecastingSkill(),
    "rcc8_consistency": RCC8ConsistencySkill(),
    "viewpoint_disambiguation": ViewpointDisambiguationSkill(),
    "material_consistency": MaterialConsistencySkill(),
}

# Skills whose physics_verdict is the signal (vs answer-mode skills).
VERDICT_SKILLS = (
    "object_permanence",
    "spatiotemporal_continuity",
    "size_constancy",
    "solidity_violation",
    "rcc8_consistency",
)
ANSWER_SKILLS = ("depth_ordering", "topological_forecasting")


@dataclass
class Check:
    check_id: str
    skill: str
    parameters: Dict[str, Any]


@dataclass
class CheckResult:
    check_id: str
    skill: str
    parameters: Dict[str, Any]
    execution_status: str
    physics_verdict: str
    answer: Any = None
    confidence: float = 0.0
    explanation: str = ""

    def determinate(self) -> bool:
        return (
            self.execution_status == "success"
            and self.physics_verdict in ("consistent", "violated")
        )


# ---------------------------------------------------------------------------
# Fact loading & normalisation
# ---------------------------------------------------------------------------


def load_facts(video_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load the sweep tool caches for one video (missing tools → {})."""
    return {tool: cache_io.load_tool_data(video_dir, tool) for tool in SWEEP_TOOLS}


def _norm_pair(key: str) -> str:
    parts = key.split("__")
    if len(parts) != 2:
        return norm_label(key)
    a, b = norm_label(parts[0]), norm_label(parts[1])
    return f"{a}__{b}" if a <= b else f"{b}__{a}"


def _norm_rel_map(rels: Dict[str, str]) -> Dict[str, str]:
    """Normalise a {pair_key: rcc8_code} map, inverting flipped codes.

    Degenerate keys (two distinct instances collapsing onto one bare
    label, cup_0__cup_1 → cup__cup) are dropped — they are self-pairs
    with no cross-video correspondence.
    """
    out: Dict[str, str] = {}
    for k, v in (rels or {}).items():
        if is_degenerate_pair_key(k):
            continue
        key, rel = norm_pair_rel(k, v)
        out.setdefault(key, rel)
    return out


def normalize_facts(facts: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Re-key object/pair-keyed structures to bare labels (first wins)."""
    out: Dict[str, Dict[str, Any]] = {}
    for tool, data in facts.items():
        if not isinstance(data, dict):
            out[tool] = data
            continue
        data = dict(data)
        if tool == "depth_estimator":
            frames = {}
            for fi, info in (data.get("frame_depths", {}) or {}).items():
                od = {}
                for key, entry in (info.get("object_depths", {}) or {}).items():
                    od.setdefault(norm_label(key), entry)
                frames[fi] = {**info, "object_depths": od}
            data["frame_depths"] = frames
        elif tool == "spatial_relation":
            data["frame_relations"] = {
                fi: _norm_rel_map(rels)
                for fi, rels in (data.get("frame_relations", {}) or {}).items()
            }
            data["pairwise"] = _norm_rel_map(data.get("pairwise", {}) or {})
        elif tool == "contact_detector":
            data["frame_contacts"] = {
                fi: {_norm_pair(k): v for k, v in (fc or {}).items()
                     if not is_degenerate_pair_key(k)}
                for fi, fc in (data.get("frame_contacts", {}) or {}).items()
            }
            data["contact_events"] = [
                {**ev, "pair": [norm_label(p) for p in ev.get("pair", [])]}
                for ev in (data.get("contact_events", []) or [])
                if not (
                    len(ev.get("pair", [])) == 2
                    and norm_label(ev["pair"][0]) == norm_label(ev["pair"][1])
                )
            ]
        elif tool == "point_tracker":
            data["object_tracks"] = rekey_by_label(data.get("object_tracks", {}) or {})
        elif tool == "optical_flow_estimator":
            data["object_flows"] = rekey_by_label(data.get("object_flows", {}) or {})
        elif tool == "motion_estimator":
            data["object_motion"] = rekey_by_label(data.get("object_motion", {}) or {})
        elif tool == "material_classifier":
            data["object_materials"] = rekey_by_label(data.get("object_materials", {}) or {})
        elif tool == "object_tracker":
            tracks = {}
            for tid, tr in (data.get("tracks", {}) or {}).items():
                tr = dict(tr)
                tr["label"] = norm_label(tr.get("label", tid))
                tracks[tid] = tr
            data["tracks"] = tracks
        elif tool == "object_detector":
            frames = {}
            for fi, dets in (data.get("frame_detections", {}) or {}).items():
                frames[fi] = [
                    {**d, "label": norm_label(d.get("label", ""))} for d in (dets or [])
                ]
            data["frame_detections"] = frames
            data["unique_objects"] = sorted(
                {norm_label(u) for u in (data.get("unique_objects", []) or [])}
            )
        out[tool] = data
    return out


# ---------------------------------------------------------------------------
# Check enumeration
# ---------------------------------------------------------------------------


def _tracked_labels(facts: Dict[str, Any]) -> List[str]:
    labels = []
    for tr in (facts.get("object_tracker", {}).get("tracks", {}) or {}).values():
        lbl = tr.get("label", "")
        if lbl and lbl not in labels:
            labels.append(lbl)
    return labels


def _depth_labels(facts: Dict[str, Any]) -> List[str]:
    labels: List[str] = []
    for info in (facts.get("depth_estimator", {}).get("frame_depths", {}) or {}).values():
        for lbl in (info.get("object_depths", {}) or {}):
            if lbl not in labels:
                labels.append(lbl)
    return labels


def _occluded_tracks(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for tr in (facts.get("object_tracker", {}).get("tracks", {}) or {}).values():
        if tr.get("frames_occluded"):
            out.append(tr)
    return out


def _screen_candidates(
    facts: Dict[str, Any], track: Dict[str, Any], max_screens: int
) -> List[str]:
    """Labels whose detection overlaps the track's last visible bbox."""
    vis_pts = [p for p in track.get("trajectory", []) if p.get("visible") and p.get("bbox")]
    if not vis_pts:
        return []
    last = vis_pts[-1]
    frame_dets = (
        facts.get("object_detector", {}).get("frame_detections", {}) or {}
    ).get(str(last.get("frame", 0)), [])
    scored = []
    for det in frame_dets:
        lbl = det.get("label", "")
        if not lbl or lbl == track.get("label") or not det.get("bbox_2d"):
            continue
        iou = bbox_iou(last["bbox"], det["bbox_2d"])
        if iou > 0.0:
            scored.append((iou, lbl))
    scored.sort(reverse=True)
    seen, out = set(), []
    for _, lbl in scored:
        if lbl not in seen:
            seen.add(lbl)
            out.append(lbl)
        if len(out) >= max_screens:
            break
    return out


def enumerate_checks(
    facts: Dict[str, Any],
    max_pairs: int = 40,
    max_triples: int = 30,
    max_screens_per_object: int = 2,
) -> List[Check]:
    """Enumerate every auto-instantiable skill check from a fact bundle."""
    checks: List[Check] = []

    for lbl in _tracked_labels(facts):
        checks.append(Check(f"continuity::{lbl}", "spatiotemporal_continuity", {"object": lbl}))

    depth_labels = _depth_labels(facts)
    for lbl in depth_labels:
        checks.append(Check(f"size_constancy::{lbl}", "size_constancy", {"object": lbl}))

    for tr in _occluded_tracks(facts):
        lbl = tr.get("label", "")
        checks.append(
            Check(f"permanence::{lbl}", "object_permanence", {"object": lbl, "occluder": ""})
        )
        for screen in _screen_candidates(facts, tr, max_screens_per_object):
            checks.append(
                Check(
                    f"solidity::{lbl}::{screen}",
                    "solidity_violation",
                    {"object": lbl, "screen": screen},
                )
            )

    if len(depth_labels) >= 2:
        checks.append(Check("depth_ordering::all", "depth_ordering", {"objects": depth_labels}))

    # Pair keys: union over all frames of the relation graph.
    all_pairs = set()
    for rels in (facts.get("spatial_relation", {}).get("frame_relations", {}) or {}).values():
        all_pairs.update(rels.keys())
    pair_keys = sorted(all_pairs)[:max_pairs]
    for key in pair_keys:
        parts = key.split("__")
        if len(parts) != 2 or parts[0] == parts[1]:
            continue
        checks.append(
            Check(
                f"topology::{key}",
                "topological_forecasting",
                {"relation_trajectory": [], "object_a": parts[0], "object_b": parts[1]},
            )
        )

    contact_pairs = set()
    for fc in (facts.get("contact_detector", {}).get("frame_contacts", {}) or {}).values():
        contact_pairs.update(fc.keys())
    for key in sorted(contact_pairs)[:max_pairs]:
        parts = key.split("__")
        if len(parts) != 2 or parts[0] == parts[1]:
            continue
        checks.append(
            Check(
                f"viewpoint::{key}",
                "viewpoint_disambiguation",
                {"object_a": parts[0], "object_b": parts[1]},
            )
        )

    # RCC-8 triples from the pairwise mode relations.
    pairwise = facts.get("spatial_relation", {}).get("pairwise", {}) or {}
    directed = {}
    objects = set()
    for key, rel in pairwise.items():
        parts = key.split("__")
        if len(parts) != 2 or parts[0] == parts[1]:
            continue
        directed[(parts[0], parts[1])] = rel
        objects.update(parts)
    triples = []
    for a, b, c in itertools.combinations(sorted(objects), 3):
        stmts = []
        for x, y in ((a, b), (b, c), (a, c)):
            if (x, y) in directed:
                stmts.append({"label": f"{x}->{y}", "subject": x, "object": y,
                              "relation": directed[(x, y)]})
        if len(stmts) == 3:
            triples.append((f"{a}|{b}|{c}", stmts))
        if len(triples) >= max_triples:
            break
    for tid, stmts in triples:
        checks.append(Check(f"rcc8::{tid}", "rcc8_consistency", {"statements": stmts}))

    return checks


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def run_checks(
    facts: Dict[str, Any], checks: List[Check]
) -> Dict[str, CheckResult]:
    """Run checks against a fact bundle; exceptions become error results."""
    results: Dict[str, CheckResult] = {}
    for check in checks:
        skill = _SKILLS.get(check.skill)
        if skill is None:
            continue
        # Deep-copy parameters: some skills mutate them in place (e.g.
        # topological_forecasting appends the derived trajectory), and the
        # same Check objects are reused against both videos of a pair.
        skill_input = SkillInput(
            question=f"[sweeper] {check.check_id}",
            template_id="sweep",
            facts=facts,
            parameters=copy.deepcopy(check.parameters),
        )
        try:
            res = skill.evaluate(skill_input)
            results[check.check_id] = CheckResult(
                check_id=check.check_id,
                skill=check.skill,
                parameters=check.parameters,
                execution_status=res.execution_status,
                physics_verdict=res.physics_verdict,
                answer=res.answer,
                confidence=float(res.confidence or 0.0),
                explanation=res.explanation,
            )
        except Exception as e:
            results[check.check_id] = CheckResult(
                check_id=check.check_id,
                skill=check.skill,
                parameters=check.parameters,
                execution_status="error",
                physics_verdict="indeterminate",
                explanation=f"{type(e).__name__}: {e}",
            )
    return results


def run_material_consistency(
    orig_facts: Dict[str, Any], gen_facts: Dict[str, Any]
) -> Optional[CheckResult]:
    """Run the natively-paired material_consistency skill.

    Convention (orchestrator.py): generated facts keep plain tool-name keys;
    original ("ground truth") facts get the ``_gt`` suffix.
    """
    gen_mats = gen_facts.get("material_classifier", {}).get("object_materials", {}) or {}
    orig_mats = orig_facts.get("material_classifier", {}).get("object_materials", {}) or {}
    objects = sorted(set(gen_mats) & set(orig_mats))
    if not objects:
        return None
    merged = dict(gen_facts)
    for tool, data in orig_facts.items():
        merged[f"{tool}_gt"] = data
    check = Check(
        "material::all", "material_consistency", {"objects": objects, "property": "all"}
    )
    return run_checks(merged, [check]).get("material::all")
