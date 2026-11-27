"""
Skill S1: Compositional Consistency Verification (CCV).

Checks whether a set of RCC-8 spatial relations between three or more
objects is logically consistent using the RCC-8 composition table.
Identifies which statement must be false if a contradiction exists.

Templates T1–T10: containment transitivity, mutual exclusion, chain
violation, symmetry trap, overlap vs disconnection, container boundary,
identity confusion, asymmetric containment, touching vs inside, frame
independence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult

# ──────────────────────────────────────────────────────────────────────
# Full RCC-8 composition table
# ──────────────────────────────────────────────────────────────────────

_ALL = frozenset(["DC", "EC", "PO", "EQ", "TPP", "NTPP", "TPPi", "NTPPi"])

RCC8_COMPOSITION: Dict[tuple, frozenset] = {
    ("DC", "DC"): _ALL, ("DC", "EC"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("DC", "PO"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("DC", "EQ"): frozenset(["DC"]), ("DC", "TPP"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("DC", "NTPP"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("DC", "TPPi"): frozenset(["DC"]), ("DC", "NTPPi"): frozenset(["DC"]),
    ("EC", "DC"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("EC", "EC"): frozenset(["DC", "EC", "PO", "TPP", "TPPi", "EQ"]),
    ("EC", "PO"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("EC", "EQ"): frozenset(["EC"]), ("EC", "TPP"): frozenset(["EC", "PO", "TPP", "NTPP"]),
    ("EC", "NTPP"): frozenset(["PO", "TPP", "NTPP"]),
    ("EC", "TPPi"): frozenset(["DC", "EC"]), ("EC", "NTPPi"): frozenset(["DC"]),
    ("PO", "DC"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("PO", "EC"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("PO", "PO"): _ALL, ("PO", "EQ"): frozenset(["PO"]),
    ("PO", "TPP"): frozenset(["PO", "TPP", "NTPP"]),
    ("PO", "NTPP"): frozenset(["PO", "TPP", "NTPP"]),
    ("PO", "TPPi"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("PO", "NTPPi"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("EQ", "DC"): frozenset(["DC"]), ("EQ", "EC"): frozenset(["EC"]),
    ("EQ", "PO"): frozenset(["PO"]), ("EQ", "EQ"): frozenset(["EQ"]),
    ("EQ", "TPP"): frozenset(["TPP"]), ("EQ", "NTPP"): frozenset(["NTPP"]),
    ("EQ", "TPPi"): frozenset(["TPPi"]), ("EQ", "NTPPi"): frozenset(["NTPPi"]),
    ("TPP", "DC"): frozenset(["DC"]), ("TPP", "EC"): frozenset(["DC", "EC"]),
    ("TPP", "PO"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("TPP", "EQ"): frozenset(["TPP"]), ("TPP", "TPP"): frozenset(["TPP", "NTPP"]),
    ("TPP", "NTPP"): frozenset(["NTPP"]),
    ("TPP", "TPPi"): frozenset(["DC", "EC", "PO", "TPP", "TPPi", "EQ"]),
    ("TPP", "NTPPi"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("NTPP", "DC"): frozenset(["DC"]), ("NTPP", "EC"): frozenset(["DC"]),
    ("NTPP", "PO"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("NTPP", "EQ"): frozenset(["NTPP"]), ("NTPP", "TPP"): frozenset(["NTPP"]),
    ("NTPP", "NTPP"): frozenset(["NTPP"]),
    ("NTPP", "TPPi"): frozenset(["DC", "EC", "PO", "TPP", "NTPP"]),
    ("NTPP", "NTPPi"): _ALL,
    ("TPPi", "DC"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("TPPi", "EC"): frozenset(["EC", "PO", "TPPi", "NTPPi"]),
    ("TPPi", "PO"): frozenset(["PO", "TPPi", "NTPPi"]),
    ("TPPi", "EQ"): frozenset(["TPPi"]),
    ("TPPi", "TPP"): frozenset(["PO", "TPP", "TPPi", "EQ"]),
    ("TPPi", "NTPP"): frozenset(["PO", "TPP", "NTPP"]),
    ("TPPi", "TPPi"): frozenset(["TPPi", "NTPPi"]),
    ("TPPi", "NTPPi"): frozenset(["NTPPi"]),
    ("NTPPi", "DC"): frozenset(["DC", "EC", "PO", "TPPi", "NTPPi"]),
    ("NTPPi", "EC"): frozenset(["PO", "TPPi", "NTPPi"]),
    ("NTPPi", "PO"): frozenset(["PO", "TPPi", "NTPPi"]),
    ("NTPPi", "EQ"): frozenset(["NTPPi"]),
    ("NTPPi", "TPP"): frozenset(["PO", "TPPi", "NTPPi"]),
    ("NTPPi", "NTPP"): _ALL,
    ("NTPPi", "TPPi"): frozenset(["NTPPi"]),
    ("NTPPi", "NTPPi"): frozenset(["NTPPi"]),
}

INVERSE_RELATION = {
    "DC": "DC", "EC": "EC", "PO": "PO", "EQ": "EQ",
    "TPP": "TPPi", "TPPi": "TPP", "NTPP": "NTPPi", "NTPPi": "NTPP",
}


def _compose(rel_ab: str, rel_bc: str) -> frozenset:
    return RCC8_COMPOSITION.get((rel_ab, rel_bc), _ALL)


class RCC8ConsistencySkill(BaseSkill):
    """S1: validates compositional consistency of RCC-8 relations."""

    @property
    def name(self) -> str:
        return "rcc8_consistency"

    @property
    def description(self) -> str:
        return (
            "Checks whether a set of stated RCC-8 relations among three "
            "or more objects is logically consistent using the RCC-8 "
            "composition table. Identifies which statement must be false "
            "if a contradiction exists."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation", "scene_graph_builder"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "statements" not in params:
            raise KeyError("Required parameter 'statements' is missing from skill input.")
        statements = params["statements"]

        if len(statements) < 3:
            raise ValueError("Need at least 3 statements, got %d." % len(statements))

        # Try to enrich statements from tool-observed relations
        observed = skill_input.facts.get("spatial_relation", {}).get("pairwise", {})

        rel_map: Dict[tuple, str] = {}
        for s in statements:
            rel_map[(s["subject"], s["object"])] = s["relation"]
            rel_map[(s["object"], s["subject"])] = INVERSE_RELATION.get(
                s["relation"], s["relation"]
            )

        violations = []
        for candidate in statements:
            others = [s for s in statements if s["label"] != candidate["label"]]
            for i, s1 in enumerate(others):
                for s2 in others[i + 1:]:
                    composed_ac = self._check_composition(s1, s2, candidate, rel_map)
                    if composed_ac is not None:
                        claimed = candidate["relation"]
                        if claimed not in composed_ac:
                            violations.append({
                                "violating": candidate["label"],
                                "claimed": claimed,
                                "valid_set": sorted(composed_ac),
                                "via": [s1["label"], s2["label"]],
                            })

        cross_check = {}
        for s in statements:
            key = f"{s['subject']}__{s['object']}"
            if key in observed:
                cross_check[s["label"]] = {
                    "claimed": s["relation"],
                    "observed": observed[key],
                    "match": s["relation"] == observed[key],
                }

        if violations:
            v = violations[0]
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="violated",
                answer=f"Statement {v['violating']}",
                explanation=(
                    f"Statement {v['violating']} claims '{v['claimed']}', "
                    f"but composition yields valid set {v['valid_set']}."
                ),
                confidence=1.0,
                evidence={"violations": violations, "cross_check": cross_check},
            )
        else:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer="All statements consistent",
                explanation="No RCC-8 composition violation found.",
                confidence=0.9,
                evidence={"cross_check": cross_check},
            )

    @staticmethod
    def _check_composition(s1, s2, candidate, rel_map):
        subj_c, obj_c = candidate["subject"], candidate["object"]
        if s1["object"] == s2["subject"]:
            if s1["subject"] == subj_c and s2["object"] == obj_c:
                return _compose(s1["relation"], s2["relation"])
        if s2["object"] == s1["subject"]:
            if s2["subject"] == subj_c and s1["object"] == obj_c:
                return _compose(s2["relation"], s1["relation"])
        return None
