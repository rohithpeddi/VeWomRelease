"""
Skill S2: Missing Link Inference (Transitive Closure).

Given a chain of RCC-8 relations (A→B →B→C → … ), compose them to
infer the relation between the endpoints using the RCC-8 composition table.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult
from evaluation.skills.rcc8_consistency import RCC8_COMPOSITION, _ALL


class RCC8TransitiveClosureSkill(BaseSkill):
    """S2: compose a chain of RCC-8 relations."""

    @property
    def name(self) -> str:
        return "rcc8_transitive_closure"

    @property
    def description(self) -> str:
        return (
            "Given a chain of pairwise RCC-8 relations, compose them "
            "via the RCC-8 composition table to infer the relation "
            "between the first and last objects."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "chain" not in params:
            raise KeyError("Required parameter 'chain' is missing from skill input.")
        chain = params["chain"]

        if len(chain) < 2:
            raise ValueError("Need at least 2 links in the chain, got %d." % len(chain))

        # Enrich with observed relations if available
        observed = skill_input.facts.get("spatial_relation", {}).get("pairwise", {})

        # Compose the chain
        current = frozenset([chain[0]["relation"]])
        for i in range(1, len(chain)):
            next_rel = chain[i]["relation"]
            new_set = frozenset()
            for r in current:
                new_set |= RCC8_COMPOSITION.get((r, next_rel), _ALL)
            current = new_set

        if len(current) == 1:
            answer = next(iter(current))
            explanation = (
                f"The composition of "
                + " → ".join(c["relation"] for c in chain)
                + f" yields exactly one valid relation: "
                + {
                    "NTPP": "strictly inside",
                    "NTPPi": "strictly contains",
                    "TPP": "tangentially inside",
                    "TPPi": "tangentially contains",
                    "PO": "partially overlapping",
                    "EC": "externally connected (touching)",
                    "DC": "disconnected",
                    "EQ": "equal",
                }.get(answer, answer)
                + "."
            )
        else:
            answer = sorted(current)
            explanation = (
                f"The chain admits multiple valid relations: {answer}."
            )

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent",
            answer=answer,
            explanation=explanation,
            confidence=1.0,
            evidence={
                "chain": chain,
                "result_set": sorted(current),
            },
        )
