"""
BaseSkill — abstract interface for all logical validation skills.

Every skill receives structured facts (from tools) and template parameters
(from the orchestrator) and applies deterministic logic to produce a verdict.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SkillInput:
    """Facts assembled by the orchestrator from tool outputs.

    Attributes:
        question:   The natural-language question being evaluated.
        template_id: Template identifier, e.g. ``"S1_T3"``.
        facts:      Tool-extracted facts keyed by tool name.
        parameters: Slot values extracted from the question
                    (object names, relations, timestamps, etc.).
    """

    question: str
    template_id: str
    facts: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillResult:
    """Verdict from a skill evaluation.

    Uses **two separate verdict fields** to distinguish "did the skill
    run successfully?" from "does the video pass the physical test?":

    - ``execution_status``: ``"success"`` | ``"error"`` | ``"insufficient_data"``
    - ``physics_verdict``: ``"consistent"`` | ``"violated"`` | ``"indeterminate"``

    Attributes:
        skill_name:       Identifier of the skill that produced this result.
        execution_status: Whether the skill executed successfully.
        physics_verdict:  Whether the video passes the physical test.
        answer:           The computed answer (str, bool, number, etc.).
        explanation:      Human-readable reasoning trace.
        confidence:       Confidence in [0, 1].
        evidence:         Supporting data (JSON-serialisable).
    """

    skill_name: str
    execution_status: str  # "success" | "error" | "insufficient_data"
    physics_verdict: str   # "consistent" | "violated" | "indeterminate"
    answer: Any = None
    explanation: str = ""
    confidence: float = 1.0
    evidence: Dict[str, Any] = field(default_factory=dict)


class BaseSkill(ABC):
    """Abstract base for all logical validation skills.

    Subclasses must implement :pyattr:`name`, :pyattr:`description`,
    :pyattr:`required_tools`, and :pymeth:`evaluate`.
    """

    # ------------------------------------------------------------------
    # Abstract properties
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique skill identifier."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Natural-language description for the LLM skill manifest."""
        ...

    @property
    @abstractmethod
    def required_tools(self) -> List[str]:
        """List of tool names whose outputs this skill requires."""
        ...

    @property
    def supported_templates(self) -> Optional[List[str]]:
        """Optional list of template IDs this skill handles.

        Return ``None`` to indicate all templates are accepted.
        """
        return None

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------
    @abstractmethod
    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        """Run the deterministic logical validation.

        Implementations should:

        1. Read structured facts from ``skill_input.facts``.
        2. Apply deterministic logic (lookup tables, thresholds,
           graph traversals, etc.).
        3. Return a :class:`SkillResult` with clear execution_status
           and physics_verdict.
        """
        ...

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------
    def insufficient_data(self, explanation: str = "Insufficient data") -> SkillResult:
        """Helper to build an insufficient-data result."""
        return SkillResult(
            skill_name=self.name,
            execution_status="insufficient_data",
            physics_verdict="indeterminate",
            answer=None,
            explanation=explanation,
            confidence=0.0,
        )

    def summarize_evidence(self, facts: Dict[str, Any]) -> str:
        """Convert tool facts into a human-readable text summary.

        Used by ``run_compare.py`` for hierarchical text comparison
        between original and composite videos.

        The default implementation returns a JSON dump of the relevant
        tool facts. Subclasses should override with skill-specific
        natural-language summaries.

        Parameters
        ----------
        facts : dict
            Tool-extracted facts keyed by tool name.

        Returns
        -------
        str
            Structured text summary of the evidence.
        """
        relevant = {
            k: v for k, v in facts.items() if k in self.required_tools
        }
        return json.dumps(relevant, indent=2, default=str)

    # ------------------------------------------------------------------
    # Manifest (used by the orchestrator to build the LLM prompt)
    # ------------------------------------------------------------------
    def manifest_entry(self) -> Dict[str, Any]:
        """Return a JSON-serialisable description for the skill registry."""
        entry: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "required_tools": self.required_tools,
        }
        if self.supported_templates is not None:
            entry["supported_templates"] = self.supported_templates
        return entry
