"""
SkillRegistry — discovers and manages all available evaluation skills.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type

from evaluation.skills.base_skill import BaseSkill

logger = logging.getLogger(__name__)


class SkillRegistry:
    """Discovers, instantiates, and serves evaluation skills.

    Usage::

        registry = SkillRegistry()
        registry.auto_discover()

        skill = registry.get("rcc8_consistency")
        result = skill.evaluate(skill_input)
    """

    def __init__(self):
        self._skills: Dict[str, BaseSkill] = {}

    def register(self, skill_class: Type[BaseSkill]) -> None:
        """Instantiate and register a skill class."""
        skill = skill_class()
        self._skills[skill.name] = skill
        logger.debug("Registered skill: %s", skill.name)

    def register_instance(self, skill: BaseSkill) -> None:
        """Register an already-instantiated skill."""
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[BaseSkill]:
        """Get a skill by name."""
        return self._skills.get(name)

    def list_skills(self) -> List[str]:
        """Return all registered skill names."""
        return list(self._skills.keys())

    def auto_discover(self) -> None:
        """Auto-discover and register all skills from evaluation.skills."""
        from evaluation.skills import ALL_SKILLS

        for skill_cls in ALL_SKILLS:
            if skill_cls.__name__ not in [type(s).__name__ for s in self._skills.values()]:
                self.register(skill_cls)

        logger.info(
            "Auto-discovered %d skills: %s",
            len(self._skills), self.list_skills(),
        )

    def manifest(self) -> List[Dict[str, Any]]:
        """Generate the skill manifest for the LLM prompt."""
        return [skill.manifest_entry() for skill in self._skills.values()]

    def manifest_text(self) -> str:
        """Generate a human-readable manifest for inclusion in prompts."""
        lines = []
        for skill in self._skills.values():
            entry = skill.manifest_entry()
            lines.append(f"### {entry['name']}")
            lines.append(f"  {entry['description']}")
            lines.append(f"  Required tools: {', '.join(entry['required_tools'])}")
            lines.append("")
        return "\n".join(lines)
