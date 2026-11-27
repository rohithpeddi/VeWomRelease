"""
ToolRegistry — discovers and manages all available perception tools.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type

from evaluation.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Discovers, instantiates, and serves perception tools.

    Usage::

        registry = ToolRegistry()
        registry.register(ObjectDetectorTool)
        registry.auto_discover()  # import all from evaluation.tools

        tool = registry.get("object_detector")
        result = tool.run("video.mp4")
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool_class: Type[BaseTool], **kwargs) -> None:
        """Instantiate and register a tool class."""
        tool = tool_class(**kwargs)
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)

    def register_instance(self, tool: BaseTool) -> None:
        """Register an already-instantiated tool."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def auto_discover(self, **kwargs) -> None:
        """Auto-discover and register all tools from evaluation.tools."""
        from evaluation.tools import ALL_TOOLS

        for tool_cls in ALL_TOOLS:
            if tool_cls.__name__ not in [type(t).__name__ for t in self._tools.values()]:
                self.register(tool_cls, **kwargs)

        logger.info("Auto-discovered %d tools: %s", len(self._tools), self.list_tools())

    def manifest(self) -> List[Dict[str, Any]]:
        """Generate the tool manifest for the LLM prompt."""
        return [tool.manifest_entry() for tool in self._tools.values()]

    def manifest_text(self) -> str:
        """Generate a human-readable manifest for inclusion in prompts."""
        lines = []
        for tool in self._tools.values():
            entry = tool.manifest_entry()
            lines.append(f"### {entry['name']}")
            lines.append(f"  {entry['description']}")
            if entry.get("depends_on"):
                lines.append(f"  Depends on: {', '.join(entry['depends_on'])}")
            lines.append("")
        return "\n".join(lines)
