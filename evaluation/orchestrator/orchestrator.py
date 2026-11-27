"""
Orchestrator — the main agentic loop.

Uses a configurable LLM (Qwen 3.6, Kimi K2.6, or Qwen 2.5 VL) to
map natural-language questions to tool invocations and skill
evaluations, then compares verdicts between the original and
generated video.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from configs import get_orchestrator_config

from evaluation.orchestrator.program_parser import EvaluationPlan, parse_qwen_output
from evaluation.orchestrator.prompt_templates import (
    build_system_prompt,
    format_few_shot_examples,
)
from evaluation.orchestrator.skill_registry import SkillRegistry
from evaluation.orchestrator.tool_registry import ToolRegistry
from evaluation.skills.base_skill import SkillInput, SkillResult

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of evaluating one question on one or two videos.

    Attributes:
        question:         The benchmark question.
        plan:             The plan synthesised by Qwen.
        verdict_original: Skill verdict on the original video.
        verdict_generated: Skill verdict on the generated video.
        consistent:       Whether both verdicts agree (None if single-video).
        facts_original:   Raw tool facts from the original video.
        facts_generated:  Raw tool facts from the generated video.
    """

    question: str = ""
    plan: Optional[EvaluationPlan] = None
    verdict_original: Optional[SkillResult] = None
    verdict_generated: Optional[SkillResult] = None
    consistent: Optional[bool] = None
    facts_original: Dict[str, Any] = field(default_factory=dict)
    facts_generated: Dict[str, Any] = field(default_factory=dict)


def _compare_verdicts(
    original: SkillResult,
    generated: SkillResult,
) -> Optional[bool]:
    """Compare two verdicts with proper handling of failures.

    Returns True/False only when BOTH sides produced a determinate
    verdict. A tool failure or an indeterminate verdict is MISSING
    EVIDENCE, not disagreement — returning False for it would count
    every perception-tool failure as a model inconsistency. ``None``
    propagates to ``EvaluationResult.consistent`` and is aggregated as
    "skipped" (see run_evaluation summary counters), leaving the
    consistent/divergent rates conditioned on evaluable questions.
    """
    if original.execution_status != "success" or generated.execution_status != "success":
        return None

    if (original.physics_verdict == "indeterminate"
            or generated.physics_verdict == "indeterminate"):
        return None

    # Both succeeded and have definite verdicts — compare
    return (
        original.physics_verdict == generated.physics_verdict
        and original.answer == generated.answer
    )


class Orchestrator:
    """Agentic evaluation loop.

    1. Receives a (question, video_pair) input
    2. Uses a configurable LLM to classify → plan → route
    3. Invokes tools on both videos to gather facts
    4. Passes facts to the skill for deterministic evaluation
    5. Compares verdicts between original and generated video

    Parameters
    ----------
    llm_model : optional
        Any object with a ``generate_text()`` method (duck-typed).
        Supported implementations: ``Qwen36Model``, ``KimiK26Model``,
        ``Qwen25VLOrchestrator``.
        If ``None``, the orchestrator runs in planning-only mode
        (useful for testing with pre-computed plans).
    tool_registry : ToolRegistry
    skill_registry : SkillRegistry
    """

    def __init__(
        self,
        llm_model=None,
        tool_registry: Optional[ToolRegistry] = None,
        skill_registry: Optional[SkillRegistry] = None,
    ):
        self.llm = llm_model
        if tool_registry is None:
            raise ValueError(
                "Orchestrator requires an explicit ToolRegistry. "
                "Got tool_registry=None."
            )
        if skill_registry is None:
            raise ValueError(
                "Orchestrator requires an explicit SkillRegistry. "
                "Got skill_registry=None."
            )
        self.tools = tool_registry
        self.skills = skill_registry

        # Orchestrator LLM config (model name, thinking, tokens, preset)
        self._orch_config = get_orchestrator_config()

        # Precomputed fact bundles per video (video_path → {tool_name: data})
        self._precomputed: Dict[str, Dict[str, Any]] = {}

        # Build the system prompt once
        self._system_prompt = build_system_prompt(
            self.tools.manifest_text(),
            self.skills.manifest_text(),
        )
        self._few_shot = format_few_shot_examples()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def precompute_tools(
        self,
        video_path: str,
        tool_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run all (or specified) tools on a video upfront.

        Results are cached both on disk (via tool caching) and in memory
        (via ``self._precomputed``) so that subsequent skill evaluations
        can draw from a complete, reproducible fact bundle.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        tool_names : list[str], optional
            Subset of tools to run. If None, run all registered tools.

        Returns
        -------
        dict
            ``{tool_name: tool_result.data}``
        """
        names = tool_names or self.tools.list_tools()

        # Resolve dependency order
        ordered = self._resolve_tool_dependencies(names)

        facts: Dict[str, Any] = {}
        for name in ordered:
            tool = self.tools.get(name)
            if tool is None:
                logger.warning("Tool '%s' not found — skipping.", name)
                continue
            try:
                result = tool.run(video_path)
                facts[name] = result.data
            except Exception as e:
                logger.error("Tool '%s' failed during precompute: %s", name, e)
                facts[name] = {"error": str(e)}

        self._precomputed[video_path] = facts
        logger.info(
            "Precomputed %d tools for %s: %s",
            len(facts), video_path, list(facts.keys()),
        )
        return facts

    def evaluate(
        self,
        question: str,
        original_video: str,
        generated_video: Optional[str] = None,
        plan: Optional[EvaluationPlan] = None,
    ) -> EvaluationResult:
        """Evaluate a single benchmark question.

        Parameters
        ----------
        question : str
            The natural-language benchmark question.
        original_video : str
            Path to the original (ground-truth) video.
        generated_video : str, optional
            Path to the generated video. If provided, both videos are
            evaluated and their verdicts are compared.
        plan : EvaluationPlan, optional
            Pre-computed plan (bypasses Qwen synthesis). Useful for
            testing or when running in batch mode.

        Returns
        -------
        EvaluationResult
        """
        result = EvaluationResult(question=question)

        # Step 1: Synthesise or use pre-computed plan
        if plan is None:
            plan = self._synthesise_plan(question)
        result.plan = plan

        if not plan.skill_name:
            logger.warning("Plan has no skill_name — cannot evaluate.")
            return result

        skill = self.skills.get(plan.skill_name)
        if skill is None:
            logger.error("Skill '%s' not found in registry.", plan.skill_name)
            return result

        # Step 2: Gather facts for original video
        facts_orig = self._get_facts(original_video, plan)
        result.facts_original = facts_orig

        # Step 3: Run skill on original video
        skill_input_orig = SkillInput(
            question=question,
            template_id=f"{plan.task_id}_{plan.template_id}",
            facts=facts_orig,
            parameters=plan.slot_values,
        )
        result.verdict_original = skill.evaluate(skill_input_orig)
        logger.info(
            "Original: exec=%s physics=%s answer=%s",
            result.verdict_original.execution_status,
            result.verdict_original.physics_verdict,
            result.verdict_original.answer,
        )

        # Step 4: If generated video provided, evaluate it too
        if generated_video:
            facts_gen = self._get_facts(generated_video, plan)
            result.facts_generated = facts_gen

            # Special handling for cross-video skills (e.g., D1 material)
            if plan.skill_name == "material_consistency":
                # D1 needs facts from BOTH videos in one SkillInput
                merged_facts = dict(facts_gen)
                # Inject original facts under "_gt" suffix keys
                for tool_name, data in facts_orig.items():
                    merged_facts[f"{tool_name}_gt"] = data

                skill_input_gen = SkillInput(
                    question=question,
                    template_id=f"{plan.task_id}_{plan.template_id}",
                    facts=merged_facts,
                    parameters=plan.slot_values,
                )
            else:
                skill_input_gen = SkillInput(
                    question=question,
                    template_id=f"{plan.task_id}_{plan.template_id}",
                    facts=facts_gen,
                    parameters=plan.slot_values,
                )

            result.verdict_generated = skill.evaluate(skill_input_gen)
            logger.info(
                "Generated: exec=%s physics=%s answer=%s",
                result.verdict_generated.execution_status,
                result.verdict_generated.physics_verdict,
                result.verdict_generated.answer,
            )

            # Step 5: Compare with proper failure handling
            result.consistent = _compare_verdicts(
                result.verdict_original, result.verdict_generated,
            )
            logger.info("Consistent: %s", result.consistent)

        return result

    def evaluate_batch(
        self,
        questions: List[str],
        original_video: str,
        generated_video: Optional[str] = None,
    ) -> List[EvaluationResult]:
        """Evaluate a batch of questions on the same video pair."""
        return [
            self.evaluate(q, original_video, generated_video)
            for q in questions
        ]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_facts(
        self, video_path: str, plan: EvaluationPlan,
    ) -> Dict[str, Any]:
        """Get facts for a video, preferring precomputed bundles.

        Falls back to on-demand tool execution if no precomputed
        bundle exists.
        """
        if video_path in self._precomputed:
            return self._precomputed[video_path]
        return self._execute_tools(video_path, plan)

    def _synthesise_plan(self, question: str) -> EvaluationPlan:
        """Use the configured LLM to generate an evaluation plan."""
        if self.llm is None:
            logger.warning(
                "No LLM loaded — returning empty plan. "
                "Configure orchestrator.model in configs/evaluation.yaml."
            )
            return EvaluationPlan()

        prompt = (
            f"{self._few_shot}\n\n"
            f"Now process this question:\n\n"
            f"**Question:** {question}\n\n"
            f"Respond with the JSON plan."
        )

        raw_output = self.llm.generate_text(
            prompt=prompt,
            system_prompt=self._system_prompt,
            enable_thinking=self._orch_config["enable_thinking"],
            max_new_tokens=self._orch_config["max_new_tokens"],
            preset=self._orch_config["preset"],
        )

        return parse_qwen_output(raw_output)

    def _execute_tools(
        self, video_path: str, plan: EvaluationPlan,
    ) -> Dict[str, Any]:
        """Execute planned tool calls with dependency resolution."""
        facts: Dict[str, Any] = {}

        # Collect all tool names from the plan
        planned_names = [tc.name for tc in plan.tool_calls]

        # Resolve dependencies: if spatial_relation depends on
        # object_detector, add object_detector if missing
        all_names = self._resolve_tool_dependencies(planned_names)

        # Build a quick lookup for params from the plan
        plan_params: Dict[str, Dict[str, Any]] = {}
        for tc in plan.tool_calls:
            plan_params[tc.name] = tc.params

        for name in all_names:
            tool = self.tools.get(name)
            if tool is None:
                logger.warning("Tool '%s' not found — skipping.", name)
                continue

            params = plan_params.get(name, {})
            try:
                result = tool.run(video_path, **params)
                facts[name] = result.data
            except Exception as e:
                logger.error("Tool '%s' failed: %s", name, e)
                facts[name] = {"error": str(e)}

        return facts

    def _resolve_tool_dependencies(self, names: List[str]) -> List[str]:
        """Topologically sort tools so dependencies run first.

        If tool A depends on tool B, B will appear before A in the
        returned list. Missing dependencies are added automatically.
        """
        needed: Set[str] = set(names)

        # Expand: add transitive dependencies
        queue = list(needed)
        while queue:
            name = queue.pop(0)
            tool = self.tools.get(name)
            if tool is None:
                continue
            for dep in tool.required_tools:
                if dep not in needed:
                    needed.add(dep)
                    queue.append(dep)

        # Topological sort (Kahn's algorithm)
        in_degree: Dict[str, int] = defaultdict(int)
        graph: Dict[str, List[str]] = defaultdict(list)

        for name in needed:
            tool = self.tools.get(name)
            if tool is None:
                continue
            for dep in tool.required_tools:
                if dep in needed:
                    graph[dep].append(name)
                    in_degree[name] += 1
            if name not in in_degree:
                in_degree[name] = 0

        # Start with zero-degree nodes
        queue = [n for n in needed if in_degree.get(n, 0) == 0]
        ordered: List[str] = []

        while queue:
            node = queue.pop(0)
            ordered.append(node)
            for neighbor in graph.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # Add any remaining (shouldn't happen if graph is a DAG)
        for name in needed:
            if name not in ordered:
                ordered.append(name)

        return ordered
