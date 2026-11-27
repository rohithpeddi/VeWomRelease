"""
run_evaluation.py — Entry point for the agentic video evaluation framework.

Usage::

    # Full pipeline (orchestrator model configured in configs/evaluation.yaml)
    python -m evaluation.run_evaluation \\
        --original video_original.mp4 \\
        --generated video_generated.mp4 \\
        --questions "Does object A still exist when occluded?"

    # Benchmark mode: run all questions from LOGIC.xlsx
    python -m evaluation.run_evaluation \\
        --original video_original.mp4 \\
        --generated video_generated.mp4 \\
        --benchmark

    # Batch mode with question file
    python -m evaluation.run_evaluation \\
        --original video_original.mp4 \\
        --generated video_generated.mp4 \\
        --question-file questions.txt

    # Dry-run (no LLM, no tools — just verify framework loads)
    python -m evaluation.run_evaluation --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from evaluation.benchmark_spec import load_benchmark, get_all_templates
from evaluation.orchestrator.orchestrator import Orchestrator
from evaluation.orchestrator.skill_registry import SkillRegistry
from evaluation.orchestrator.tool_registry import ToolRegistry
from evaluation.skills.base_skill import SkillInput

from configs import get_orchestrator_config, set_config_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# --- Orchestrator model registry -----------------------------------------
# Maps config keys to lazy-loading factory functions.
# Each factory returns an object with a ``generate_text()`` method.


def _make_qwen36():
    from models.vlms.qwen36 import Qwen36Model
    return Qwen36Model()


def _make_qwen25_vl():
    from models.vlms.qwen25_vl_orchestrator import Qwen25VLOrchestrator
    model = Qwen25VLOrchestrator()
    model.load()
    return model


MODEL_REGISTRY = {
    "qwen36": _make_qwen36,
    "qwen25_vl": _make_qwen25_vl,
}


def setup_registries():
    """Instantiate and populate tool/skill registries."""

    tool_reg = ToolRegistry()
    tool_reg.auto_discover()

    skill_reg = SkillRegistry()
    skill_reg.auto_discover()

    return tool_reg, skill_reg


def load_orchestrator_llm():
    """Load the orchestrator LLM based on ``configs/evaluation.yaml``.

    Reads ``orchestrator.model`` from the config and instantiates
    the corresponding model class.

    Returns
    -------
    object or None
        An object with a ``generate_text()`` method, or ``None``
        if loading fails (planning-only mode).
    """
    orch_cfg = get_orchestrator_config()
    model_key = orch_cfg["model"]

    factory = MODEL_REGISTRY.get(model_key)
    if factory is None:
        logger.error(
            "Unknown orchestrator model '%s'. "
            "Available: %s. Check orchestrator.model in configs/evaluation.yaml.",
            model_key, list(MODEL_REGISTRY.keys()),
        )
        return None

    try:
        logger.info("Loading orchestrator LLM: %s", model_key)
        return factory()
    except Exception as e:
        logger.warning("Failed to load orchestrator LLM '%s': %s", model_key, e)
        logger.warning("Running in planning-only mode (no LLM).")
        return None


def _serialize_verdict(v) -> Optional[dict]:
    """Serialize a SkillResult to a rich JSON dict."""
    if v is None:
        return None
    return {
        "execution_status": v.execution_status,
        "physics_verdict": v.physics_verdict,
        "answer": str(v.answer),
        "explanation": v.explanation,
        "confidence": v.confidence,
        "evidence": v.evidence,
    }


def _serialize_result(r) -> dict:
    """Serialize an EvaluationResult to a rich JSON dict."""
    entry = {
        "question": r.question,
        "task_id": r.plan.task_id if r.plan else "",
        "template_id": r.plan.template_id if r.plan else "",
        "skill_name": r.plan.skill_name if r.plan else "",
        "slot_values": r.plan.slot_values if r.plan else {},
        "tool_calls": [
            {"name": tc.name, "params": tc.params}
            for tc in (r.plan.tool_calls if r.plan else [])
        ],
        "plan_warnings": r.plan.validation_warnings if r.plan else [],
        "verdict_original": _serialize_verdict(r.verdict_original),
        "verdict_generated": _serialize_verdict(r.verdict_generated),
        "consistent": r.consistent,
        "facts_original_keys": list(r.facts_original.keys()),
        "facts_generated_keys": list(r.facts_generated.keys()),
        "tool_errors": {
            k: v.get("error") for k, v in r.facts_original.items()
            if isinstance(v, dict) and "error" in v
        },
    }
    return entry


def run_dry_run():
    """Verify that the framework loads correctly."""
    logger.info("=== DRY RUN ===")

    tool_reg, skill_reg = setup_registries()

    logger.info("Tools (%d): %s", len(tool_reg.list_tools()), tool_reg.list_tools())
    logger.info("Skills (%d): %s", len(skill_reg.list_skills()), skill_reg.list_skills())

    # Verify benchmark spec loads
    try:
        tasks = load_benchmark()
        total_templates = sum(len(t.templates) for t in tasks)
        logger.info("Benchmark: %d tasks, %d templates", len(tasks), total_templates)
        for task in tasks:
            logger.info("  %s: %s (%d templates)", task.task_id, task.name, len(task.templates))
    except Exception as e:
        logger.warning("Benchmark spec not loaded (openpyxl needed): %s", e)

    # Test a skill with mock data
    skill = skill_reg.get("rcc8_transitive_closure")
    if skill:
        test_input = SkillInput(
            question="Test: ball inside cup, cup inside box → ball ? box",
            template_id="S2_T1",
            facts={},
            parameters={
                "chain": [
                    {"subject": "ball", "object": "cup", "relation": "NTPP"},
                    {"subject": "cup", "object": "box", "relation": "NTPP"},
                ],
                "query_subject": "ball",
                "query_object": "box",
            },
        )
        result = skill.evaluate(test_input)
        logger.info(
            "Test skill: exec=%s physics=%s answer=%s",
            result.execution_status, result.physics_verdict, result.answer,
        )

    logger.info("=== DRY RUN COMPLETE — all systems operational ===")


def run_benchmark(
    original: str,
    generated: Optional[str] = None,
    output_file: Optional[str] = None,
    precompute: bool = True,
):
    """Run the benchmark using all questions from LOGIC.xlsx."""

    tasks = load_benchmark()
    templates = get_all_templates(tasks)
    questions = [tpl.question for tpl in templates if tpl.question.strip()]

    logger.info("Benchmark: %d tasks, %d questions", len(tasks), len(questions))

    tool_reg, skill_reg = setup_registries()
    llm = load_orchestrator_llm()

    orch = Orchestrator(
        llm_model=llm,
        tool_registry=tool_reg,
        skill_registry=skill_reg,
    )

    # Precompute all tools on both videos upfront
    if precompute:
        logger.info("Precomputing tools on original video...")
        orch.precompute_tools(original)
        if generated:
            logger.info("Precomputing tools on generated video...")
            orch.precompute_tools(generated)

    results = orch.evaluate_batch(questions, original, generated)
    _report_results(results, generated is not None, output_file)
    return results


def run_evaluation(
    original: str,
    generated: Optional[str] = None,
    questions: Optional[List[str]] = None,
    question_file: Optional[str] = None,
    output_file: Optional[str] = None,
    precompute: bool = True,
):
    """Run the full evaluation pipeline."""
    if question_file:
        with open(question_file, "r", encoding="utf-8") as f:
            questions = [line.strip() for line in f if line.strip()]
    if not questions:
        logger.error("No questions provided.")
        return

    logger.info("Evaluating %d questions", len(questions))
    logger.info("Original video: %s", original)
    logger.info("Generated video: %s", generated or "(none)")

    tool_reg, skill_reg = setup_registries()
    llm = load_orchestrator_llm()


    orch = Orchestrator(
        llm_model=llm,
        tool_registry=tool_reg,
        skill_registry=skill_reg,
    )

    # Precompute tools upfront for reproducibility
    if precompute:
        logger.info("Precomputing tools on original video...")
        orch.precompute_tools(original)
        if generated:
            logger.info("Precomputing tools on generated video...")
            orch.precompute_tools(generated)

    results = orch.evaluate_batch(questions, original, generated)
    _report_results(results, generated is not None, output_file)
    return results


def _report_results(results, is_two_video: bool, output_file: Optional[str]):
    """Report and optionally save results."""
    total = len(results)
    consistent = sum(1 for r in results if r.consistent is True)
    divergent = sum(1 for r in results if r.consistent is False)
    skipped = sum(1 for r in results if r.consistent is None)

    # Count by execution status
    orig_success = sum(
        1 for r in results
        if r.verdict_original and r.verdict_original.execution_status == "success"
    )
    orig_insuff = sum(
        1 for r in results
        if r.verdict_original and r.verdict_original.execution_status == "insufficient_data"
    )

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    # Consistency conditioned on ANSWERED questions (both sides produced
    # a determinate verdict). Dividing by ALL questions would conflate
    # model divergence with perception-tool failure — a run where half
    # the tools crash is not "half as consistent". Coverage reports how
    # much of the question set the answered-only rate rests on.
    answered = consistent + divergent
    consistency_answered = consistent / answered if answered else None
    coverage = answered / total if total else 0.0

    logger.info("Total questions:       %d", total)
    logger.info("Original success:      %d", orig_success)
    logger.info("Original insufficient: %d", orig_insuff)
    if is_two_video:
        logger.info("Answered (both determinate): %d (coverage %.1f%%)",
                    answered, 100 * coverage)
        logger.info(
            "Consistent:            %d (%s of answered)",
            consistent,
            f"{100 * consistency_answered:.1f}%"
            if consistency_answered is not None else "n/a",
        )
        logger.info("Divergent:             %d", divergent)
    logger.info("Skipped (missing evidence): %d", skipped)

    if output_file:
        output = {
            "summary": {
                "total": total,
                "consistent": consistent,
                "divergent": divergent,
                "skipped": skipped,
                "answered": answered,
                # Conditioned on answered questions; None when nothing
                # was answered. The old all-questions ratio is kept
                # under an explicit name for backward comparison.
                "consistency_score": consistency_answered,
                "consistency_over_all_questions": (
                    consistent / total if total else 0
                ),
                "coverage": coverage,
                "original_success": orig_success,
                "original_insufficient_data": orig_insuff,
            },
            "results": [_serialize_result(r) for r in results],
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, default=str)
        logger.info("Results saved to %s", output_file)


def main():
    parser = argparse.ArgumentParser(
        description="Agentic Video Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify framework loads correctly.")
    parser.add_argument("--benchmark", action="store_true", help="Run all LOGIC.xlsx questions.")
    parser.add_argument("--original", type=str, help="Path to original video.")
    parser.add_argument("--generated", type=str, help="Path to generated video.")
    parser.add_argument("--questions", nargs="+", help="Questions to evaluate.")
    parser.add_argument("--question-file", type=str, help="File with one question per line.")
    parser.add_argument("--output", type=str, help="Output JSON file for results.")
    parser.add_argument("--no-precompute", action="store_true", help="Skip tool precomputation.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to evaluation config YAML (e.g. configs/evaluation/evaluation_utd.yaml "
            "or configs/evaluation/evaluation_pragya.yaml). Overrides auto-detection."
        ),
    )

    args = parser.parse_args()

    # Apply explicit config override before any config access
    if args.config:
        set_config_path(args.config)

    if args.dry_run:
        run_dry_run()
        return

    if not args.original:
        parser.error("--original is required (or use --dry-run).")

    if args.benchmark:
        run_benchmark(
            original=args.original,
            generated=args.generated,
            output_file=args.output,
            precompute=not args.no_precompute,
        )
    else:
        run_evaluation(
            original=args.original,
            generated=args.generated,
            questions=args.questions,
            question_file=args.question_file,
            output_file=args.output,
            precompute=not args.no_precompute,
        )


if __name__ == "__main__":
    main()
