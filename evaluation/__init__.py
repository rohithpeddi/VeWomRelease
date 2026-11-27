"""
Agentic Video Evaluation Framework.

Evaluates video world models on physical reasoning via a two-video
comparison paradigm (original vs generated). Each evaluation question
is routed through:

  1. Tools  — precomputed perception modules (cached per-video)
  2. Skills — deterministic logical validators (one per task)
  3. Orchestrator — Qwen 3.6 program synthesis (routes questions)
"""

__version__ = "0.1.0"
