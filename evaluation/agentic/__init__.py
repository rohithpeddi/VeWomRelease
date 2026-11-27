"""
evaluation.agentic — Planner / Verifier / Controller evaluation layer.

Implements setup/AGENTIC_EVALUATION.md (revision 3.3). The package sits
above the perception caches (``evaluation.run_tools``), the axis metrics
(``evaluation.scoring.axis_*``) and the deterministic skills
(``evaluation.skills``) and decides *what* to evaluate per segment —
before any candidate is seen — then scores every candidate on that frozen
agenda with construct-separated intervals.

Modules
-------
schema        dataclasses + hashes (agenda, checks, calibration, results, reports)
manifests     vocabulary / phenomena / always_on / calibration YAML loaders + prompt manifests
parser        Planner / Verifier JSON parsing with vocabulary, construct, weight validation
status_rules  versioned calibration + Phase-B status assignment (``status_rules_v1``)
calibration   per-construct calibration records, deferred (CA) calibration, anchoring
freeze        fixed-mass reservation, weight rescaling, scored set, masses, agenda hash
scoring       per-check contributions, group / phenomenon roll-ups, construct intervals
comparison    mutually exclusive win / loss / tie / abstain outcomes
context       CheckContext: scored + evidence-context windows, instance matching
evidence      evidence ids, A/B blinding, citation validation, evidence frame grids
executor      metric / skill execution over a CheckContext -> CheckResult
adjudication  frozen adjudication decisions
planner       Planner wrapper over a text+video VLM
verifier      two-stage Verifier wrapper over the same VLM
controller    Phase A (build + freeze), Phase B (evaluate), Phase C (diagnose)
storage       cache layout (§7), JSON / JSONL IO, hashes

Nothing here imports torch; the VLM is injected (``models.vlms.qwen36``
or any object exposing ``generate_text`` / ``generate_from_video``).
"""

from evaluation.agentic.schema import (  # noqa: F401
    CA, PP, RF, VQ, CONSTRUCTS,
    Check, CheckFinding, CheckResult, ConstructScore, EvaluationAgenda,
    FrozenAgenda, Phenomenon, Window,
)

__all__ = [
    "CA", "PP", "RF", "VQ", "CONSTRUCTS",
    "Check", "CheckFinding", "CheckResult", "ConstructScore",
    "EvaluationAgenda", "FrozenAgenda", "Phenomenon", "Window",
]
