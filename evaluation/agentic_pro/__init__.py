"""
evaluation.agentic_pro — anomaly, interaction and event layers with causal plausibility and
explanation-based comparison.

Implements ``setup/AGENTIC_EVALUATION_PRO.md`` (design r0.3).  PRO sits beside the r4.x
Planner / Verifier / Controller evaluator (``evaluation.agentic``) and reuses its reliability
layer wholesale — the timeline record, the frozen focal-actor identity, the calibration bank, the
outcome predicates, the artefact corroboration classes, evidence-source voting and the
implementation digest in ``evaluator_version``.  It does not replace that evaluator.  It adds the
three things it does not produce:

* **human-readable anomaly annotations in a fixed taxonomy** (Layer 1) — a list of typed records
  with label, span, objects, mechanism, evidence and severity, in the form a human annotation
  protocol produces, so agreement can be measured per category;
* **interaction- and event-level structure over time** (Layers 2-3) — a 1 s sliding-window
  interaction layer and an event layer over larger spans, each a typed record with evidence, on
  BOTH sides;
* **an explanation-based semantic comparison** (Layers 4-5) — a causal plausibility verdict per
  interaction and a diff of the two event structures: what matched, what was substituted, what is
  missing, what was hallucinated, and why.

The rules that make the numbers trustworthy, and where each one lives
--------------------------------------------------------------------
* Nothing candidate-dependent decides how a candidate is judged — :mod:`calibration`, :mod:`participants`
* Missing evidence never raises a score, **as an invariant** — :mod:`records`, :mod:`scores`
* The MLLM observes blind, cites evidence ids, and never produces a score — :mod:`mllm`
* Every tool detection is a proxy, classed and camera-compensated — :mod:`anomaly_rules`
* The timeline is authoritative — :mod:`video`, :mod:`windows`, :mod:`scores`
* Annotations are the unit; scores are derived by code — :mod:`records`, :mod:`scores`
* Every physical rule declares what it needs before it may fire — :mod:`anomaly_rules`, :mod:`plausibility`
* One judgement, one vote, in one family — :mod:`comparison`
* The caps decide which failures were examined, so they ride on the profile — :mod:`execution`

Modules
-------
records        every record, the four-status algebra, lineage, the bounds triple
taxonomy       categories, precedence, defect identity, extent, grounding, provisional entities
video          ``VideoView``: one video's caches, timeline and regions
anomaly_rules  the §3.3 proposer rules with requires / applies_when / exceptions headers
participants   P1: the frozen participant set and its matching
calibration    Phase 0: bank statistics -> thresholds -> floor distribution
annotation     Layer 1: two proposers, dedup, confirmation looks, the proposer tally
windows        Layer 2: windowing, tool proposals, tuple parsing, span merge
events         Layer 3: change points, event records, causal links as mechanism hypotheses
plausibility   Layer 4: applicability gate, pre-checks, rubrics, verdicts, back-links, impact
comparison     Layer 5: warp, assignment, precedence, timing, diff, explanations, verdict
scores         §8: exposure, bounds, soft-match accounting, aggregation
execution      the execution profile hash, caps and ``omitted`` bookkeeping
layout         the §10 cache layout and record IO
grids          single-video evidence grids with a list of crops per row (gap G6)
mllm           the model client, prompts, blinding and the two-look protocol
runner         phases, caching, version stamps

Nothing here imports torch; the MLLM is injected.
"""

from evaluation.agentic_pro.records import (  # noqa: F401
    OBSERVED, OMITTED, UNOBSERVABLE, UNRESOLVED, AnomalyAnnotation, Bounds, CausalLink,
    DiffEntry, EntityRef, EventRecord, InteractionSpan, InteractionTuple, Judgement,
    PlausibilityVerdict, SemanticDiff, Span, WindowRecord,
)

__all__ = [
    "OBSERVED", "UNOBSERVABLE", "UNRESOLVED", "OMITTED",
    "AnomalyAnnotation", "Bounds", "CausalLink", "DiffEntry", "EntityRef", "EventRecord",
    "InteractionSpan", "InteractionTuple", "Judgement", "PlausibilityVerdict", "SemanticDiff",
    "Span", "WindowRecord",
]
