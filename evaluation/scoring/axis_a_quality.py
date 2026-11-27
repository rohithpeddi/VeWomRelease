"""
Axis A — Intrinsic quality (reference-free, VBench-style).

Reads the aggregated ``vbench.json`` for both videos. The generated video's
absolute scores measure standalone quality; per-dimension retention
(gen/orig, capped at 1) uses the original video as the calibration ceiling
rather than assuming a perfect 1.0 is reachable on real footage.

Metrics
-------
- ``quality_absolute``   : mean VBench score of the generated video.
- ``quality_retention``  : mean over dimensions of min(1, gen/orig).
- per-dimension detail   : gen, orig, delta per VBench dimension.
"""

from __future__ import annotations

from typing import Any, Dict

from evaluation.scoring.common import clamp01, safe_mean
from evaluation.scoring.context import VideoPairContext

# Sub-caches merged by run_tools._aggregate_vbench, used as fallback when
# the aggregate vbench.json is missing.
_VBENCH_SUBCACHES = (
    "vbench_consistency",
    "vbench_quality",
    "vbench_motion",
    "vbench_alignment",
    "vbench_semantic",
)


def _vbench_scores(loader) -> Dict[str, float]:
    """Flat {dimension: score} map from vbench.json or its sub-caches."""
    agg = loader("vbench")
    scores = agg.get("scores")
    if isinstance(scores, dict) and scores:
        return {k: float(v) for k, v in scores.items() if isinstance(v, (int, float))}
    out: Dict[str, float] = {}
    for sub in _VBENCH_SUBCACHES:
        data = loader(sub)
        for dim, entry in data.items():
            if isinstance(entry, dict) and isinstance(entry.get("score"), (int, float)):
                out[dim] = float(entry["score"])
    return out


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    gen_scores = _vbench_scores(ctx.gen)
    orig_scores = _vbench_scores(ctx.orig)

    metrics: Dict[str, Any] = {}

    if gen_scores:
        metrics["quality_absolute"] = {
            "score": clamp01(safe_mean(list(gen_scores.values())) or 0.0),
            "num_dimensions": len(gen_scores),
        }
    else:
        metrics["quality_absolute"] = {"score": None, "reason": "vbench cache missing"}

    per_dim: Dict[str, Dict[str, float]] = {}
    retentions = []
    for dim, g in gen_scores.items():
        o = orig_scores.get(dim)
        entry = {"gen": g}
        if o is not None:
            entry["orig"] = o
            entry["delta"] = g - o
            if o > 1e-6:
                retentions.append(clamp01(g / o))
        per_dim[dim] = entry

    metrics["quality_retention"] = {
        "score": safe_mean(retentions),
        "num_dimensions": len(retentions),
    }
    metrics["_per_dimension"] = per_dim
    return metrics
