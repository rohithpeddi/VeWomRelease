"""
Per-segment anchoring of metric scores between a measured floor and ceiling.

Every metric in axes A–L maps a raw distance or similarity onto [0, 1]
with a hand-chosen transform (``exp(-d/tau)``, ``(cos+1)/2``, min/max
ratio, ``1 - d``). Those transforms are stable but uncalibrated: nothing
says what the original video scores against itself under the same
pipeline noise, or what a frozen frame scores. Anchoring replaces the
hand-picked scale with two reference measurements taken on the SAME
segment with the SAME perception pipeline:

- **ceiling** — the original segment scored against itself after being
  re-encoded at the generation's fps and resolution. This is the best
  any continuation could do, and its distance from 1.0 is the pipeline's
  own noise on that segment (the just-noticeable difference).
- **floor(s)** — the original scored against a continuation that carries
  no information about the future: a frozen last-context-frame video
  (static-output floor) and/or a generation from a DIFFERENT segment
  (unrelated-content floor). When several floors exist, the floor is
  the LOWER of them per metric, i.e. the more forgiving reference.

Anchored score::

    s' = clip((s - floor) / (ceiling - floor), 0, 1)

so 1.0 now reads "as good as the real video under pipeline noise" and 0
reads "no better than a frozen frame / an unrelated clip". A metric whose
ceiling and floor are closer than ``min_span`` on a segment carries no
information there and is dropped (``None``), which the axis coverage
accounting already handles.

Anchors are compiled by ``scripts/build_anchors.py`` from ordinary
``run_scoring`` reports of the anchor cells (see
``scripts/build_anchor_videos.py`` and ``run_scoring --anchor-role``), and
applied by ``run_scoring --anchors``. Every anchored per-video entry
records the raw score, the two references and the per-axis JND so the
pairwise driver (``scripts/run_pairwise_bt.py``) can declare ties.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from configs.setting_aliases import normalize_setting
from evaluation.scoring.common import clamp01, safe_mean

logger = logging.getLogger(__name__)

ANCHOR_SCHEMA_VERSION = 1
CEILING_ROLE = "ceiling"
FLOOR_ROLES = ("floor_frozen", "floor_mismatch")
VALID_ROLES = (CEILING_ROLE,) + FLOOR_ROLES

DEFAULT_ANCHOR_CFG: Dict[str, Any] = {
    # Ceiling − floor below this on a segment → metric uninformative there.
    "min_span": 0.02,
    # Lower bound on the per-axis tie threshold in anchored units.
    "min_jnd": 0.01,
    # Use dataset-level median anchors for stems without their own
    # ("global"), or drop the metric ("none").
    "fallback": "global",
}


# ---------------------------------------------------------------------------
# Compilation from anchor-cell score reports
# ---------------------------------------------------------------------------


def _metric_scores(video: Dict[str, Any]) -> Dict[str, float]:
    """{"axis/metric": score} for one per-video report entry (raw scores
    when the entry was itself anchored — anchor cells never are)."""
    out: Dict[str, float] = {}
    for axis, metrics in (video.get("axes") or {}).items():
        if not isinstance(metrics, dict):
            continue
        for name, entry in metrics.items():
            if not isinstance(entry, dict):
                continue
            s = entry.get("raw_score", entry.get("score"))
            if isinstance(s, (int, float)) and np.isfinite(s):
                out[f"{axis}/{name}"] = float(s)
    return out


def compile_anchors(
    role_reports: Dict[str, List[Dict[str, Any]]],
    dataset: str = "",
) -> Dict[str, Any]:
    """Build an anchors payload from ``{role: [score reports]}``.

    Each report is an ordinary ``run_scoring`` output for one anchor cell
    (ceiling = re-encoded original, floor_frozen = frozen context frame,
    floor_mismatch = generation of another segment). Per stem and metric
    the ceiling is the ceiling role's score and the floor is the MIN over
    the floor roles present. Global (median-over-stems) anchors are kept
    as a fallback for stems missing their own.
    """
    unknown = set(role_reports) - set(VALID_ROLES)
    if unknown:
        raise ValueError(f"Unknown anchor roles {sorted(unknown)}; "
                         f"valid: {VALID_ROLES}")
    if CEILING_ROLE not in role_reports or not role_reports[CEILING_ROLE]:
        raise ValueError("compile_anchors needs at least one ceiling report")
    if not any(role_reports.get(r) for r in FLOOR_ROLES):
        raise ValueError("compile_anchors needs at least one floor report")

    per_role: Dict[str, Dict[str, Dict[str, float]]] = {}
    sources: Dict[str, List[str]] = {}
    for role, reports in role_reports.items():
        stems: Dict[str, Dict[str, float]] = {}
        for rep in reports:
            for video in rep.get("videos", []) or []:
                stem = video.get("stem")
                if not stem:
                    continue
                stems.setdefault(stem, {}).update(_metric_scores(video))
            sources.setdefault(role, []).append(
                str(normalize_setting(rep.get("setting")) or rep.get("generated_cache") or "?")
            )
        per_role[role] = stems

    all_stems = sorted(set().union(*(set(v) for v in per_role.values())))
    stems_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for stem in all_stems:
        ceil = per_role.get(CEILING_ROLE, {}).get(stem, {})
        floors: Dict[str, float] = {}
        for role in FLOOR_ROLES:
            for metric, s in per_role.get(role, {}).get(stem, {}).items():
                floors[metric] = min(s, floors[metric]) \
                    if metric in floors else s
        entry: Dict[str, Dict[str, float]] = {}
        if ceil:
            entry["ceiling"] = dict(sorted(ceil.items()))
        if floors:
            entry["floor"] = dict(sorted(floors.items()))
        if entry:
            stems_out[stem] = entry

    # Global fallback: per-metric medians across stems that have both.
    ceil_vals: Dict[str, List[float]] = {}
    floor_vals: Dict[str, List[float]] = {}
    for entry in stems_out.values():
        for m, v in entry.get("ceiling", {}).items():
            ceil_vals.setdefault(m, []).append(v)
        for m, v in entry.get("floor", {}).items():
            floor_vals.setdefault(m, []).append(v)
    global_anchor = {
        "ceiling": {m: float(np.median(v)) for m, v in sorted(ceil_vals.items())},
        "floor": {m: float(np.median(v)) for m, v in sorted(floor_vals.items())},
        "num_stems": {m: len(v) for m, v in sorted(ceil_vals.items())},
    }
    return {
        "anchor_schema_version": ANCHOR_SCHEMA_VERSION,
        "dataset": dataset,
        "roles": {r: sorted(set(v)) for r, v in sources.items()},
        "num_stems": len(stems_out),
        "global": global_anchor,
        "stems": stems_out,
    }


# ---------------------------------------------------------------------------
# Loading / application
# ---------------------------------------------------------------------------


def load_anchors(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or "stems" not in payload:
        raise ValueError(f"{path} is not an anchors file")
    ver = payload.get("anchor_schema_version")
    if ver != ANCHOR_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: anchor_schema_version {ver!r} != {ANCHOR_SCHEMA_VERSION}"
        )
    return payload


def anchors_sha256(path: Optional[Path]) -> Optional[str]:
    if not path or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _lookup(
    anchors: Dict[str, Any], stem: str, metric_key: str, fallback: str
) -> Tuple[Optional[float], Optional[float], str]:
    """(floor, ceiling, source) for one stem/metric."""
    entry = (anchors.get("stems") or {}).get(stem) or {}
    c = (entry.get("ceiling") or {}).get(metric_key)
    f = (entry.get("floor") or {}).get(metric_key)
    if c is not None and f is not None:
        return float(f), float(c), "stem"
    if fallback == "global":
        g = anchors.get("global") or {}
        gc = (g.get("ceiling") or {}).get(metric_key)
        gf = (g.get("floor") or {}).get(metric_key)
        if gc is not None and gf is not None:
            return float(gf), float(gc), "global"
    return None, None, "missing"


def anchor_score(
    score: float, floor: float, ceiling: float, min_span: float
) -> Optional[float]:
    """Affine renormalisation onto [floor, ceiling]; None when the span
    is too small for the metric to say anything on this segment."""
    span = ceiling - floor
    if span < min_span:
        return None
    return clamp01((float(score) - floor) / span)


def apply_anchors(
    axes: Dict[str, Dict[str, Any]],
    stem: str,
    anchors: Dict[str, Any],
    axis_metric_weights: Dict[str, Dict[str, float]],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Rewrite every metric ``score`` in ``axes`` IN PLACE to its anchored
    value, keeping the raw value under ``raw_score``.

    Returns a summary: per-axis JND (tie threshold in anchored units,
    weighted like the axis score), the fraction of metrics anchored from
    the stem's own references vs the global fallback, and the metrics
    dropped as uninformative.

    The JND is an UPPER BOUND on comparison noise, not an estimate of it:
    the ceiling's shortfall from 1.0 is mostly each metric's systematic
    offset on identical content, which is shared by both cells of a
    comparison and cancels in a paired difference. Consumers must cap it
    (``run_pairwise_bt.py --jnd-cap``) or nearly every comparison lands
    inside the threshold.
    """
    cfg = {**DEFAULT_ANCHOR_CFG, **(cfg or {})}
    min_span = float(cfg["min_span"])
    min_jnd = float(cfg["min_jnd"])
    fallback = str(cfg["fallback"])

    axis_jnd: Dict[str, Optional[float]] = {}
    src_counts = {"stem": 0, "global": 0, "missing": 0}
    dropped: List[str] = []
    for axis, metrics in axes.items():
        if not isinstance(metrics, dict):
            continue
        weights = axis_metric_weights.get(axis, {}) or {}
        jnd_num, jnd_den = 0.0, 0.0
        for name, entry in metrics.items():
            if not isinstance(entry, dict):
                continue
            s = entry.get("score")
            if s is None:
                continue
            key = f"{axis}/{name}"
            floor, ceiling, source = _lookup(anchors, stem, key, fallback)
            src_counts[source] += 1
            entry["raw_score"] = float(s)
            if source == "missing":
                entry["anchor_source"] = "missing"
                # Raw and calibrated scores have different units. Preserve
                # the raw diagnostic but exclude it from aggregation.
                entry.update(score=None, status="missing", reason="calibration anchor unavailable")
                continue
            entry["anchor_floor"] = round(floor, 6)
            entry["anchor_ceiling"] = round(ceiling, 6)
            entry["anchor_source"] = source
            anchored = anchor_score(float(s), floor, ceiling, min_span)
            if anchored is None:
                entry["score"] = None
                entry["anchor_reason"] = (
                    f"uninformative: span {ceiling - floor:.4f} < {min_span}"
                )
                dropped.append(key)
                continue
            entry["score"] = anchored
            # Pipeline noise on this metric = the ceiling's own shortfall
            # from 1.0, expressed in anchored units.
            noise = max(0.0, 1.0 - ceiling) / (ceiling - floor)
            w = float(weights.get(name, 0.0) or 0.0)
            if w > 0:
                jnd_num += w * noise
                jnd_den += w
        if jnd_den > 0:
            axis_jnd[axis] = round(max(min_jnd, jnd_num / jnd_den), 5)
        else:
            axis_jnd[axis] = None
    total = sum(src_counts.values())
    return {
        "applied": True,
        "axis_jnd": axis_jnd,
        "metrics_anchored_from_stem": src_counts["stem"],
        "metrics_anchored_from_global": src_counts["global"],
        "metrics_unanchored": src_counts["missing"],
        "anchor_coverage": (
            (src_counts["stem"] + src_counts["global"]) / total if total else None
        ),
        "dropped_uninformative": dropped,
    }


def headline_jnd(
    axis_jnd: Dict[str, Optional[float]],
    headline_axis_weights: Dict[str, Dict[str, float]],
    composite_weights: Dict[str, float],
) -> Dict[str, Optional[float]]:
    """Tie thresholds for the headlines, weighted like the headlines."""
    out: Dict[str, Optional[float]] = {}
    for name, aw in headline_axis_weights.items():
        vals, ws = [], []
        for axis, w in aw.items():
            j = axis_jnd.get(axis)
            if j is not None and float(w) > 0:
                vals.append(j * float(w))
                ws.append(float(w))
        out[name] = round(sum(vals) / sum(ws), 5) if ws else None
    parts = [
        (out.get(k), float(w)) for k, w in composite_weights.items()
        if out.get(k) is not None
    ]
    out["composite"] = (
        round(sum(j * w for j, w in parts) / sum(w for _, w in parts), 5)
        if parts else None
    )
    return out


def summarise_anchoring(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate anchoring diagnostics over a run's per-video reports."""
    cov = [r.get("anchoring", {}).get("anchor_coverage") for r in reports]
    cov = [c for c in cov if isinstance(c, (int, float))]
    dropped: Dict[str, int] = {}
    for r in reports:
        for m in r.get("anchoring", {}).get("dropped_uninformative", []):
            dropped[m] = dropped.get(m, 0) + 1
    from_global = sum(
        int(r.get("anchoring", {}).get("metrics_anchored_from_global", 0))
        for r in reports
    )
    return {
        "mean_anchor_coverage": safe_mean(cov),
        "videos_anchored": sum(
            1 for r in reports if r.get("anchoring", {}).get("applied")
        ),
        "metrics_from_global_fallback": from_global,
        "uninformative_metric_counts": dict(sorted(dropped.items())),
    }
