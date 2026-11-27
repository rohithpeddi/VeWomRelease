"""
Anticipation orchestrator — the hierarchical ``anticipation`` mode.

Reads the per-video ThinkingCache written by Early Detection (the ``essence`` of
the anticipated failure + scene/rules), then runs the three levels coarse → fine
(L1 event → L2 interaction → L3 scene_graph), each a Plan → Observe → Reflect loop
(:func:`anticipation.forecast.pipeline.loop.run_level`). Each level conditions on
the slots written by the levels above it.

Fills the three textual sub-objects and copies the detection sub-objects from the
cache, so a single output file is a complete, per-task-comparable
:class:`GlobalPrediction`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from anticipation.common import frames as F
from anticipation.common import prompts as P
from anticipation.common import tools_io
from anticipation.common.cache import ThinkingCache
from anticipation.common.schema.global_schema import (
    EventPrediction,
    GlobalPrediction,
    InteractionPrediction,
    MishapPrediction,
    SceneGraphPrediction,
)
from anticipation.common.provenance import build_provenance
from anticipation.common.vlm_runner import VLMRunner
from anticipation.config import AnticipationConfig
from anticipation.detection.pipeline import detection_pipeline
from anticipation.forecast.pipeline import loop
from anticipation.forecast.pipeline.level1_event import SPEC as EVENT
from anticipation.forecast.pipeline.level2_interaction import SPEC as INTERACTION
from anticipation.forecast.pipeline.level3_scenegraph import SPEC as SCENE_GRAPH

logger = logging.getLogger(__name__)

_SPECS = {s.name: s for s in (EVENT, INTERACTION, SCENE_GRAPH)}

# level name → (global sub-object attr, dataclass)
_BUILDERS = {
    "event": ("event_prediction", EventPrediction),
    "interaction": ("interaction_anticipation", InteractionPrediction),
    "scene_graph": ("scene_graph_anticipation", SceneGraphPrediction),
}

#: Content keys that indicate a level actually predicted something.
_CONTENT_KEYS = ("event", "interactions", "verb", "primary_object", "tool_object",
                 "destination", "final_state", "nodes", "edges")


def _estimate_is_empty(estimate: Optional[Dict[str, Any]]) -> bool:
    """True when a level's estimate carries no predicted content.

    Detects the all-parse-failed case: ``run_level`` returns ``{}`` and the
    temporal rollout returns frames whose content fields are all empty.
    """
    if not estimate:
        return True
    frames = estimate.get("frames")
    if isinstance(frames, list):
        if not frames:
            return True
        return not any(f.get(k) for f in frames if isinstance(f, dict)
                       for k in _CONTENT_KEYS)
    return not any(estimate.get(k) for k in _CONTENT_KEYS)


#: A temporal level whose valid-frame fraction falls below this is "hollow" —
#: mostly infrastructure failure, not a model prediction.  Mirrors the
#: ground-truth generator's >50%-failed-frames rejection rule, so predictor
#: and GT share one quality bar.
_HOLLOW_LEVEL_THRESHOLD = 0.5

#: Bump when the observed_graph slot's shape/derivation changes — older
#: baselines (string-only relations, empty edges from the pre-fix tool
#: reader) are rebuilt instead of trusted forever.
_OBSERVED_GRAPH_SCHEMA_VERSION = 3


def _level_quality(breakdown: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``{valid_frames, K, fraction}`` from a temporal breakdown, else None."""
    agg = breakdown.get("aggregation")
    if not isinstance(agg, dict):
        return None
    k = agg.get("K") or 0
    valid = agg.get("valid_frames") or 0
    return {"valid_frames": valid, "K": k,
            "fraction": round(valid / k, 4) if k else 0.0}


def _write_observed_baseline(
    cfg: AnticipationConfig, cache: ThinkingCache, det_cache: ThinkingCache,
    dataset: str, video_path: str, video_id: str, segment_id: int,
) -> None:
    """Store a CANONICAL graph of the OBSERVED decision-point state.

    Slot ``observed_graph`` — nodes from the detection scene inventory plus
    the objects appearing in the tool relations; edges built **ID-resolved in
    the canonical schema** from the RAW scene-graph tool triplets (the
    undistilled dicts carrying subject/predicate/object — the distilled cache
    slot only holds joined strings, which cannot be split back reliably).

    The L3 rollout (a) serializes this as the "previous frame" for the FIRST
    future step, so the first ``edge_deltas`` have a real observed baseline,
    and (b) prepends it to the sequence when computing the consistency /
    transition terms, so the first transition is actually scored.
    Best-effort: with no scene/tool data the slot stays absent and the
    rollout falls back to the legacy placeholder.

    The slot carries a ``schema_version``; baselines written by older code
    (string-only relations, empty edges from the pre-fix tool reader) are
    REBUILT rather than trusted forever.
    """
    existing = cache.read_slot("observed_graph")
    scene = det_cache.read_slot("scene", {}) or {}
    labels: List[str] = []
    for key in ("objects", "equipment", "items"):
        v = scene.get(key)
        if isinstance(v, list):
            labels.extend(str(x).strip() for x in v if str(x).strip())

    # Raw (undistilled) tool triplets → canonical edges.
    raw_triplets: List[Any] = []
    resolved = _resolve_tool_frames(cfg, dataset, video_path, video_id, segment_id)
    if resolved is not None:
        tool_dir, target_frames = resolved
        try:
            summ = tools_io.summarize_tools_for_frames(
                tool_dir, ["scene_graph_builder"], target_frames)
            val = summ.get("scene_graph_builder")
            if isinstance(val, list):
                raw_triplets = val
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Anticipation: observed-baseline tool read failed "
                           "for %s: %s", video_id, exc)

    label2id: Dict[str, str] = {}
    nodes: List[Dict[str, str]] = []

    def _nid(label: str) -> str:
        key = label.strip().lower()
        if key not in label2id:
            label2id[key] = f"o{len(label2id) + 1}"
            nodes.append({"id": label2id[key], "label": label.strip()})
        return label2id[key]

    for lbl in dict.fromkeys(labels):
        if len(nodes) >= 30:
            break
        _nid(lbl)

    edges: List[Dict[str, str]] = []
    string_relations: List[str] = []
    for t in raw_triplets[:30]:
        if isinstance(t, dict):
            s = str(t.get("subject") or t.get("s") or t.get("object1") or "").strip()
            p = str(t.get("predicate") or t.get("relation") or t.get("p") or "").strip()
            o = str(t.get("object") or t.get("o") or t.get("object2") or "").strip()
            if s and p and o:
                edges.append({"subject": _nid(s), "predicate": p,
                              "object": _nid(o)})
        elif str(t).strip():
            # Pre-joined string form — keep as advisory context only.
            string_relations.append(str(t).strip())

    if not nodes and not string_relations:
        cache.delete_slot("observed_graph")
        return
    baseline: Dict[str, Any] = {
        "schema_version": _OBSERVED_GRAPH_SCHEMA_VERSION,
        "note": "OBSERVED state at the decision point (PNR) — the baseline "
                "the first future frame's edge_deltas are relative to.",
        "nodes": nodes,
        "edges": edges,
    }
    if string_relations:
        baseline["observed_relations"] = string_relations[:20]
    source_payload = {
        "nodes": nodes,
        "edges": edges,
        "observed_relations": string_relations[:20],
    }
    source_fingerprint = hashlib.sha1(
        json.dumps(source_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    baseline["source_fingerprint"] = source_fingerprint
    if (isinstance(existing, dict)
            and existing.get("schema_version") == _OBSERVED_GRAPH_SCHEMA_VERSION
            and existing.get("source_fingerprint") == source_fingerprint):
        return
    cache.write_slot("observed_graph", baseline, stage="frames")


def _ensure_detection(
    runner: VLMRunner, cfg: AnticipationConfig, cache: ThinkingCache,
    dataset: str, video_path: str, video_id: str, segment_id: int,
    horizon: str,
) -> None:
    """Make sure the detection essence is available, per the forecast policy."""
    if cache.has_detection():
        return
    if cfg.forecast.run_detection_if_missing:
        logger.info("Anticipation: detection cache missing — running detection inline.")
        det_pred = detection_pipeline.run_segment(
            runner, cfg, dataset, video_path, video_id, segment_id,
            horizon, cache=cache,
        )
        # Inline detection can itself fail (parse error / no mishap slot);
        # do not silently proceed with an empty essence when the config
        # demands detection context.
        if not cache.has_detection():
            msg = (f"Inline detection failed for {video_id} "
                   f"(mode={getattr(det_pred, 'mode', '?')}; no mishap slot written).")
            if cfg.forecast.require_detection:
                raise RuntimeError(msg)
            logger.warning("%s Proceeding without detection context.", msg)
    elif cfg.forecast.require_detection:
        raise RuntimeError(
            f"Detection cache missing for {video_id}. Run early detection first "
            f"(run_early_detection.py) or set forecast.run_detection_if_missing: true."
        )


def _resolve_tool_frames(
    cfg: AnticipationConfig, dataset: str, video_path: str,
    video_id: str, segment_id: int,
):
    """``(tool_dir, target_frames)`` for this segment's context tool cache.

    Returns ``None`` (with a warning) when the cache root is unconfigured or
    the segment has no tool directory.
    """
    try:
        cache_root = cfg.context_tool_cache_root()
    except ValueError as exc:
        logger.warning("Anticipation: no tool context (%s)", exc)
        return None
    tool_dir = tools_io.resolve_tool_dir(
        cache_root, video_id, dataset=dataset, segment_id=segment_id,
    )
    if tool_dir is None:
        logger.warning("Anticipation: no tool cache dir for %s (seg %d) under %s — "
                       "levels run without tool evidence.",
                       video_id, segment_id, cache_root)
        return None
    _dur, clip_fps, clip_nframes = F.probe_video(video_path)
    target_frames = tools_io.end_target_frames(
        clip_nframes, clip_fps, cfg.forecast.tool_frames_back,
    )
    return tool_dir, target_frames


def _load_tool_evidence(
    cfg: AnticipationConfig, cache: ThinkingCache,
    dataset: str, video_path: str, video_id: str, segment_id: int,
) -> None:
    """Summarize ALL precomputed perception tools near the decision point.

    Writes the **distilled** summaries to the anticipation cache as slot
    ``tool_evidence``; the level loop injects them (plus the tool-usage
    guide) into every level's context header.  Reads only the PNR-truncated
    context tool cache, so no post-PNR evidence can leak.  Best-effort: a
    missing cache root or tool directory degrades to no evidence with a
    warning.
    """
    if not cfg.forecast.use_tool_context:
        return
    if cache.has("tool_evidence"):
        # Re-distill evidence written by earlier runs (possibly raw/oversized
        # from before distillation existed) so stale caches cannot keep
        # bloating prompts.  Distillation is idempotent on already-distilled
        # shapes; the char cap is the final backstop.
        existing = cache.read_slot("tool_evidence")
        if isinstance(existing, dict):
            refreshed = tools_io.compact_evidence(
                tools_io.distill_evidence(existing),
                cfg.forecast.tool_evidence_max_chars,
            )
            if refreshed != existing:
                cache.write_slot("tool_evidence", refreshed, stage="frames")
        return
    resolved = _resolve_tool_frames(cfg, dataset, video_path, video_id, segment_id)
    if resolved is None:
        return
    tool_dir, target_frames = resolved
    try:
        evidence = tools_io.summarize_tools_for_frames(
            tool_dir, tools_io.ALL_TOOLS, target_frames,
        )
        # Distill to the decision-relevant facts (state at the decision
        # point + window deltas); the char cap is only a backstop.
        evidence = tools_io.compact_evidence(
            tools_io.distill_evidence(evidence),
            cfg.forecast.tool_evidence_max_chars,
        )
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Anticipation: tool evidence failed for %s: %s",
                       video_id, exc)
        return
    cache.write_slot("tool_evidence", evidence, stage="frames")


def _request_tool_detail(
    runner: VLMRunner, cfg: AnticipationConfig, cache: ThinkingCache,
    det_cache: ThinkingCache, frames: List[Any],
    dataset: str, video_path: str, video_id: str, segment_id: int,
) -> None:
    """Agentic drill-down: let the model request full data for key tools.

    Shows the model the distilled overview + the anticipated failure and asks
    which tools' COMPLETE summaries would materially improve the forecast
    (one VLM call).  The requested tools' full (undistilled) summaries are
    written to slot ``tool_evidence_detail`` and injected into every level
    query alongside the overview.  Best-effort: an unparseable reply or an
    empty request simply skips the drill-down.
    """
    fc = cfg.forecast
    if not (fc.use_tool_context and fc.tool_detail_enabled
            and fc.tool_detail_max_tools > 0):
        return
    if cache.has("tool_evidence_detail"):
        return
    evidence = cache.read_slot("tool_evidence")
    if not isinstance(evidence, dict) or not evidence:
        return

    prompt = P.render(
        P.anticipation_prompt("tool_detail", "request"),
        essence=json.dumps(det_cache.essence(), ensure_ascii=False),
        tool_guide=P.tool_guide(),
        evidence=json.dumps(tools_io.evidence_for_prompt(evidence),
                            ensure_ascii=False),
        max_tools=fc.tool_detail_max_tools,
        available=", ".join(tools_io.ALL_TOOLS),
    )
    sel = runner.query_json(prompt, frames)
    requested = sel.get("detail_tools") if isinstance(sel, dict) else None
    if not isinstance(requested, list):
        logger.warning("Anticipation: tool-detail request unparseable for %s — "
                       "skipping drill-down.", video_id)
        return
    valid = [t for t in dict.fromkeys(requested)
             if t in tools_io.ALL_TOOLS][: fc.tool_detail_max_tools]
    cache.append_thought("tool_detail", "plan", {
        "reason": sel.get("reason", ""),
        "requested": requested,
        "loaded": valid,
    })
    if not valid:
        logger.info("Anticipation: model requested no tool detail (%s).", video_id)
        return

    resolved = _resolve_tool_frames(cfg, dataset, video_path, video_id, segment_id)
    if resolved is None:
        return
    tool_dir, target_frames = resolved
    try:
        detail = tools_io.summarize_tools_for_frames(tool_dir, valid, target_frames)
        detail = tools_io.compact_evidence(detail, fc.tool_detail_max_chars)
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Anticipation: tool detail failed for %s: %s", video_id, exc)
        return
    cache.write_slot("tool_evidence_detail", detail, stage="frames")
    logger.info("Anticipation: loaded full tool detail %s for %s.", valid, video_id)


def run_segment(
    runner: VLMRunner,
    cfg: AnticipationConfig,
    dataset: str,
    video_path: str,
    video_id: str,
    segment_id: int,
    horizon: str,
    cache: Optional[ThinkingCache] = None,
    detection_cache: Optional[ThinkingCache] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> GlobalPrediction:
    """Run hierarchical anticipation for one segment → ``GlobalPrediction``.

    Parameters
    ----------
    cache : ThinkingCache, optional
        The anticipation-native cache (read-write) for the pipeline's own
        reasoning and slots (L1/L2/L3).
    detection_cache : ThinkingCache, optional
        The detection cache (read-only) containing the detection essence,
        scene/physics rules, and mishap.  When ``None``, ``cache``
        is used for both roles (zero_shot shared namespace).
    provenance : dict, optional
        The driver-computed provenance block (effective mode config +
        dataset spec hash).  Stamped verbatim so the fingerprint the file
        carries is exactly the one the driver's skip-check compares against.
        Self-built as a fallback for direct/inline callers.
    """
    if cache is None:
        cache = ThinkingCache.open(None, "anticipation", runner.vlm_model,
                                   dataset, video_id,
                                   video_id=video_id, segment_id=segment_id,
                                   horizon=horizon, vlm_model=runner.vlm_model)

    # Detection cache defaults to the main cache when not provided
    # (zero_shot path where both share the same namespace).
    det_cache = detection_cache if detection_cache is not None else cache

    pred = GlobalPrediction(
        video_id=video_id, segment_id=segment_id, dataset=dataset,
        horizon=horizon, mode="anticipation", vlm_model=runner.vlm_model,
    )

    _ensure_detection(runner, cfg, det_cache, dataset, video_path, video_id,
                      segment_id, horizon)

    # Copy the detection sub-objects from the detection cache so the file is complete.
    if det_cache.has("mishap"):
        pred.mishap = MishapPrediction.from_dict(det_cache.read_slot("mishap"))

    frames, roles, timestamps = F.sample_anticipation_frames(video_path, cfg.frames)
    frames, roles, prior_context = F.prepare_batched_frames(
        runner, frames, roles, timestamps, cfg.frames.max_frames_per_query,
    )
    if prior_context:
        cache.write_slot("prior_video_context", prior_context, stage="frames")

    # Precomputed perception-tool evidence for every level's context:
    # 1 — distilled overview of ALL tools (decision-point state + deltas);
    # 2 — agentic drill-down: the model may request COMPLETE data for the
    #     tools it deems decision-critical, loaded on demand.
    _load_tool_evidence(cfg, cache, dataset, video_path, video_id, segment_id)
    _request_tool_detail(runner, cfg, cache, det_cache, frames,
                         dataset, video_path, video_id, segment_id)
    # Canonical OBSERVED baseline for the L3 rollout's first delta +
    # first-transition scoring.
    _write_observed_baseline(cfg, cache, det_cache, dataset, video_path,
                             video_id, segment_id)

    conf_summary: Dict[str, Any] = {}
    traces: Dict[str, Any] = {}
    quality: Dict[str, Any] = {}
    upstream_conf: Dict[str, Any] = {}
    ran_levels: List[str] = []
    empty_levels: List[str] = []
    hollow_levels: List[str] = []
    for name in cfg.forecast.levels:
        spec = _SPECS.get(name)
        if spec is None:
            logger.warning("Anticipation: unknown level '%s', skipping.", name)
            continue
        # L2 interaction and L3 scene graph are temporal: autoregressive
        # rollouts of K steps at fps.  L1 event is a single estimate.
        if name in ("interaction", "scene_graph") and cfg.forecast.temporal.enabled:
            estimate, breakdown, trace = loop.run_temporal_rollout(
                runner, frames, spec, cache, cfg.confidence, cfg.refine,
                det_cache=det_cache, temporal_cfg=cfg.forecast.temporal,
            )
        else:
            estimate, breakdown, trace = loop.run_level(
                runner, frames, spec, cache, cfg.confidence, cfg.refine,
                det_cache=det_cache,
            )
        # Record the upstream levels' confidences alongside this level's own:
        # L2/L3 consume the levels above them AS FACT, so downstream scores
        # must at least be auditable against upstream uncertainty (full
        # propagation into the score is an open design item).
        if upstream_conf:
            breakdown["upstream"] = dict(upstream_conf)
        upstream_conf[name] = breakdown.get("combined")

        attr, builder = _BUILDERS[name]
        sub = builder.from_dict(estimate or {})
        combined = breakdown.get("combined")
        if combined is not None and cfg.confidence.override_field_confidence:
            sub.confidence = float(combined)
        setattr(pred, attr, sub)
        conf_summary[attr] = breakdown
        traces[name] = trace
        ran_levels.append(name)

        q = _level_quality(breakdown)
        if q is not None:
            quality[name] = q
        if _estimate_is_empty(estimate):
            empty_levels.append(name)
        elif q is not None and q["fraction"] < _HOLLOW_LEVEL_THRESHOLD:
            hollow_levels.append(name)

    pred.stage_context["confidence"] = conf_summary
    pred.stage_context["anticipation_trace"] = traces
    pred.stage_context["thinking"] = cache.stage_context_summary()
    if quality:
        pred.stage_context["level_quality"] = quality
    pred.stage_context["provenance"] = (
        provenance if provenance is not None else build_provenance(cfg))
    if detection_cache is not None:
        pred.stage_context["detection_thinking"] = det_cache.stage_context_summary()

    # Refusal policy: a file with ANY empty requested level, or a temporal
    # level whose valid-frame fraction is below the hollow threshold, is not
    # a usable model prediction — writing it would let skip_existing entomb
    # an infrastructure failure as a capability score.  Flag it parse_error
    # so the driver refuses to write and the segment is retried next run.
    # Partial-but-mostly-valid levels ARE written, with their per-level
    # quality recorded in stage_context["level_quality"].
    if empty_levels:
        pred.stage_context["empty_levels"] = empty_levels
        logger.warning("Anticipation: empty estimates for level(s) %s (%s).",
                       empty_levels, video_id)
    if hollow_levels:
        pred.stage_context["hollow_levels"] = hollow_levels
        logger.warning("Anticipation: hollow rollout (<%d%% valid frames) for "
                       "level(s) %s (%s).",
                       int(_HOLLOW_LEVEL_THRESHOLD * 100), hollow_levels,
                       video_id)
    if ran_levels and (empty_levels or hollow_levels):
        pred.mode = "parse_error"
    return pred
