"""
Zero-shot detection + **cascaded** anticipation pipelines.

**Detection** (``run_detection_segment``) — genuinely zero-shot:
    A single MLLM call over the pre-PNR frames that fills only the ``mishap``
    sub-object.  Writes the slot into the ThinkingCache so the anticipation
    pipelines can condition on it.
    Prompt from ``configs/prompts/anticipation/zeroshot/detection.yaml``.

**Cascaded anticipation** (``run_anticipation_segment``,
``run_anticipation.py --mode cascaded``):
    Detection-conditioned three-phase prompt chain — each stage consumes the
    previous stage's output plus the detection essence:
      1. Event prediction (single call)
      2. Interaction rollout (K autoregressive calls, conditioned on 1)
      3. Scene graph rollout (K autoregressive calls, conditioned on 1+2)
    Prompts from ``configs/prompts/anticipation/zeroshot/anticipation.yaml``.
    (Historically named ``zero_shot``; renamed because the chain is neither
    single-call nor detection-free.  The true single-pass zero-shot lives in
    ``singlepass_pipeline.py``.)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from anticipation.common import confidence as C
from anticipation.common import frames as F
from anticipation.common import prompts as P
from anticipation.common.cache import ThinkingCache
from anticipation.config import AnticipationConfig, ConfidenceConfig
from anticipation.common.schema.global_schema import (
    INTERACTION_SLOTS,
    TASK_KEYS,
    EventPrediction,
    GlobalPrediction,
    InteractionPrediction,
    MishapPrediction,
    SceneGraphPrediction,
    _coerce_float,
    compact_interaction_view,
    strip_node_geometry,
    normalize_interactions,
)
from anticipation.common.provenance import build_provenance
from anticipation.common.validation import (
    coerce_parsed, heal_estimate, schema_failure_critique, validate_estimate,
)
from anticipation.common.vlm_runner import (
    VLMRunner, VLMParseError, coerce_json_dict, parse_json_from_response,
)

logger = logging.getLogger(__name__)

#: A temporal phase whose valid-frame fraction falls below this is "hollow" —
#: mostly infrastructure failure, not a model prediction.  Same bar as the
#: agent orchestrator and the GT generator's rejection rule.
_HOLLOW_LEVEL_THRESHOLD = 0.5

# ── Task key subsets ────────────────────────────────────────────────────
_DETECTION_KEYS = ["mishap"]
_ANTICIPATION_KEYS = [
    "event_prediction", "interaction_anticipation", "scene_graph_anticipation",
]


# ── Shared helpers ──────────────────────────────────────────────────────

def _estimate_confidence(
    runner: VLMRunner,
    cfg_conf: ConfidenceConfig,
    full_prompt: str,
    frames: List[Any],
    parsed: Dict[str, Any],
    token_info: Optional[Dict[str, Any]],
    subobj_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute the grounded per-field confidence breakdown for one segment.

    Draws ``k`` extra samples when sampling is enabled, then combines the
    logit and sampling signals.  Returns the breakdown dict (keyed by the
    requested task sub-object keys) for storage under ``stage_context``.
    """
    keys = subobj_keys or TASK_KEYS
    samples_parsed: Optional[List[Dict[str, Any]]] = None
    if cfg_conf.sampling and cfg_conf.k > 0:
        try:
            sample_texts = runner.sample(
                full_prompt, frames,
                k=cfg_conf.k,
                temperature=cfg_conf.temperature,
                top_p=cfg_conf.top_p,
            )
            samples_parsed = [parse_json_from_response(t) for t in sample_texts]
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Confidence sampling failed: %s", exc)

    return C.compute_confidence(
        parsed=parsed,
        token_info=token_info if cfg_conf.logit else None,
        samples=samples_parsed,
        subobj_keys=keys,
        w_logit=cfg_conf.w_logit,
        w_sampling=cfg_conf.w_sampling,
        # Coverage scaling: samples are schema-validated inside
        # sampling_confidence and agreement is scaled by valid/requested —
        # invalid generations count against the score.
        requested_k=cfg_conf.k,
    )


def _apply_confidence(pred: GlobalPrediction, breakdown: Dict[str, Any]) -> None:
    """Write each sub-object's combined grounded score into its ``confidence``.

    Only overrides when a grounded ``combined`` value exists; otherwise the
    verbalized self-report already parsed into the field is left untouched.
    """
    key_to_attr = {
        "mishap": pred.mishap,
        "event_prediction": pred.event_prediction,
        "interaction_anticipation": pred.interaction_anticipation,
        "scene_graph_anticipation": pred.scene_graph_anticipation,
    }
    for key, sub in key_to_attr.items():
        combined = (breakdown.get(key) or {}).get("combined")
        if combined is not None:
            sub.confidence = float(combined)


def _query_vlm(
    runner: VLMRunner,
    cfg_conf: ConfidenceConfig,
    full_prompt: str,
    frames: List[Any],
) -> tuple:
    """Query VLM with optional logprob capture.  Returns (raw_text, parsed, token_info)."""
    token_info: Any = None
    if cfg_conf.logit:
        raw, token_info = runner.query_with_logprobs(full_prompt, frames)
    else:
        raw = runner.query(full_prompt, frames)
    parsed = coerce_json_dict(parse_json_from_response(raw))
    return raw, parsed, token_info


def _format_detection_context(cache: ThinkingCache) -> str:
    """Format the detection essence from the ThinkingCache as a text block."""
    essence = cache.essence()
    parts = []
    will_fail = essence.get("will_fail")
    if will_fail is not None:
        parts.append(f"- Will fail: {'Yes' if will_fail else 'No'}")
    mishap_type = essence.get("mishap_type", "")
    if mishap_type:
        parts.append(f"- Mishap type: {mishap_type}")
    outcome = essence.get("anticipated_outcome", "")
    if outcome:
        parts.append(f"- Anticipated outcome: {outcome}")
    violated = essence.get("violated_rules", [])
    if violated:
        parts.append(f"- Violated rules: {json.dumps(violated)}")
    return "\n".join(parts) if parts else "(No detection context available)"


# ═════════════════════════════════════════════════════════════════════════
#  Detection-only zero-shot  (run_early_detection.py --mode zero_shot)
# ═════════════════════════════════════════════════════════════════════════

def run_detection_segment(
    runner: VLMRunner,
    cfg: AnticipationConfig,
    dataset: str,
    video_path: str,
    video_id: str,
    segment_id: int,
    horizon: str,
    cache: Any = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> GlobalPrediction:
    """Run detection-only zero-shot for a single segment.

    Queries the VLM for ``mishap`` only.  Writes the slot into the ``cache``
    so the anticipation pipeline can condition on it.
    Returns a ``GlobalPrediction`` with only the detection sub-objects populated.
    """
    logger.info("[ZS-Detection] START %s seg=%d  horizon=%s",
                video_id, segment_id, horizon)

    logger.debug("[ZS-Detection] Step 1/5: Sampling frames from %s", video_path)
    frames, roles, timestamps = F.sample_anticipation_frames(video_path, cfg.frames)
    frames, roles, prior_context = F.prepare_batched_frames(
        runner, frames, roles, timestamps, cfg.frames.max_frames_per_query,
    )
    logger.debug("[ZS-Detection] Step 1/5: Got %d frames, roles=%s", len(frames), roles)

    logger.debug("[ZS-Detection] Step 2/5: Building detection prompt")
    system_prompt, user_template = P.zeroshot_detection_prompts()
    user_prompt = P.render(
        user_template, frame_descriptions=F.build_frame_descriptions(roles),
    )
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    if prior_context:
        full_prompt = f"{prior_context}\n\n{full_prompt}"
    logger.debug("[ZS-Detection] Prompt length: %d chars", len(full_prompt))

    logger.debug("[ZS-Detection] Step 3/5: Querying VLM (logit=%s)", cfg.confidence.logit)
    raw, parsed, token_info = _query_vlm(runner, cfg.confidence, full_prompt, frames)
    logger.debug("[ZS-Detection] Step 3/5: VLM response length: %d chars", len(str(raw)))

    # Guard: if JSON parsing failed, return an error-mode prediction (not cached).
    if parsed.get("parse_error"):
        logger.error("[ZS-Detection] JSON parse failed for %s seg=%d: %s",
                     video_id, segment_id, str(raw)[:300])
        return GlobalPrediction(
            video_id=video_id, segment_id=segment_id, dataset=dataset,
            horizon=horizon, mode="parse_error", vlm_model=runner.vlm_model,
            raw_response=str(raw)[:2000],
        )

    logger.debug("[ZS-Detection] Step 4/5: Parsing mishap")
    mishap = MishapPrediction.from_dict(parsed.get("mishap"))
    logger.info("[ZS-Detection] Parsed: will_fail=%s, mishap_type=%s",
                mishap.will_fail, mishap.mishap_type)

    pred = GlobalPrediction(
        video_id=video_id, segment_id=segment_id, dataset=dataset,
        horizon=horizon, mode="zero_shot", vlm_model=runner.vlm_model,
        mishap=mishap,
        raw_response=str(raw)[:2000],
    )

    # ── Grounded confidence (detection keys only) ────────────────────
    # Computed BEFORE the cache write so the cached mishap carries the same
    # confidence as the output JSON (anticipation copies it from the cache).
    cfg_conf = cfg.confidence
    if cfg_conf.enabled:
        logger.debug("[ZS-Detection] Computing grounded confidence")
        breakdown = _estimate_confidence(
            runner, cfg_conf, full_prompt, frames, parsed, token_info,
            subobj_keys=_DETECTION_KEYS,
        )
        pred.stage_context["confidence"] = breakdown
        if cfg_conf.override_field_confidence:
            _apply_confidence(pred, breakdown)
        logger.info("[ZS-Detection] Confidence: mishap=%.3f",
                    mishap.confidence or 0.0)

    # Write detection results into the ThinkingCache for anticipation to read.
    if cache is not None:
        logger.debug("[ZS-Detection] Step 5/5: Writing cache slots")
        cache.write_slot("mishap", mishap.to_dict(),
                         confidence=mishap.confidence, stage="zero_shot")
        cache.append_thought("zero_shot_detection", "detect", parsed,
                             confidence=mishap.confidence)

    pred.stage_context["provenance"] = (
        provenance if provenance is not None else build_provenance(cfg))
    logger.info("[ZS-Detection] DONE %s seg=%d", video_id, segment_id)
    return pred


# ═════════════════════════════════════════════════════════════════════════
#  Anticipation — three-phase temporal rollout
#  (run_anticipation.py --mode zero_shot)
# ═════════════════════════════════════════════════════════════════════════

# ── Phase helpers ────────────────────────────────────────────────────

def _run_event_phase(
    runner: VLMRunner,
    cfg_conf: ConfidenceConfig,
    frames: List[Any],
    frame_descriptions: str,
    detection_context: str,
    prior_context: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, Optional[Dict[str, Any]], str, bool]:
    """Phase 1: Single VLM call for event prediction, schema-validated.

    A parsed-but-invalid event (``{}``, unrelated keys, blank ``event``) gets
    ONE retry with a deterministic schema critique appended.  Returns
    ``(parsed, event_dict, raw_response, token_info, full_prompt, is_valid)``
    so the caller can compute grounded confidence and refuse invalid events.
    """
    system_prompt, user_template = P.zeroshot_event_prompts()
    user_prompt = P.render(
        user_template,
        frame_descriptions=frame_descriptions,
        detection_context=detection_context,
    )
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    if prior_context:
        full_prompt = f"{prior_context}\n\n{full_prompt}"

    def _extract(p: Dict[str, Any]) -> Dict[str, Any]:
        sub = p.get("event_prediction", p)
        return sub if isinstance(sub, dict) else {}

    def _check(p: Dict[str, Any]) -> Tuple[bool, str]:
        if p.get("parse_error"):
            return False, "response was not valid JSON"
        return validate_estimate("event", _extract(p))

    effective_prompt = full_prompt
    raw, parsed, token_info = _query_vlm(runner, cfg_conf, full_prompt, frames)
    ok, reason = _check(parsed)
    if not ok:
        logger.warning("[Cascaded] Event phase invalid (%s) — retrying with "
                       "schema critique.", reason)
        retry_prompt = (full_prompt + "\n\n"
                        + schema_failure_critique("event", reason))
        raw, parsed, token_info = _query_vlm(runner, cfg_conf, retry_prompt, frames)
        ok, reason = _check(parsed)
        if ok:
            # The retained answer (and its token_info) came from the retry
            # prompt — downstream confidence sampling must resample THAT
            # generation distribution, not the original prompt's.
            effective_prompt = retry_prompt
        else:
            logger.warning("[Cascaded] Event phase still invalid after schema "
                           "retry (%s).", reason)
    return (parsed, _extract(parsed), str(raw)[:2000], token_info,
            effective_prompt, ok)


def _run_interaction_rollout(
    runner: VLMRunner,
    cfg_conf: ConfidenceConfig,
    frames: List[Any],
    frame_descriptions: str,
    detection_context: str,
    event_context: str,
    prior_context: str,
    rollout_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Phase 2: Autoregressive interaction rollout over K timestamps.

    Returns a dict ready for ``InteractionPrediction.from_dict()``.
    """
    system_prompt, user_template = P.zeroshot_interaction_rollout_prompt()

    fps = rollout_spec.get("fps", 3.0)
    k = int(rollout_spec.get("K", 1) or 1)
    timestamps = rollout_spec.get("timestamps") or [
        round((j + 1) / fps, 4) for j in range(k)
    ]

    seq: List[Dict[str, Any]] = []
    prev_interaction = "(none — first future frame)"
    n_parse_failures = 0
    n_valid = 0

    for i in range(k):
        t = timestamps[i] if i < len(timestamps) else round((i + 1) / fps, 4)
        user_prompt = P.render(
            user_template,
            frame_descriptions=frame_descriptions,
            detection_context=detection_context,
            event_context=event_context,
            prev_interaction=prev_interaction,
            timestamp_sec=f"{t:.2f}",
            frame_index=i + 1,
            total_frames=k,
            fps=fps,
        )
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        if prior_context:
            full_prompt = f"{prior_context}\n\n{full_prompt}"

        # Parse + heal the envelope (bare arrays / flat tuples), then
        # schema-validate; a parsed-but-invalid step gets ONE retry with a
        # deterministic schema critique (same contract as the agent loop).
        raw = runner.query(full_prompt, frames)
        parsed = coerce_parsed(parse_json_from_response(raw), "interactions")
        if parsed is None:
            n_parse_failures += 1
        ok, reason = validate_estimate("interaction", parsed or {})
        if not ok:
            logger.warning("[Cascaded] Interaction step %d/%d invalid (%s) — "
                           "retrying with schema critique.", i + 1, k, reason)
            retry_prompt = (full_prompt + "\n\n"
                            + schema_failure_critique("interaction", reason))
            raw = runner.query(retry_prompt, frames)
            parsed = coerce_parsed(parse_json_from_response(raw), "interactions")
            ok, reason = validate_estimate("interaction", parsed or {})
        parsed = parsed or {}

        inters = normalize_interactions(parsed) if ok else []
        first_i = inters[0] if inters else {s: "" for s in INTERACTION_SLOTS}
        frame = {"frame_index": i, "timestamp_sec": t, "interactions": inters}
        frame.update(first_i)
        frame["confidence"] = _coerce_float(parsed.get("confidence")) if ok else 0.0
        seq.append(frame)

        if ok:
            n_valid += 1
            # Only a VALID frame may become the next step's autoregressive
            # context — junk must not compound across the rollout.
            prev_interaction = json.dumps({"interactions": inters},
                                          ensure_ascii=False)
        else:
            logger.warning("[Cascaded] Interaction step %d/%d invalid after "
                           "retry (%s) — frame left empty; previous valid "
                           "frame kept as rollout context.", i + 1, k, reason)
        logger.debug("[Cascaded] Interaction rollout step %d/%d t=%.2f: "
                     "%d interaction(s), verb=%s obj=%s",
                     i + 1, k, t, len(inters), frame["verb"],
                     frame["primary_object"])

    first = seq[0] if seq else {}
    conf_vals = [f["confidence"] for f in seq if f.get("confidence")]
    return {
        "fps": fps, "n_frames": k, "frames": seq,
        "interactions": first.get("interactions", []),
        "verb": first.get("verb", ""),
        "primary_object": first.get("primary_object", ""),
        "tool_object": first.get("tool_object", ""),
        "destination": first.get("destination", ""),
        "state_change_type": first.get("state_change_type", ""),
        "final_state": first.get("final_state", ""),
        # Sequence confidence = mean of per-frame (verbalized) confidences.
        "confidence": round(sum(conf_vals) / len(conf_vals), 6) if conf_vals else 0.0,
        "parse_failures": n_parse_failures,
        "valid_frames": n_valid,
    }


def _run_scene_graph_rollout(
    runner: VLMRunner,
    cfg_conf: ConfidenceConfig,
    frames: List[Any],
    frame_descriptions: str,
    detection_context: str,
    event_context: str,
    interaction_context: str,
    prior_context: str,
    rollout_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Phase 3: Autoregressive scene graph rollout over K timestamps.

    Returns a dict ready for ``SceneGraphPrediction.from_dict()``.
    """
    system_prompt, user_template = P.zeroshot_scene_graph_rollout_prompt()

    fps = rollout_spec.get("fps", 3.0)
    k = int(rollout_spec.get("K", 1) or 1)
    timestamps = rollout_spec.get("timestamps") or [
        round((j + 1) / fps, 4) for j in range(k)
    ]

    seq: List[Dict[str, Any]] = []
    prev_graph = "(none — first future frame)"
    n_parse_failures = 0
    n_valid = 0

    for i in range(k):
        t = timestamps[i] if i < len(timestamps) else round((i + 1) / fps, 4)
        user_prompt = P.render(
            user_template,
            frame_descriptions=frame_descriptions,
            detection_context=detection_context,
            event_context=event_context,
            interaction_context=interaction_context,
            prev_graph=prev_graph,
            timestamp_sec=f"{t:.2f}",
            frame_index=i + 1,
            total_frames=k,
            fps=fps,
        )
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        if prior_context:
            full_prompt = f"{prior_context}\n\n{full_prompt}"

        # Parse, HEAL dangling endpoints, then schema-validate; a
        # parsed-but-invalid step gets ONE retry with a deterministic schema
        # critique (same contract as the agent loop).
        raw = runner.query(full_prompt, frames)
        parsed = coerce_parsed(parse_json_from_response(raw), None)
        if parsed is None:
            n_parse_failures += 1
        parsed = heal_estimate("scene_graph", parsed) if parsed else parsed
        ok, reason = validate_estimate("scene_graph", parsed or {})
        if not ok:
            logger.warning("[Cascaded] Scene graph step %d/%d invalid (%s) — "
                           "retrying with schema critique.", i + 1, k, reason)
            retry_prompt = (full_prompt + "\n\n"
                            + schema_failure_critique("scene_graph", reason))
            raw = runner.query(retry_prompt, frames)
            parsed = coerce_parsed(parse_json_from_response(raw), None)
            parsed = heal_estimate("scene_graph", parsed) if parsed else parsed
            ok, reason = validate_estimate("scene_graph", parsed or {})
        parsed = parsed if (ok and parsed) else {}

        # Anticipated graphs carry no geometry — future positions cannot be
        # localized; only objects + relations are scored.
        frame = {
            "frame_index": i,
            "timestamp_sec": t,
            "nodes": strip_node_geometry(parsed.get("nodes", []) or []),
            "edges": parsed.get("edges", []) or [],
            "edge_deltas": parsed.get("edge_deltas", []) or [],
            "confidence": _coerce_float(parsed.get("confidence")) if ok else 0.0,
        }
        seq.append(frame)

        if ok:
            n_valid += 1
            # Only a VALID frame may become the next step's autoregressive
            # context — junk must not compound across the rollout.
            prev_graph = json.dumps(
                {"nodes": frame["nodes"], "edges": frame["edges"]},
                ensure_ascii=False,
            )
        else:
            logger.warning("[Cascaded] Scene graph step %d/%d invalid after "
                           "retry (%s) — frame left empty; previous valid "
                           "frame kept as rollout context.", i + 1, k, reason)
        logger.debug("[Cascaded] Scene graph rollout step %d/%d t=%.2f: %d nodes, %d edges",
                     i + 1, k, t, len(frame["nodes"]), len(frame["edges"]))

    conf_vals = [f["confidence"] for f in seq if f.get("confidence")]
    return {
        "fps": fps, "n_frames": k, "frames": seq,
        "nodes": seq[0]["nodes"] if seq else [],
        "edges": seq[0]["edges"] if seq else [],
        # Sequence confidence = mean of per-frame (verbalized) confidences.
        "confidence": round(sum(conf_vals) / len(conf_vals), 6) if conf_vals else 0.0,
        "parse_failures": n_parse_failures,
        "valid_frames": n_valid,
    }


# ── Main entry point ────────────────────────────────────────────────

def run_anticipation_segment(
    runner: VLMRunner,
    cfg: AnticipationConfig,
    dataset: str,
    video_path: str,
    video_id: str,
    segment_id: int,
    horizon: str,
    cache: Any = None,
    detection_cache: Any = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> GlobalPrediction:
    """Run three-phase zero-shot anticipation for a single segment.

    Phase 1: Event prediction (single VLM call)
    Phase 2: Interaction rollout (K autoregressive VLM calls)
    Phase 3: Scene graph rollout (K autoregressive VLM calls)

    Reads detection context from the ``detection_cache`` (or ``cache`` when no
    separate detection cache is provided).  Copies detection sub-objects from
    the detection cache into the returned ``GlobalPrediction`` so it is complete.

    Requires detection to have been run first (ThinkingCache must contain
    ``mishap`` slot).
    """
    logger.info("[Cascaded] START %s seg=%d  horizon=%s",
                video_id, segment_id, horizon)

    # Detection cache defaults to the main cache when not provided
    # (zero_shot path where both share the same namespace).
    det_cache = detection_cache if detection_cache is not None else cache

    # ── Ensure detection context is available ────────────────────────
    if det_cache is not None and not det_cache.has_detection():
        if cfg.forecast.run_detection_if_missing:
            logger.info("[Cascaded] Detection cache missing -- running inline detection")
            det_pred = run_detection_segment(
                runner, cfg, dataset, video_path, video_id, segment_id,
                horizon, cache=det_cache,
            )
            # The inline run can itself fail (JSON parse error → nothing
            # cached); don't silently proceed when detection is required.
            if not det_cache.has_detection():
                msg = (f"Inline detection failed for {video_id} "
                       f"(mode={det_pred.mode}; no mishap slot written).")
                if cfg.forecast.require_detection:
                    raise RuntimeError(msg)
                logger.warning("[Cascaded] %s Proceeding without "
                               "detection context.", msg)
        elif cfg.forecast.require_detection:
            raise RuntimeError(
                f"Detection cache missing for {video_id}. Run early detection "
                f"first (run_early_detection.py --mode zero_shot) or set "
                f"forecast.run_detection_if_missing: true."
            )

    logger.debug("[Cascaded] Step 1: Sampling frames from %s", video_path)
    frames, roles, timestamps = F.sample_anticipation_frames(video_path, cfg.frames)
    frames, roles, prior_context = F.prepare_batched_frames(
        runner, frames, roles, timestamps, cfg.frames.max_frames_per_query,
    )
    frame_descriptions = F.build_frame_descriptions(roles)

    # Build detection context string from cache.
    detection_context = "(No prior detection available)"
    if det_cache is not None:
        detection_context = _format_detection_context(det_cache)

    # Read rollout spec (K, fps, timestamps) from cache.
    rollout_spec = {}
    if cache is not None:
        rollout_spec = cache.read_slot("rollout_spec") or {}
    if not rollout_spec:
        # Fallback: use temporal config defaults.
        tc = cfg.forecast.temporal
        rollout_spec = {"fps": tc.fps, "K": tc.fixed_k,
                        "timestamps": [round((j + 1) / tc.fps, 4)
                                       for j in range(tc.fixed_k)]}
    logger.debug("[Cascaded] Rollout spec: K=%s fps=%s",
                 rollout_spec.get("K"), rollout_spec.get("fps"))

    # ── Phase 1: Event prediction ────────────────────────────────────
    logger.info("[Cascaded] Phase 1: Event prediction")
    (event_parsed, event_dict, event_raw, event_token_info, event_prompt,
     event_ok) = _run_event_phase(
        runner, cfg.confidence, frames, frame_descriptions,
        detection_context, prior_context or "",
    )
    if not event_ok:
        # Parse failure OR schema-invalid after the retry — an invalid event
        # would seed phases 2+3 with junk context, so refuse the segment
        # (not written; skip_existing retries it next run).
        logger.error("[Cascaded] Event phase unusable for %s seg=%d — "
                     "segment refused.", video_id, segment_id)
        return GlobalPrediction(
            video_id=video_id, segment_id=segment_id, dataset=dataset,
            horizon=horizon, mode="parse_error", vlm_model=runner.vlm_model,
            raw_response=event_raw,
        )

    event_pred = EventPrediction.from_dict(event_dict)
    event_context = json.dumps(event_dict, ensure_ascii=False)
    logger.info("[Cascaded] Phase 1 done: event=%s", event_pred.event[:100])

    # Copy detection sub-objects from the detection cache.
    mishap = MishapPrediction()
    if det_cache is not None:
        if det_cache.has("mishap"):
            mishap = MishapPrediction.from_dict(det_cache.read_slot("mishap"))

    # ── Phase 2: Interaction rollout ─────────────────────────────────
    logger.info("[Cascaded] Phase 2: Interaction rollout (K=%s)",
                rollout_spec.get("K"))
    interaction_result = _run_interaction_rollout(
        runner, cfg.confidence, frames, frame_descriptions,
        detection_context, event_context, prior_context or "",
        rollout_spec,
    )
    interaction_pred = InteractionPrediction.from_dict(interaction_result)
    # Compact view — the full frames list (K entries) would ride on EVERY
    # scene-graph rollout step and can alone overflow the context window.
    interaction_context = json.dumps(
        compact_interaction_view(interaction_result), ensure_ascii=False,
    )
    logger.info("[Cascaded] Phase 2 done: %d interaction frames",
                interaction_pred.n_frames)

    # ── Phase 3: Scene graph rollout ─────────────────────────────────
    logger.info("[Cascaded] Phase 3: Scene graph rollout (K=%s)",
                rollout_spec.get("K"))
    sg_result = _run_scene_graph_rollout(
        runner, cfg.confidence, frames, frame_descriptions,
        detection_context, event_context, interaction_context,
        prior_context or "", rollout_spec,
    )
    sg_pred = SceneGraphPrediction.from_dict(sg_result)
    logger.info("[Cascaded] Phase 3 done: %d scene graph frames",
                sg_pred.n_frames)

    # ── Assemble GlobalPrediction ────────────────────────────────────
    pred = GlobalPrediction(
        video_id=video_id, segment_id=segment_id, dataset=dataset,
        horizon=horizon, mode="cascaded", vlm_model=runner.vlm_model,
        mishap=mishap,
        event_prediction=event_pred,
        interaction_anticipation=interaction_pred,
        scene_graph_anticipation=sg_pred,
        raw_response=event_raw,
    )

    # ── Grounded confidence for the event phase (logit / sampling) ───
    if cfg.confidence.enabled:
        breakdown = _estimate_confidence(
            runner, cfg.confidence, event_prompt, frames,
            {"event_prediction": event_dict}, event_token_info,
            subobj_keys=["event_prediction"],
        )
        pred.stage_context["confidence"] = breakdown
        if cfg.confidence.override_field_confidence:
            _apply_confidence(pred, breakdown)

    # ── Quality accounting + refusal policy ──────────────────────────
    # Same bar as the agent orchestrator: a rollout phase with <50%
    # schema-valid frames is "hollow" — mostly infrastructure failure, not a
    # model prediction — and the segment is refused (not written), so
    # skip_existing retries it instead of entombing the failure as a score.
    int_fail = int(interaction_result.get("parse_failures", 0) or 0)
    sg_fail = int(sg_result.get("parse_failures", 0) or 0)
    k = int(rollout_spec.get("K", 1) or 1)
    int_valid = int(interaction_result.get("valid_frames", 0) or 0)
    sg_valid = int(sg_result.get("valid_frames", 0) or 0)
    pred.stage_context["level_quality"] = {
        "interaction": {"valid_frames": int_valid, "K": k,
                        "fraction": round(int_valid / k, 4) if k else 0.0},
        "scene_graph": {"valid_frames": sg_valid, "K": k,
                        "fraction": round(sg_valid / k, 4) if k else 0.0},
    }
    if int_fail or sg_fail:
        pred.stage_context["rollout_parse_failures"] = {
            "interaction": int_fail, "scene_graph": sg_fail, "K": k,
        }
    hollow = [name for name, valid in
              (("interaction", int_valid), ("scene_graph", sg_valid))
              if k > 0 and valid / k < _HOLLOW_LEVEL_THRESHOLD]
    if hollow:
        pred.stage_context["hollow_levels"] = hollow
        logger.error("[Cascaded] Hollow rollout (<%d%% valid frames) for "
                     "level(s) %s (%s seg=%d) — segment refused.",
                     int(_HOLLOW_LEVEL_THRESHOLD * 100), hollow,
                     video_id, segment_id)
        pred.mode = "parse_error"

    if cache is not None:
        pred.stage_context["thinking"] = cache.stage_context_summary()
    pred.stage_context["provenance"] = (
        provenance if provenance is not None else build_provenance(cfg))

    logger.info("[Cascaded] DONE %s seg=%d", video_id, segment_id)
    return pred
