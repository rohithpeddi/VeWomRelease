"""
Early Detection orchestrator — the staged ``detection`` mode.

Runs s1 (planning) + s2 (P2C-CoT) + optional s3 (reflection) for one
segment and assembles the **Early Detection** half of a
:class:`GlobalPrediction` — the ``mishap`` sub-object.

As it runs it writes every structured output (scene, physics_rules,
mishap, violated_rules, consequence) and the reasoning behind it into the
per-video :class:`~anticipation.common.cache.ThinkingCache`, which the
Anticipation pipeline later consumes via :meth:`ThinkingCache.essence`.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from anticipation.common import frames as F
from anticipation.common import tools_io
from anticipation.common.cache import ThinkingCache
from anticipation.common.schema.global_schema import (
    GlobalPrediction,
    MishapPrediction,
    _coerce_float,
)
from anticipation.common.vlm_runner import VLMRunner
from anticipation.config import AnticipationConfig
from anticipation.detection.pipeline import (
    stage1_planning,
    stage2_detection,
    stage3_reflection,
)

logger = logging.getLogger(__name__)


def _mishap_from_stage2(s2: Dict[str, Any]) -> MishapPrediction:
    # Route through from_dict so will_fail/confidence get tolerant coercion
    # (prompts solicit string booleans like "true or false").
    return MishapPrediction.from_dict({
        "will_fail": s2.get("is_failure_anticipated"),
        "mishap_type": s2.get("mishap_type") or "",
        "mishap_description": s2.get("anticipated_outcome") or "",
        "confidence": s2.get("confidence"),
    })


def _reasoning_dict(s2: Dict[str, Any]) -> Dict[str, Any]:
    """The stage-2 ``reasoning`` field, guarded — VLMs sometimes emit a string."""
    reasoning = s2.get("reasoning")
    return reasoning if isinstance(reasoning, dict) else {}


def _needs_reflection(s2: Dict[str, Any], cfg: AnticipationConfig) -> bool:
    status = s2.get("status")
    if status is None:
        status = _reasoning_dict(s2).get("status", "Unknown")
    conf = _coerce_float(s2.get("confidence"))
    return (
        status in cfg.detection.reflection_trigger_statuses
        or conf < cfg.detection.reflection_confidence_threshold
    )


def run_segment(
    runner: VLMRunner,
    cfg: AnticipationConfig,
    dataset: str,
    video_path: str,
    video_id: str,
    segment_id: int,
    horizon: str,
    cache: Optional[ThinkingCache] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> GlobalPrediction:
    """Run Early Detection for one segment → ``GlobalPrediction`` (mishap).

    ``cache`` is the shared ThinkingCache; when ``None`` an in-memory one is used.
    The caller owns persisting it (so detection + anticipation share one file).
    """
    stages = set(cfg.detection.stages)
    if cache is None:
        cache = ThinkingCache.open(None, "detection", runner.vlm_model,
                                   dataset, video_id,
                                   video_id=video_id, segment_id=segment_id,
                                   horizon=horizon, vlm_model=runner.vlm_model)

    pred = GlobalPrediction(
        video_id=video_id, segment_id=segment_id, dataset=dataset,
        horizon=horizon, mode="detection", vlm_model=runner.vlm_model,
    )

    tool_dir = tools_io.resolve_tool_dir(
        cfg.context_tool_cache_root(), video_id,
        dataset=dataset, segment_id=segment_id,
    )
    frames, roles, timestamps = F.sample_anticipation_frames(video_path, cfg.frames)
    frames, roles, prior_context = F.prepare_batched_frames(
        runner, frames, roles, timestamps, cfg.frames.max_frames_per_query,
    )
    if prior_context:
        cache.write_slot("prior_video_context", prior_context, stage="frames")

    # ── Stage 1: scene + physics-rule planning ───────────────────────
    stage1_data: Dict[str, Any] = {}
    if "s1" in stages:
        stage1_data = stage1_planning.run_stage1(
            runner, frames, video_id,
            prior_context=prior_context,
        )
        scene = stage1_data.get("scene_description", {})
        # Scene perception failed to parse — everything downstream would
        # reason over garbage.  Refuse the segment (driver skips writing
        # parse_error predictions so skip_existing won't mask the retry).
        if isinstance(scene, dict) and scene.get("parse_error"):
            logger.error("Stage 1 scene perception parse failed for %s.", video_id)
            pred.mode = "parse_error"
            pred.raw_response = str(scene.get("raw_response", ""))[:2000]
            return pred
        rules = stage1_data.get("physics_rules", [])
        pred.stage_context = {"scene_description": scene, "physics_rules": rules}
        cache.write_slot("scene", scene, stage="s1")
        cache.write_slot("physics_rules", rules, stage="s1")
        cache.append_thought("s1", "perceive", scene)

    # ── Stage 2: P2C-CoT detection ───────────────────────────────────
    stage2_data: Dict[str, Any] = {}
    if "s2" in stages and stage1_data:
        stage2_data = stage2_detection.run_stage2(
            runner, frames, stage1_data,
            prior_context=prior_context,
        )
        # Stage-2 parse failure → refuse the segment rather than caching an
        # empty mishap the anticipation pipeline would then condition on.
        if stage2_data.get("parse_error"):
            logger.error("Stage 2 detection parse failed for %s.", video_id)
            pred.mode = "parse_error"
            pred.raw_response = str(stage2_data.get("raw_response", ""))[:2000]
            return pred
        pred.mishap = _mishap_from_stage2(stage2_data)
        pred.reasoning = json.dumps(stage2_data.get("reasoning", {}), default=str)
        cache.write_slot("mishap", pred.mishap.to_dict(),
                         confidence=pred.mishap.confidence, stage="s2")
        cache.write_slot("violated_rules", stage2_data.get("violated_rules", []),
                         stage="s2")
        cache.write_slot(
            "consequence",
            _reasoning_dict(stage2_data).get("consequence_projection", ""),
            stage="s2",
        )
        cache.append_thought("s2", "detect", stage2_data.get("reasoning", {}),
                             confidence=pred.mishap.confidence)

    # ── Stage 3: agentic reflection (only if uncertain) ──────────────
    if "s3" in stages and stage2_data and _needs_reflection(stage2_data, cfg):
        # Target the last frames of the context clip (the decision point / PNR).
        # The clip's OWN fps + frame count are what the tool cache is keyed by
        # (both derive from the same segment video at native fps), so indices
        # line up exactly — never assume a fixed fps.
        _dur, clip_fps, clip_nframes = F.probe_video(video_path)
        target_frames = tools_io.end_target_frames(
            clip_nframes, clip_fps, cfg.detection.tool_target_frames_back,
        )
        s3 = stage3_reflection.run_stage3(
            runner, stage2_data, tool_dir, target_frames,
            tool_scope=cfg.detection.tool_scope,
            tool_data_max_chars=cfg.detection.tool_data_max_chars,
        )
        pred.tools_used = s3.get("tools_used", [])
        final = s3.get("final_prediction")
        # A parse-failed reflection must not override the stage-2 prediction.
        if final and not final.get("parse_error"):
            pred.mishap = MishapPrediction.from_dict({
                "will_fail": final.get("is_failure_anticipated",
                                       pred.mishap.will_fail),
                "mishap_type": final.get("mishap_type") or pred.mishap.mishap_type,
                "mishap_description": (final.get("anticipated_outcome")
                                       or pred.mishap.mishap_description),
                "confidence": final.get("confidence", pred.mishap.confidence),
            })
            pred.stage_context["reflection"] = {
                "tool_selection": s3.get("tool_selection"),
                "tool_results": s3.get("tool_results"),
            }
            cache.write_slot("mishap", pred.mishap.to_dict(),
                             confidence=pred.mishap.confidence, stage="s3")
            cache.append_thought("s3", "reflect", final,
                                 confidence=pred.mishap.confidence)

    # Surface a compact cache view in the prediction provenance.
    pred.stage_context["thinking"] = cache.stage_context_summary()
    from anticipation.common.provenance import build_provenance
    pred.stage_context["provenance"] = (
        provenance if provenance is not None else build_provenance(cfg))
    return pred
