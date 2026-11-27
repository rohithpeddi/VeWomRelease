"""
The Plan → Observe → Reflect loop — the shared engine behind every anticipation
level.

A *level* (event / interaction / scene_graph) is described by a :class:`LevelSpec`
(its sub-object key, prompt file, human label, and a context builder that reads the
ThinkingCache at the right *altitude*). :func:`run_level` then drives the loop:

    PLAN     — given the detection essence + level context, plan what to predict
    OBSERVE  — generate the estimate, VALIDATE it against the level schema,
               measure grounded confidence (P(True) verify probe + sampling
               agreement) — invalid estimates get confidence 0, never a probe
    REFLECT  — if confidence < threshold, critique against the plan and
               re-observe; schema violations get a deterministic critique
    REPLAN   — optionally revise the plan in light of the critique
               (``refine.replan``)

Every PLAN/OBSERVE/REFLECT/REPLAN step is appended to the cache as a thought
(including every temporal-rollout iteration), and the best estimate is written
to the level's slot for downstream levels.  Selection is **validity-first**:
a schema-valid estimate always beats an invalid one regardless of confidence,
and a segment whose every iteration is invalid stores ``{}`` at confidence 0
— junk never becomes downstream/autoregressive context.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from anticipation.common import confidence as C
from anticipation.common import prompts as P
from anticipation.common.cache import ThinkingCache
from anticipation.common.schema.global_schema import (
    INTERACTION_SLOTS,
    normalize_interactions,
    strip_node_geometry,
)
from anticipation.common.vlm_runner import VLMRunner, parse_json_from_response
from anticipation.config import ConfidenceConfig, RefineConfig, TemporalRolloutConfig
from anticipation.common.validation import (
    LIST_WRAP_KEYS as _LIST_WRAP_KEYS,
    coerce_parsed as _coerce_parsed,
    filter_valid_samples,
    heal_estimate,
    schema_failure_critique,
    validate_estimate,
)

logger = logging.getLogger(__name__)


@dataclass
class LevelSpec:
    """Describes one hierarchical anticipation level."""

    name: str                 # "event" | "interaction" | "scene_graph"
    subobj_key: str           # global sub-object key, e.g. "event_prediction"
    prompt_file: str          # configs/prompts/anticipation/<prompt_file>.yaml
    label: str                # human label for verify/critique prompts
    #: Build the level-specific planning context from both caches + detection
    #: essence.  Signature: ``(det_cache, cache, essence) -> str``.
    #:   - *det_cache*: the detection cache (scene, physics_rules, mishap, …)
    #:   - *cache*: the anticipation cache (event, interaction, scene_graph, …)
    #:   - *essence*: the condensed detection summary from det_cache
    context_fn: Callable[[ThinkingCache, ThinkingCache, Dict[str, Any]], str]


# ──────────────────────────────────────────────────────────────────────
# Prompt rendering helpers
# ──────────────────────────────────────────────────────────────────────


def _p(spec: LevelSpec, key: str) -> str:
    return P.level_prompt(spec.prompt_file, key)


def _header(spec: LevelSpec, context: str) -> str:
    return P.render(_p(spec, "context_header"), context=context)


def _augment_header(header: str, cache: ThinkingCache) -> str:
    """Prepend prior-video context and append tool evidence (+ usage guide).

    ``prior_video_context`` comes from batched frame summarization;
    ``tool_evidence`` holds the distilled overview of ALL perception tools;
    ``tool_evidence_detail`` holds the full data the model itself requested
    in the drill-down step.  All are optional — absent slots leave the
    header untouched.
    """
    from anticipation.common.tools_io import evidence_for_prompt

    prior_vc = cache.read_slot("prior_video_context") or ""
    if prior_vc:
        header = f"{prior_vc}\n\n{header}"
    tool_ev = cache.read_slot("tool_evidence")
    if isinstance(tool_ev, dict):
        tool_ev = evidence_for_prompt(tool_ev)
    if tool_ev:
        header = "\n\n".join([
            header,
            P.tool_guide(),
            "## TOOL EVIDENCE (context frames at the decision point)\n"
            + json.dumps(tool_ev, ensure_ascii=False, default=str),
        ])
        detail = cache.read_slot("tool_evidence_detail")
        if isinstance(detail, dict):
            detail = evidence_for_prompt(detail)
        if detail:
            header += (
                "\n\n## DETAILED TOOL EVIDENCE "
                "(complete data for the tools you requested)\n"
                + json.dumps(detail, ensure_ascii=False, default=str)
            )
    return header


def _estimate_prompt(spec: LevelSpec, header: str, plan: str, prior_block: str) -> str:
    return P.render(_p(spec, "estimate"),
                    context_header=header, plan=plan, prior_block=prior_block)


# ──────────────────────────────────────────────────────────────────────
# Single-step primitives
# ──────────────────────────────────────────────────────────────────────


def _plan(runner: VLMRunner, frames: List[Any], spec: LevelSpec, header: str,
          **extra: Any) -> str:
    """PLAN step — what to predict at this altitude. Returns a short plan string.

    ``extra`` supplies additional template values (e.g. ``fps``,
    ``total_frames``, ``horizon_sec`` for the temporal L2/L3 plan prompts).
    An empty or failed plan is retried ONCE; a still-empty plan is logged
    loudly and recorded by the caller as a ``plan_failed`` thought so the gap
    is auditable, not silent.
    """
    prompt = P.render(_p(spec, "plan"), context_header=header, **extra)
    for attempt in (1, 2):
        try:
            plan = runner.query(prompt, frames).strip()
            if plan:
                return plan
            logger.warning("Level %s PLAN came back empty (attempt %d/2).",
                           spec.name, attempt)
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Level %s PLAN failed (attempt %d/2): %s",
                           spec.name, attempt, exc)
    return ""


def _replan(runner: VLMRunner, frames: List[Any], spec: LevelSpec,
            header: str, plan: str, critique: str) -> str:
    """REPLAN step — revise the plan in light of a critique.

    Uses the level's ``replan`` prompt.  Best-effort: a missing prompt key,
    an empty response, or a query failure all keep the existing plan.
    """
    try:
        template = _p(spec, "replan")
    except KeyError:
        return plan
    try:
        out = runner.query(
            P.render(template, context_header=header, plan=plan,
                     critique_text=critique or "(no critique)"),
            frames,
        ).strip()
        return out or plan
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Level %s REPLAN failed: %s", spec.name, exc)
        return plan


#: Appended to a re-query after a JSON parse failure.  One retry only — a
#: model that fails twice on the same prompt is not going to comply.
_STRICT_JSON_SUFFIX = (
    "\n\nIMPORTANT: Your previous reply was not valid JSON. Respond with ONLY "
    "the JSON object — no prose, no markdown fences, no reasoning text."
)


def _query_json_retry(
    runner: VLMRunner, prompt: str, frames: List[Any], what: str,
    list_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Query → parse JSON; on failure, retry once with a strict-JSON reminder.

    A bare top-level array is accepted and wrapped under ``list_key`` (models
    often drop the enclosing object).  A truly **empty** response is not
    retried: it means the backend generated zero tokens (context overflow or
    immediate EOS — see the backend's "Empty VLM generation" warning), and a
    strict-JSON reminder only makes the prompt longer.

    Returns ``{}`` when all attempts fail — the parse-error sentinel dict
    must never masquerade as a valid estimate.
    """
    text = runner.query(prompt, frames)
    result = _coerce_parsed(parse_json_from_response(text), list_key)
    if result is not None:
        return result
    if not text.strip():
        logger.warning(
            "%s: EMPTY response — no generation budget or immediate EOS "
            "(see the backend 'Empty VLM generation' warning above for token "
            "counts); not retrying.", what,
        )
        # Full postmortem material into the DEBUG-level run log file.
        logger.debug(
            "%s: EMPTY-response postmortem — model=%s n_frames=%d "
            "prompt_chars=%d\nPROMPT HEAD:\n%s\nPROMPT TAIL:\n%s",
            what, getattr(runner, "vlm_model", "?"), len(frames or []),
            len(prompt), prompt[:1500], prompt[-1500:],
        )
        return {}
    logger.warning("%s: JSON parse failed (len=%d, head=%r) — retrying with "
                   "strict-JSON reminder.", what, len(text), text[:160])
    text = runner.query(prompt + _STRICT_JSON_SUFFIX, frames)
    result = _coerce_parsed(parse_json_from_response(text), list_key)
    if result is not None:
        return result
    logger.warning("%s: JSON parse failed again after retry — giving up.", what)
    return {}


def _observe(
    runner: VLMRunner, frames: List[Any], spec: LevelSpec,
    header: str, plan: str, prior_block: str,
) -> Dict[str, Any]:
    """OBSERVE step — generate the structured estimate.

    Returns ``{}`` on a JSON parse failure (after one strict-JSON retry).
    """
    return _query_json_retry(
        runner, _estimate_prompt(spec, header, plan, prior_block), frames,
        f"Level {spec.name} OBSERVE",
        list_key=_LIST_WRAP_KEYS.get(spec.name),
    )


def _observe_validated(
    runner: VLMRunner, frames: List[Any], spec: LevelSpec,
    header: str, plan: str, prior_block: str,
) -> Tuple[Dict[str, Any], bool, str]:
    """OBSERVE + deterministic schema validation, with one schema retry.

    A parsed-but-invalid estimate (``{}``, unrelated keys, empty content) is
    re-queried once with an explicit schema-failure critique — a formatting
    failure needs a deterministic reminder, not a confidence probe.  Returns
    ``(estimate, is_valid, invalid_reason)``.
    """
    estimate = heal_estimate(spec.name, _observe(runner, frames, spec, header, plan, prior_block))
    ok, reason = validate_estimate(spec.name, estimate)
    if ok:
        return estimate, True, ""
    logger.warning("Level %s OBSERVE invalid (%s) — retrying with schema "
                   "critique.", spec.name, reason)
    retry_block = _render_prior_block(
        spec, estimate, schema_failure_critique(spec.name, reason))
    estimate = heal_estimate(spec.name, _observe(runner, frames, spec, header, plan, retry_block))
    ok, reason = validate_estimate(spec.name, estimate)
    if not ok:
        logger.warning("Level %s OBSERVE still invalid after schema retry "
                       "(%s).", spec.name, reason)
    return estimate, ok, reason


def _verify(
    runner: VLMRunner, frames: List[Any], spec: LevelSpec,
    header: str, estimate: Dict[str, Any],
) -> Optional[float]:
    """P(True) self-verification probe → P(Yes) (logit-grounded), or None."""
    prompt = P.render(
        _p(spec, "verify"), context_header=header, task_label=spec.label,
        estimate_json=json.dumps(estimate, ensure_ascii=False),
    )
    return runner.yes_no(prompt, frames)


def _reflect(
    runner: VLMRunner, frames: List[Any], spec: LevelSpec,
    header: str, plan: str, estimate: Dict[str, Any],
) -> str:
    prompt = P.render(
        _p(spec, "critique"), context_header=header, plan=plan,
        task_label=spec.label, estimate_json=json.dumps(estimate, ensure_ascii=False),
    )
    try:
        return runner.query(prompt, frames).strip()
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Level %s REFLECT failed: %s", spec.name, exc)
        return ""


def _sampling_agreement(
    runner: VLMRunner, frames: List[Any], spec: LevelSpec,
    header: str, plan: str, prior_block: str, estimate: Dict[str, Any],
    conf_cfg: ConfidenceConfig,
) -> Optional[float]:
    """Distribution-grounded agreement of ``estimate`` across k resamples.

    Samples pass through the SAME coercion + schema validation as the primary
    observation (:func:`filter_valid_samples`) — ``{}`` or off-schema samples
    can never count toward agreement, and healed bare-array samples are no
    longer discarded.
    """
    prompt = _estimate_prompt(spec, header, plan, prior_block)
    try:
        texts = runner.sample(prompt, frames, k=conf_cfg.k,
                              temperature=conf_cfg.temperature, top_p=conf_cfg.top_p)
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Level %s sampling failed: %s", spec.name, exc)
        return None
    if not texts:
        return None
    valid = filter_valid_samples(
        [parse_json_from_response(t) for t in texts], spec.name)
    if len(valid) < len(texts):
        logger.warning("Level %s sampling: %d/%d samples valid — coverage "
                       "counts against agreement.", spec.name, len(valid),
                       len(texts))
    samples = [{spec.subobj_key: p} for p in valid]
    # Coverage scaling happens inside sampling_confidence: agreement over the
    # valid samples × valid/requested — invalid generations count against.
    sc = C.sampling_confidence({spec.subobj_key: estimate}, samples,
                               [spec.subobj_key], requested_k=conf_cfg.k)
    return (sc.get(spec.subobj_key) or {}).get("agreement")


def _render_prior_block(spec: LevelSpec, estimate: Dict[str, Any], critique: str) -> str:
    return P.render(
        _p(spec, "prior_block"),
        estimate_json=json.dumps(estimate, ensure_ascii=False),
        critique_text=critique or "(no critique available)",
    )


def _better_candidate(
    cand_valid: bool, cand_conf: Optional[float],
    best_valid: Optional[bool], best_conf: Optional[float],
) -> bool:
    """Selection rule for best-of-iterations — **validity first**.

    * A schema-valid candidate always beats an invalid incumbent (and an
      invalid candidate never displaces a valid one) — confidence is not
      comparable across the validity boundary.
    * Within the same validity class: two scored candidates compare by
      confidence; a scored candidate beats an unscored one (and is never
      displaced by one); two unscored candidates prefer the latest (most
      refined).

    ``best_valid is None`` means no incumbent yet.
    """
    if best_valid is None:
        return True
    if cand_valid != best_valid:
        return cand_valid
    if cand_conf is not None and best_conf is not None:
        return cand_conf > best_conf
    if cand_conf is not None:
        return True          # scored beats unscored
    if best_conf is not None:
        return False         # unscored never displaces scored
    return True              # both unscored → latest (most refined) wins


# ──────────────────────────────────────────────────────────────────────
# The loop
# ──────────────────────────────────────────────────────────────────────


def run_level(
    runner: VLMRunner,
    frames: List[Any],
    spec: LevelSpec,
    cache: ThinkingCache,
    conf_cfg: ConfidenceConfig,
    refine_cfg: RefineConfig,
    det_cache: Optional[ThinkingCache] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Run PLAN → OBSERVE → REFLECT (→ REPLAN) for one level.

    Parameters
    ----------
    cache : ThinkingCache
        The anticipation cache (read-write).  Level slots (event, interaction,
        scene_graph) and thoughts are written here.
    det_cache : ThinkingCache, optional
        The detection cache (read-only).  ``essence()``, ``scene``, and
        ``physics_rules`` are read from here.  Falls back to ``cache`` when
        not provided (zero_shot shared namespace).

    Returns ``(best_estimate, confidence_breakdown, trace)``.  When every
    iteration failed validation, ``best_estimate`` is ``{}`` at confidence
    0.0 — invalid content is never exposed to downstream levels.
    """
    _det = det_cache if det_cache is not None else cache
    essence = _det.essence()
    context = spec.context_fn(_det, cache, essence)
    # Inject prior video context + precomputed tool evidence.
    header = _augment_header(_header(spec, context), cache)

    plan = _plan(runner, frames, spec, header)
    cache.append_thought("forecast", "plan",
                         {"level": spec.name, "plan": plan,
                          "plan_failed": not plan})

    refine_on = refine_cfg.enabled and spec.name in refine_cfg.tasks
    # Blind-refinement guard: with neither the P(True) probe nor sampling
    # there is NO ranking signal — the threshold can never stop the loop and
    # "latest candidate wins" is not evidence of improvement.  One iteration.
    if refine_on and not (refine_cfg.verify or conf_cfg.sampling):
        logger.warning(
            "Level %s: refine.enabled but refine.verify and "
            "confidence.sampling are both off — no ranking signal exists, "
            "so iterative refinement is disabled (single observation).",
            spec.name)
        refine_on = False
    iters = refine_cfg.max_iters if refine_on else 1
    prior_block = ""
    estimate, est_ok, est_reason = _observe_validated(
        runner, frames, spec, header, plan, prior_block)

    best_estimate: Dict[str, Any] = estimate
    best_breakdown: Dict[str, Any] = {"combined": None, "logit": None,
                                      "sampling": None, "valid": est_ok}
    best_valid: Optional[bool] = None
    best_conf: Optional[float] = None
    trace: List[Dict[str, Any]] = []

    for it in range(iters):
        if est_ok:
            p_true = (_verify(runner, frames, spec, header, estimate)
                      if refine_cfg.verify else None)
            agreement = (_sampling_agreement(runner, frames, spec, header, plan,
                                             prior_block, estimate, conf_cfg)
                         if conf_cfg.sampling else None)
            combined = C.combine_signals(p_true, agreement,
                                         w_logit=conf_cfg.w_logit,
                                         w_sampling=conf_cfg.w_sampling)
        else:
            # Structurally invalid — confidence is 0 by definition; running
            # the P(True) probe on junk is how {} used to score 0.99.
            p_true, agreement, combined = None, None, 0.0

        breakdown = {"combined": combined, "logit": p_true,
                     "sampling": agreement, "iteration": it, "valid": est_ok}
        if not est_ok:
            breakdown["invalid_reason"] = est_reason
        trace.append({"iteration": it, "estimate": estimate, "logit": p_true,
                      "sampling": agreement, "combined": combined,
                      "valid": est_ok,
                      **({"invalid_reason": est_reason} if not est_ok else {})})
        cache.append_thought("forecast", "observe",
                             {"level": spec.name, "estimate": estimate,
                              "combined": combined, "valid": est_ok,
                              **({"invalid_reason": est_reason}
                                 if not est_ok else {})},
                             confidence=combined)

        if _better_candidate(est_ok, combined, best_valid, best_conf):
            best_estimate, best_breakdown = estimate, breakdown
            best_valid, best_conf = est_ok, combined

        if (est_ok and combined is not None
                and combined >= refine_cfg.threshold):
            break
        if it == iters - 1:
            break

        if not est_ok:
            # Schema violations get a deterministic critique — no VLM call.
            critique = schema_failure_critique(spec.name, est_reason)
        else:
            critique = (_reflect(runner, frames, spec, header, plan, estimate)
                        if refine_cfg.critique else "")
        cache.append_thought("forecast", "reflect",
                             {"level": spec.name, "critique": critique,
                              "iteration": it, "deterministic": not est_ok})
        if est_ok and refine_cfg.replan and critique:
            new_plan = _replan(runner, frames, spec, header, plan, critique)
            if new_plan and new_plan != plan:
                plan = new_plan
                cache.append_thought("forecast", "replan",
                                     {"level": spec.name, "plan": plan,
                                      "iteration": it})
        prior_block = _render_prior_block(spec, estimate, critique)
        estimate, est_ok, est_reason = _observe_validated(
            runner, frames, spec, header, plan, prior_block)

    if not best_valid:
        # Every iteration failed validation — store the empty estimate at
        # confidence 0 so downstream levels and the scorer never consume junk.
        best_estimate = {}
        best_breakdown = {**best_breakdown, "combined": 0.0}
    cache.write_slot(spec.name, best_estimate,
                     confidence=best_breakdown.get("combined"), stage="forecast")
    logger.info("Level %s: combined=%s (logit=%s sampling=%s valid=%s) over "
                "%d iter(s)",
                spec.name, best_breakdown.get("combined"),
                best_breakdown.get("logit"), best_breakdown.get("sampling"),
                best_valid, len(trace))
    return best_estimate, best_breakdown, trace


# ──────────────────────────────────────────────────────────────────────
# Temporal rollout — predict K steps at fps, PNR → event end.
# Works for both L2 (interaction) and L3 (scene graph).
# ──────────────────────────────────────────────────────────────────────

# ── Per-level frame assemblers ───────────────────────────────────────
# A frame_assembler converts a raw VLM dict into the canonical frame dict
# stored in result["frames"].  A prev_serializer converts the frame dict
# into a JSON string fed as $prev_step context to the next rollout step.


def _sg_frame_assembler(i: int, t: float, best: Dict[str, Any],
                        combined: Optional[float]) -> Dict[str, Any]:
    # Anticipated graphs carry no geometry — future positions cannot be
    # localized; only objects + relations are scored.
    return {
        "frame_index": i, "timestamp_sec": t,
        "nodes": strip_node_geometry(best.get("nodes", []) or []),
        "edges": best.get("edges", []) or [],
        "edge_deltas": best.get("edge_deltas", []) or [],
        "confidence": combined,
    }


def _sg_prev_serializer(frame: Dict[str, Any]) -> str:
    return json.dumps({"nodes": frame["nodes"], "edges": frame["edges"]},
                      ensure_ascii=False)


def _sg_result_assembler(fps: float, k: int,
                         seq: List[Dict[str, Any]],
                         seq_conf: Optional[float]) -> Dict[str, Any]:
    return {
        "fps": fps, "n_frames": k, "frames": seq,
        "nodes": seq[0]["nodes"] if seq else [],
        "edges": seq[0]["edges"] if seq else [],
        "confidence": seq_conf,
    }


#: Sanity bound on concurrent interactions kept per frame.  The prompt asks
#: for one entry per distinct interaction up to THIS cap (the prompt states
#: the cap explicitly), because each frame's full list feeds the next rollout
#: step autoregressively (prev_step), so a degenerate many-entry generation
#: would compound across the whole rollout.  Entries are salience-ordered
#: (primary first), so clipping keeps the most important ones.
_MAX_INTERACTIONS_PER_FRAME = 8


def _interaction_frame_assembler(i: int, t: float, best: Dict[str, Any],
                                 combined: Optional[float]) -> Dict[str, Any]:
    # Only the multi-interaction shape ({"interactions": [...]}) is accepted;
    # the flat fields are a derived mirror of interactions[0] (the primary).
    inters = normalize_interactions(best)
    if len(inters) > _MAX_INTERACTIONS_PER_FRAME:
        logger.warning(
            "Interaction step %d: %d concurrent interactions — keeping the "
            "%d most salient.", i, len(inters), _MAX_INTERACTIONS_PER_FRAME,
        )
        inters = inters[:_MAX_INTERACTIONS_PER_FRAME]
    if not inters and best:
        logger.warning(
            "Interaction step %d: response has no 'interactions' list "
            "(old flat shape is not accepted) — frame left empty. Keys: %s",
            i, list(best)[:8],
        )
    first = inters[0] if inters else {s: "" for s in INTERACTION_SLOTS}
    frame = {"frame_index": i, "timestamp_sec": t, "interactions": inters}
    frame.update(first)
    frame["confidence"] = combined
    return frame


def _interaction_prev_serializer(frame: Dict[str, Any]) -> str:
    return json.dumps({"interactions": frame.get("interactions", [])},
                      ensure_ascii=False)


def _interaction_result_assembler(fps: float, k: int,
                                  seq: List[Dict[str, Any]],
                                  seq_conf: Optional[float]) -> Dict[str, Any]:
    first = seq[0] if seq else {}
    return {
        "fps": fps, "n_frames": k, "frames": seq,
        "interactions": first.get("interactions", []),
        "verb": first.get("verb", ""),
        "primary_object": first.get("primary_object", ""),
        "tool_object": first.get("tool_object", ""),
        "destination": first.get("destination", ""),
        "state_change_type": first.get("state_change_type", ""),
        "final_state": first.get("final_state", ""),
        "confidence": seq_conf,
    }


# Bundled assemblers keyed by level name for easy lookup.
_TEMPORAL_ASSEMBLERS = {
    "scene_graph": (_sg_frame_assembler, _sg_prev_serializer, _sg_result_assembler),
    "interaction": (_interaction_frame_assembler, _interaction_prev_serializer,
                    _interaction_result_assembler),
}


# ── Rollout primitives (level-agnostic) ──────────────────────────────

def _rollout_prompt(spec, header, plan, t, i, k, fps, prev_step, prior_block):
    return P.render(
        _p(spec, "rollout"), context_header=header, plan=plan,
        timestamp_sec=f"{t:.2f}", frame_index=i, total_frames=k, fps=fps,
        prev_step=prev_step,
        # Legacy placeholders so existing scene-graph prompts keep working.
        prev_graph=prev_step, prev_interaction=prev_step,
        prior_block=prior_block,
    )


def _rollout_step(runner, frames, spec, header, plan, t, i, k, fps, prev_step, prior_block):
    return _query_json_retry(
        runner,
        _rollout_prompt(spec, header, plan, t, i, k, fps, prev_step, prior_block),
        frames, f"Rollout {spec.name} (t={t})",
        list_key=_LIST_WRAP_KEYS.get(spec.name),
    )


def _rollout_step_validated(runner, frames, spec, header, plan, t, i, k, fps,
                            prev_step, prior_block):
    """Rollout step + deterministic schema validation, with one schema retry.

    Returns ``(step_result, is_valid, invalid_reason)``.
    """
    step = heal_estimate(spec.name, _rollout_step(
        runner, frames, spec, header, plan, t, i, k, fps, prev_step, prior_block))
    ok, reason = validate_estimate(spec.name, step)
    if ok:
        return step, True, ""
    logger.warning("Rollout %s (t=%s) invalid (%s) — retrying with schema "
                   "critique.", spec.name, t, reason)
    retry_block = _render_prior_block(
        spec, step, schema_failure_critique(spec.name, reason))
    step = heal_estimate(spec.name, _rollout_step(
        runner, frames, spec, header, plan, t, i, k, fps, prev_step, retry_block))
    ok, reason = validate_estimate(spec.name, step)
    return step, ok, reason


def _rollout_verify(runner, frames, spec, header, t, i, k, graph,
                    plan: str = "", prev_step: str = ""):
    """P(True) probe at a timestep — given the transition it must judge.

    Like the critique, the verifier receives the trajectory plan and the
    previous predicted state: without them it cannot assess timing, edge
    deltas, or autoregressive consistency — only surface plausibility.
    """
    prompt = P.render(
        _p(spec, "rollout_verify"), context_header=header,
        timestamp_sec=f"{t:.2f}", frame_index=i, total_frames=k,
        estimate_json=json.dumps(graph, ensure_ascii=False),
        plan=plan or "(no plan available)",
        prev_step=prev_step or "(none — first future frame)",
    )
    return runner.yes_no(prompt, frames)


def _rollout_critique(runner, frames, spec, header, t, i, k, graph,
                      plan: str = "", prev_step: str = "",
                      conf_detail: Optional[Dict[str, Any]] = None):
    """REFLECT at a timestep — now given the state it must critique against.

    The prompt asks for "an implausible change from the previous frame" and
    "bad timing", which is only judgeable with the temporal plan, the
    previous predicted step, and the confidence breakdown in hand.
    """
    prompt = P.render(
        _p(spec, "rollout_critique"), context_header=header,
        timestamp_sec=f"{t:.2f}", frame_index=i, total_frames=k,
        estimate_json=json.dumps(graph, ensure_ascii=False),
        plan=plan or "(no plan available)",
        prev_step=prev_step or "(none — first future frame)",
        confidence_detail=json.dumps(conf_detail or {}, ensure_ascii=False),
    )
    try:
        return runner.query(prompt, frames).strip()
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Rollout REFLECT failed at t=%s: %s", t, exc)
        return ""


def _rollout_sampling(runner, frames, spec, header, plan, t, i, k, fps,
                      prev_step, prior_block, step_result, conf_cfg):
    """Sampling agreement for one rollout step — same validation as primary."""
    prompt = _rollout_prompt(spec, header, plan, t, i, k, fps, prev_step, prior_block)
    try:
        texts = runner.sample(prompt, frames, k=conf_cfg.k,
                              temperature=conf_cfg.temperature, top_p=conf_cfg.top_p)
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Rollout sampling failed at t=%s: %s", t, exc)
        return None
    if not texts:
        return None
    valid = filter_valid_samples(
        [parse_json_from_response(x) for x in texts], spec.name)
    if len(valid) < len(texts):
        logger.warning("Rollout %s sampling at t=%s: %d/%d samples valid — "
                       "coverage counts against agreement.",
                       spec.name, t, len(valid), len(texts))
    samples = [{spec.subobj_key: p} for p in valid]
    # Coverage scaling happens inside sampling_confidence (valid/requested).
    sc = C.sampling_confidence({spec.subobj_key: step_result}, samples,
                               [spec.subobj_key], requested_k=conf_cfg.k)
    return (sc.get(spec.subobj_key) or {}).get("agreement")


# ── The generalised temporal rollout loop ────────────────────────────

def run_temporal_rollout(
    runner: VLMRunner,
    frames: List[Any],
    spec: LevelSpec,
    cache: ThinkingCache,
    conf_cfg: ConfidenceConfig,
    refine_cfg: RefineConfig,
    det_cache: Optional[ThinkingCache] = None,
    temporal_cfg: Optional[TemporalRolloutConfig] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Autoregressive rollout of K future steps at ``fps`` for any level.

    Works for both L2 (interaction) and L3 (scene graph).  Level-specific
    frame packing and prev-step serialisation are handled by the assemblers
    registered in ``_TEMPORAL_ASSEMBLERS[spec.name]``.

    Robustness contract:

    * every step is schema-validated; an invalid step gets confidence 0.0,
      is stored as an EMPTY frame, and **never becomes the autoregressive
      ``prev_step`` context** (the last valid frame remains the reference);
    * every refine iteration (estimate scores, validity, critiques) is
      persisted — as cache thoughts and in the returned trace;
    * the sequence confidence penalizes missing steps/signals via
      :func:`anticipation.common.confidence.aggregate_sequence_confidence`
      instead of averaging only the scored steps.

    Parameters
    ----------
    cache : ThinkingCache
        The anticipation cache (read-write).  ``rollout_spec`` (and, for L3,
        the optional ``observed_graph`` PNR baseline) are read from here; the
        level's slot and thoughts are written here.
    det_cache : ThinkingCache, optional
        The detection cache (read-only).  ``essence()``, ``scene``, etc.
        Falls back to ``cache`` when not provided.
    temporal_cfg : TemporalRolloutConfig, optional
        Honors ``temporal_consistency_check`` (the consistency/transition
        terms are skipped when it is false).  Defaults to computing them.
    """
    frame_assembler, prev_serializer, result_assembler = _TEMPORAL_ASSEMBLERS[spec.name]

    _det = det_cache if det_cache is not None else cache
    essence = _det.essence()
    # Inject prior video context + precomputed tool evidence.
    header = _augment_header(
        _header(spec, spec.context_fn(_det, cache, essence)), cache,
    )

    # Read the rollout spec BEFORE planning so the plan prompt's $fps/$total_frames resolve.
    rs = cache.read_slot("rollout_spec") or {}
    fps = rs.get("fps", 3.0)
    k = int(rs.get("K", 1) or 1)
    timestamps = rs.get("timestamps") or [round((j + 1) / fps, 4) for j in range(k)]
    horizon_sec = round(k / fps, 2) if fps else 0.0

    plan = _plan(runner, frames, spec, header,
                 fps=fps, total_frames=k, horizon_sec=horizon_sec)
    cache.append_thought("forecast", "plan",
                         {"level": spec.name, "plan": plan,
                          "plan_failed": not plan})

    refine_on = refine_cfg.enabled and spec.name in refine_cfg.tasks
    # Blind-refinement guard — same rule as run_level: no signal, no loop.
    if refine_on and not (refine_cfg.verify or conf_cfg.sampling):
        logger.warning(
            "Temporal %s: refine.enabled but refine.verify and "
            "confidence.sampling are both off — no ranking signal exists, "
            "so per-step refinement is disabled (single pass per step).",
            spec.name)
        refine_on = False
    iters = refine_cfg.max_iters if refine_on else 1

    seq: List[Dict[str, Any]] = []
    per_step: List[Optional[float]] = []
    valid_flags: List[bool] = []
    trace: List[Dict[str, Any]] = []

    # First-step reference: for L3 the pipeline stores a structured graph of
    # the OBSERVED decision-point state (slot ``observed_graph``), so the
    # first future frame's ``edge_deltas`` have a real baseline instead of
    # "(none)".  When the baseline carries canonical nodes/edges it is also
    # PREPENDED to the sequence for consistency/transition scoring, so the
    # first future frame's transition is actually checked against it.
    prev_step = "(none — first future frame)"
    baseline_frame: Optional[Dict[str, Any]] = None
    if spec.name == "scene_graph":
        baseline = cache.read_slot("observed_graph")
        if isinstance(baseline, dict) and baseline:
            prev_step = json.dumps(baseline, ensure_ascii=False)
            if baseline.get("nodes"):
                baseline_frame = {"nodes": baseline.get("nodes") or [],
                                  "edges": baseline.get("edges") or [],
                                  "edge_deltas": []}

    replanned = False  # at most one mid-rollout replan (cost bound)

    for i in range(k):
        t = timestamps[i] if i < len(timestamps) else round((i + 1) / fps, 4)
        prior_block = ""
        best_step: Dict[str, Any] = {}
        best_combined: Optional[float] = None
        best_valid: Optional[bool] = None
        best_it = -1
        frame_trace: Dict[str, Any] = {"frame_index": i, "timestamp_sec": t,
                                       "iterations": [], "critiques": []}
        for it in range(iters):
            step_result, ok, reason = _rollout_step_validated(
                runner, frames, spec, header, plan, t, i + 1, k, fps,
                prev_step, prior_block)
            if ok:
                p_true = (_rollout_verify(runner, frames, spec, header, t,
                                          i + 1, k, step_result,
                                          plan=plan, prev_step=prev_step)
                          if refine_cfg.verify else None)
                agree = (_rollout_sampling(runner, frames, spec, header, plan,
                                           t, i + 1, k, fps, prev_step,
                                           prior_block, step_result, conf_cfg)
                         if conf_cfg.sampling else None)
                combined = C.combine_signals(p_true, agree,
                                             w_logit=conf_cfg.w_logit,
                                             w_sampling=conf_cfg.w_sampling)
            else:
                p_true, agree, combined = None, None, 0.0

            frame_trace["iterations"].append(
                {"iteration": it, "logit": p_true, "sampling": agree,
                 "combined": combined, "valid": ok,
                 **({"invalid_reason": reason} if not ok else {})})
            cache.append_thought(
                "forecast", "observe",
                {"level": spec.name, "timestamp_sec": t, "iteration": it,
                 "estimate": step_result, "combined": combined, "valid": ok,
                 **({"invalid_reason": reason} if not ok else {})},
                confidence=combined)

            if _better_candidate(ok, combined, best_valid, best_combined):
                best_step, best_combined = step_result, combined
                best_valid, best_it = ok, it

            if ok and combined is not None and combined >= refine_cfg.threshold:
                break
            if it == iters - 1:
                break

            if not ok:
                critique = schema_failure_critique(spec.name, reason)
            else:
                critique = (_rollout_critique(
                                runner, frames, spec, header, t, i + 1, k,
                                step_result, plan=plan, prev_step=prev_step,
                                conf_detail={"logit": p_true, "sampling": agree,
                                             "combined": combined})
                            if refine_cfg.critique else "")
            frame_trace["critiques"].append(critique)
            cache.append_thought("forecast", "reflect",
                                 {"level": spec.name, "timestamp_sec": t,
                                  "iteration": it, "critique": critique,
                                  "deterministic": not ok})
            if (ok and refine_cfg.replan and critique and not replanned):
                new_plan = _replan(runner, frames, spec, header, plan, critique)
                if new_plan and new_plan != plan:
                    plan = new_plan
                    replanned = True
                    cache.append_thought("forecast", "replan",
                                         {"level": spec.name,
                                          "timestamp_sec": t, "plan": plan})
            prior_block = _render_prior_block(spec, step_result, critique)

        if best_valid:
            frame = frame_assembler(i, t, best_step, best_combined)
            # Only a VALID frame may become the next step's autoregressive
            # context — junk must not compound across the rollout.
            prev_step = prev_serializer(frame)
            per_step.append(best_combined)
            valid_flags.append(True)
        else:
            # All iterations invalid → empty frame at confidence 0.0; the
            # previous valid frame (or the observed baseline) remains the
            # prev_step context for the next step.
            frame = frame_assembler(i, t, {}, 0.0)
            per_step.append(0.0)
            valid_flags.append(False)
        frame_trace["combined"] = frame["confidence"]
        frame_trace["valid"] = bool(best_valid)
        frame_trace["chosen_iteration"] = best_it
        seq.append(frame)
        trace.append(frame_trace)

    check_consistency = (temporal_cfg.temporal_consistency_check
                         if temporal_cfg is not None else True)
    # Score the sequence WITH the observed baseline prepended (when one
    # exists) so the first future frame's transition is checked against the
    # decision-point state, not skipped.
    score_seq = ([baseline_frame] + seq) if baseline_frame else seq
    consistency = C.temporal_consistency(score_seq) if check_consistency else None
    transition = (C.transition_quality(score_seq)
                  if (check_consistency and spec.name == "scene_graph") else None)
    static = (C.is_static_sequence(score_seq)
              if spec.name == "scene_graph" else False)
    signals_enabled = bool(refine_cfg.verify or conf_cfg.sampling)
    seq_conf, agg_detail = C.aggregate_sequence_confidence(
        per_step, valid_flags, k,
        consistency=consistency, transition=transition,
        signals_enabled=signals_enabled,
        static_sequence=static,
    )

    result = result_assembler(fps, k, seq, seq_conf)
    cache.write_slot(spec.name, result, confidence=seq_conf, stage="forecast")
    breakdown = {"combined": seq_conf, "per_step": per_step,
                 "consistency": consistency, "transition": transition,
                 "K": k, "fps": fps, "aggregation": agg_detail}
    logger.info("Temporal %s: K=%d fps=%s seq_conf=%s consistency=%s "
                "transition=%s valid_frames=%d/%d",
                spec.name, k, fps, seq_conf, consistency, transition,
                agg_detail.get("valid_frames", 0), k)
    return result, breakdown, trace


def run_temporal_scene_graph(
    runner: VLMRunner,
    frames: List[Any],
    spec: LevelSpec,
    cache: ThinkingCache,
    conf_cfg: ConfidenceConfig,
    refine_cfg: RefineConfig,
    det_cache: Optional[ThinkingCache] = None,
    temporal_cfg: Optional[TemporalRolloutConfig] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Backward-compat wrapper — delegates to :func:`run_temporal_rollout`."""
    return run_temporal_rollout(runner, frames, spec, cache, conf_cfg,
                                refine_cfg, det_cache=det_cache,
                                temporal_cfg=temporal_cfg)
