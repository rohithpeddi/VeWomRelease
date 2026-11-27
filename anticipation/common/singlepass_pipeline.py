"""
Zero-Shot (single-pass) anticipation — one prompt, one generation.

The true zero-shot baseline (``run_anticipation.py --mode zero_shot``): the
model sees the pre-PNR frames and emits the COMPLETE ``GlobalPrediction`` —
``mishap`` + ``event_prediction`` + the K-frame ``interaction`` and
``scene_graph`` rollouts — in a single JSON response.  Unlike the *cascaded*
mode (zeroshot_pipeline.run_anticipation_segment) there is **no detection
prerequisite and no stage chaining**; unlike the *agent* mode there is no
plan/observe/reflect loop and no tool evidence.  This measures the MLLM's raw
anticipation ability.

Long rollouts vs the generation budget
--------------------------------------
oops segments have K≈3 future timestamps — trivially one call.  captaincook
rollouts can reach K≈570, beyond any single generation.  The rollout is
therefore emitted in windows of ``cfg.single_pass.window`` timestamps: call 1
= mishap + event + window 1; each continuation resumes the SAME rollout (same
frames, same task, the tail of the previous window for continuity) for the
next timestamps.  No intermediate *reasoning* products are produced or
consumed — a continuation is a resumed generation, so the setting remains
single-pass in spirit.  A failed continuation stops the rollout early (the
remaining frames are left empty, recorded in ``stage_context``) rather than
failing the segment.

Confidence: the grounded logit/sampling machinery is intentionally NOT run —
confidences are the model's self-reported values from the JSON.  Prompts:
``configs/prompts/anticipation/zeroshot/single_pass.yaml``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from anticipation.common import prompts as P
from anticipation.common.schema.global_schema import (
    EventPrediction,
    GlobalPrediction,
    InteractionPrediction,
    MishapPrediction,
    SceneGraphPrediction,
)
from anticipation.common.provenance import build_provenance
from anticipation.common.validation import heal_estimate, validate_estimate
from anticipation.common.vlm_runner import (
    coerce_json_dict, parse_json_from_response,
)
from anticipation.config import AnticipationConfig, SinglePassConfig

logger = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────

def _windows(timestamps: List[float], size: int) -> List[List[float]]:
    """Split *timestamps* into consecutive windows of at most *size*."""
    size = max(1, int(size))
    return [timestamps[i:i + size] for i in range(0, len(timestamps), size)]


def _rollout_timestamps(cache: Any, cfg: AnticipationConfig) -> Tuple[float, List[float]]:
    """(fps, timestamps) from the driver-written rollout_spec, with fallback."""
    spec: Dict[str, Any] = {}
    if cache is not None:
        spec = cache.read_slot("rollout_spec") or {}
    tc = cfg.forecast.temporal
    fps = float(spec.get("fps", tc.fps) or tc.fps)
    timestamps = spec.get("timestamps")
    if not timestamps:
        k = int(spec.get("K", tc.fixed_k) or tc.fixed_k)
        timestamps = [round((j + 1) / fps, 4) for j in range(k)]
    return fps, [float(t) for t in timestamps]


def _coerce_window_frames(
    raw: Any,
    window_ts: List[float],
    start_index: int,
    kind: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """Align one window's returned frame list with the requested timestamps.

    Entries are matched **positionally** to *window_ts* (the spec's
    timestamps are authoritative — the model's own ``timestamp_sec`` is
    replaced).  Missing entries are padded empty so downstream index
    alignment with the ground truth is preserved; extras are dropped.
    Returns ``(frames, n_padded)``.
    """
    entries = raw if isinstance(raw, list) else []
    out: List[Dict[str, Any]] = []
    n_padded = 0
    for j, t in enumerate(window_ts):
        entry = entries[j] if j < len(entries) and isinstance(entries[j], dict) else None
        if entry is None:
            n_padded += 1
            entry = {}
        frame: Dict[str, Any] = {
            "frame_index": start_index + j,
            "timestamp_sec": t,
        }
        if kind == "interaction":
            inters = entry.get("interactions")
            frame["interactions"] = inters if isinstance(inters, list) else []
        else:  # scene_graph
            frame["nodes"] = entry.get("nodes") if isinstance(entry.get("nodes"), list) else []
            frame["edges"] = entry.get("edges") if isinstance(entry.get("edges"), list) else []
            # Heal node-label key variants ('name' → 'label') + dangling
            # endpoints so the STORED frame carries 'label' (single-pass has
            # no frame assembler / retry to normalize it) — the scorer reads
            # node 'label', so without this a well-formed graph scores 0.
            frame = heal_estimate("scene_graph", frame)
        out.append(frame)
    return out, n_padded


def _window_label(start_index: int, window_ts: List[float], k_total: int) -> str:
    return (f"timestamps {start_index + 1}-{start_index + len(window_ts)} "
            f"of {k_total}")


def _prev_tail(int_frames: List[Dict[str, Any]],
               sg_frames: List[Dict[str, Any]]) -> str:
    """Compact JSON of the last emitted frame pair, for continuation prompts."""
    tail = {
        "last_interaction_frame": int_frames[-1] if int_frames else None,
        "last_scene_graph_frame": sg_frames[-1] if sg_frames else None,
    }
    return json.dumps(tail, ensure_ascii=False)[:2000]


def _parse(raw: str) -> Dict[str, Any]:
    parsed = coerce_json_dict(parse_json_from_response(raw))
    return parsed if isinstance(parsed, dict) else {}


#: A rollout whose valid-frame fraction (over the frames the run actually
#: attempted) falls below this is "hollow" — same bar as the cascaded and
#: agent pipelines and the GT generator's rejection rule.
_HOLLOW_LEVEL_THRESHOLD = 0.5


def _quality(result: Dict[str, Any], stage_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Schema-validity accounting for a single-pass result.

    The denominator is the frames the run actually ATTEMPTED
    (``frames_requested − frames_capped_by_max_windows``): frames dropped by
    the deliberate ``max_windows`` config cap are not failures, but frames
    lost to a failed continuation window or padded empty ARE.  There is no
    per-frame retry here — the setting is one resumed generation by design —
    so validation only decides whether the file is usable at all.
    """
    ev = result.get("event_prediction")
    ev_dict = ev if isinstance(ev, dict) else (
        {"event": ev} if isinstance(ev, str) else {})
    event_ok, _ = validate_estimate("event", ev_dict)

    attempted = max(0, int(stage_meta.get("frames_requested", 0))
                    - int(stage_meta.get("frames_capped_by_max_windows", 0)))
    int_valid = sum(1 for f in result.get("interaction_frames", [])
                    if validate_estimate("interaction", f)[0])
    sg_valid = sum(1 for f in result.get("scene_graph_frames", [])
                   if validate_estimate(
                       "scene_graph", heal_estimate("scene_graph", f))[0])

    def _frac(v: int) -> float:
        return round(v / attempted, 4) if attempted else 0.0

    return {
        "event": {"valid": event_ok},
        "interaction": {"valid_frames": int_valid, "attempted": attempted,
                        "fraction": _frac(int_valid)},
        "scene_graph": {"valid_frames": sg_valid, "attempted": attempted,
                        "fraction": _frac(sg_valid)},
    }


# ── Core (frame-agnostic; unit-testable with a fake runner) ─────────────

def predict_from_frames(
    runner: Any,
    sp: SinglePassConfig,
    frames: List[Any],
    frame_descriptions: str,
    prior_context: str,
    fps: float,
    timestamps: List[float],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], str]:
    """Run the single-pass prediction over pre-sampled frames.

    Returns ``(result, stage_meta, raw_first)`` where *result* is None when
    the FIRST call fails to parse (→ the segment is a parse_error), else a
    dict with keys ``mishap``, ``event_prediction``, ``interaction_frames``,
    ``scene_graph_frames``.
    """
    system_t, user_t, cont_t = P.single_pass_prompts()
    wins = _windows(timestamps, sp.window)[: sp.max_windows]
    k_total = len(timestamps)
    n_capped = k_total - sum(len(w) for w in wins)

    def _full(user_prompt: str) -> str:
        full = f"{system_t}\n\n{user_prompt}"
        return f"{prior_context}\n\n{full}" if prior_context else full

    # ── Call 1: mishap + event + window 1 ────────────────────────────
    w0 = wins[0] if wins else []
    user = P.render(
        user_t,
        frame_descriptions=frame_descriptions,
        fps=f"{fps:g}",
        k_total=k_total,
        window_label=_window_label(0, w0, k_total),
        window_timestamps=json.dumps(w0),
    )
    raw_first = runner.query(_full(user), frames)
    parsed = _parse(raw_first)
    if not parsed or parsed.get("parse_error"):
        logger.error("[ZeroShot-SP] First call failed to parse — segment "
                     "will be marked parse_error.")
        return None, {}, str(raw_first)[:2000]

    int_frames, pad_i = _coerce_window_frames(
        parsed.get("interaction_frames"), w0, 0, "interaction")
    sg_frames, pad_s = _coerce_window_frames(
        parsed.get("scene_graph_frames"), w0, 0, "scene_graph")
    n_padded = pad_i + pad_s
    event_text = ""
    ev = parsed.get("event_prediction")
    if isinstance(ev, dict):
        event_text = str(ev.get("event") or "")
    elif isinstance(ev, str):
        event_text = ev

    # ── Continuations: windows 2..n ──────────────────────────────────
    windows_failed = 0
    done = len(w0)
    for wi, win in enumerate(wins[1:], start=2):
        user = P.render(
            cont_t,
            frame_descriptions=frame_descriptions,
            fps=f"{fps:g}",
            k_total=k_total,
            event_text=event_text[:400],
            prev_tail=_prev_tail(int_frames, sg_frames),
            window_label=_window_label(done, win, k_total),
            window_timestamps=json.dumps(win),
        )
        raw = runner.query(_full(user), frames)
        cont = _parse(raw)
        if not cont or cont.get("parse_error"):
            windows_failed += 1
            logger.warning("[ZeroShot-SP] Continuation window %d/%d failed to "
                           "parse — stopping rollout at %d/%d frames.",
                           wi, len(wins), done, k_total)
            break
        ci, pi = _coerce_window_frames(
            cont.get("interaction_frames"), win, done, "interaction")
        cs, ps = _coerce_window_frames(
            cont.get("scene_graph_frames"), win, done, "scene_graph")
        int_frames.extend(ci)
        sg_frames.extend(cs)
        n_padded += pi + ps
        done += len(win)

    stage_meta = {
        "windows_total": len(wins),
        "windows_done": len(_windows(timestamps[:done], sp.window)),
        "windows_failed": windows_failed,
        "frames_emitted": done,
        "frames_requested": k_total,
        "frames_padded_empty": n_padded,
        "frames_capped_by_max_windows": n_capped,
    }

    result = {
        "mishap": parsed.get("mishap") or {},
        "event_prediction": parsed.get("event_prediction") or {},
        "interaction_frames": int_frames,
        "scene_graph_frames": sg_frames,
        "fps": fps,
    }
    return result, stage_meta, str(raw_first)[:2000]


# ── Driver entry point ───────────────────────────────────────────────────

def run_segment(
    runner: Any,
    cfg: AnticipationConfig,
    dataset: str,
    video_path: str,
    video_id: str,
    segment_id: int,
    horizon: str,
    cache: Any = None,
    detection_cache: Any = None,  # unused — single-pass has no detection dep
    provenance: Optional[Dict[str, Any]] = None,
) -> GlobalPrediction:
    """Run single-pass zero-shot anticipation for one segment.

    Matches the driver's run_fn contract (anticipation/common/driver.py).
    ``cache`` is used only to read the driver-written ``rollout_spec`` —
    NOTHING else is read or written, and ``detection_cache`` is ignored.
    """
    from anticipation.common import frames as F  # lazy: needs cv2/PIL

    logger.info("[ZeroShot-SP] START %s seg=%d  horizon=%s",
                video_id, segment_id, horizon)

    frames, roles, ts = F.sample_anticipation_frames(video_path, cfg.frames)
    frames, roles, prior_context = F.prepare_batched_frames(
        runner, frames, roles, ts, cfg.frames.max_frames_per_query,
    )
    frame_descriptions = F.build_frame_descriptions(roles)

    fps, timestamps = _rollout_timestamps(cache, cfg)
    sp = cfg.single_pass
    logger.info("[ZeroShot-SP] K=%d @ %.2f fps → %d window(s) of %d",
                len(timestamps), fps,
                min(len(_windows(timestamps, sp.window)), sp.max_windows),
                sp.window)

    # Temporarily raise the generation budget for this mode.
    old_mnt = getattr(runner, "max_new_tokens", None)
    if old_mnt is not None:
        runner.max_new_tokens = max(int(old_mnt), int(sp.max_new_tokens))
    try:
        result, stage_meta, raw_first = predict_from_frames(
            runner, sp, frames, frame_descriptions, prior_context or "",
            fps, timestamps,
        )
    finally:
        if old_mnt is not None:
            runner.max_new_tokens = old_mnt

    if result is None:
        return GlobalPrediction(
            video_id=video_id, segment_id=segment_id, dataset=dataset,
            horizon=horizon, mode="parse_error", vlm_model=runner.vlm_model,
            raw_response=raw_first,
        )

    interaction = InteractionPrediction.from_dict({
        "fps": fps,
        "n_frames": len(result["interaction_frames"]),
        "frames": result["interaction_frames"],
    })
    scene_graph = SceneGraphPrediction.from_dict({
        "fps": fps,
        "n_frames": len(result["scene_graph_frames"]),
        "frames": result["scene_graph_frames"],
    })

    pred = GlobalPrediction(
        video_id=video_id, segment_id=segment_id, dataset=dataset,
        horizon=horizon, mode="zero_shot", vlm_model=runner.vlm_model,
        mishap=MishapPrediction.from_dict(result["mishap"]),
        event_prediction=EventPrediction.from_dict(result["event_prediction"]),
        interaction_anticipation=interaction,
        scene_graph_anticipation=scene_graph,
        raw_response=raw_first,
    )
    pred.stage_context["single_pass"] = stage_meta
    pred.stage_context["confidence"] = {
        "note": "single-pass: model self-reported confidences only "
                "(no grounded logit/sampling estimation)",
    }
    pred.stage_context["provenance"] = (
        provenance if provenance is not None else build_provenance(cfg))

    # ── Quality accounting + refusal policy ──────────────────────────
    # Same bar as the cascaded/agent pipelines: an invalid event or a rollout
    # with <50% schema-valid frames (over the attempted window) is refused —
    # not written — so skip_existing retries the segment instead of entombing
    # an infrastructure failure as a capability score.
    quality = _quality(result, stage_meta)
    pred.stage_context["level_quality"] = quality
    hollow = [name for name in ("interaction", "scene_graph")
              if quality[name]["attempted"] > 0
              and quality[name]["fraction"] < _HOLLOW_LEVEL_THRESHOLD]
    if not quality["event"]["valid"]:
        hollow.insert(0, "event")
    if hollow:
        pred.stage_context["hollow_levels"] = hollow
        logger.error("[ZeroShot-SP] Unusable prediction for %s seg=%d — "
                     "invalid/hollow level(s) %s — segment refused.",
                     video_id, segment_id, hollow)
        pred.mode = "parse_error"

    logger.info("[ZeroShot-SP] DONE %s seg=%d: %d/%d frames emitted "
                "(%d windows, %d padded)",
                video_id, segment_id, stage_meta["frames_emitted"],
                stage_meta["frames_requested"], stage_meta["windows_done"],
                stage_meta["frames_padded_empty"])
    return pred
