"""
Ground-truth generation pipeline (one segment → one ``GlobalPrediction``).

Feeds the **complete** segment video (as frames) to an OpenRouter multimodal
model and annotates the **full post-PNR window**:

  * a natural-language description + one-line event  → ``event_prediction``
  * interaction tuple(s) per 1/3 s (primary first,
    plus concurrent/unintended ones such as spills)  → ``interaction_anticipation``
  * a grounded scene graph per 1/3 s                 → ``scene_graph_anticipation``

To cover the whole window (which can span hundreds of 1/3-s frames) within API
image limits, annotation runs in two kinds of pass:

  * **event pass** (once): sparse frames spanning the whole post-PNR window →
    description + event.
  * **frame pass** (chunked): the post-PNR frames at ``fps`` are split into
    batches of at most ``max_images_per_call``; each batch is annotated with an
    interaction + scene graph per frame. Batches are concatenated in order.

Because the model sees the actual future, the result is a **ground-truth**
annotation (``mode="groundtruth"``), written in the same
:class:`~anticipation.common.schema.global_schema.GlobalPrediction` schema used
by the predictors — so it drops straight into the scoring path.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Tuple

import yaml

from anticipation.common import frames as F
from anticipation.common.timestamp_spec import SegmentSpec
from anticipation.common.schema.global_schema import (
    EventPrediction,
    GlobalPrediction,
    InteractionPrediction,
    SceneGraphPrediction,
    normalize_interactions,
)
from anticipation.common.vlm_runner import parse_json_from_response
from anticipation.groundtruth.config import GroundTruthConfig
from anticipation.groundtruth.openrouter_client import OpenRouterClient, encode_image
from anticipation.groundtruth.segment_iter import FullSegmentItem

logger = logging.getLogger(__name__)

_PROMPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs" / "prompts" / "anticipation" / "groundtruth.yaml"
)


def _load_prompts() -> Dict[str, str]:
    with open(_PROMPT_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ── Window planning ──────────────────────────────────────────────────────
def plan_window(
    seg: FullSegmentItem, duration: float, cfg: GroundTruthConfig,
    post_ts_override: Optional[List[float]] = None,
) -> Tuple[float, int, List[float], List[float], List[float]]:
    """Plan the post-PNR annotation window.

    When ``post_ts_override`` is given (from the shared timestamp spec), those
    exact after-PNR offsets are used — guaranteeing the ground truth is
    annotated at the same timestamps the predictors target. Otherwise the
    window is derived locally from the horizon policy.

    Returns ``(pnr_offset, K, post_ts_after_pnr, post_file_ts, context_ts)``:
      * ``pnr_offset``       — PNR position inside the file (seconds),
      * ``K``                — number of post-PNR frames at ``fps``,
      * ``post_ts_after_pnr``— per-frame offsets AFTER the PNR (schema value),
      * ``post_file_ts``     — the same frames' sample times inside the file,
      * ``context_ts``       — pre-PNR context sample times inside the file.
    """
    fc, hz = cfg.frames, cfg.horizon
    dt = 1.0 / fc.fps if fc.fps > 0 else 1.0

    pnr_offset = min(max(seg.pnr_offset_in_file, 0.0), duration)
    if pnr_offset >= duration - 1e-3:
        logger.warning(
            "plan_window: %s seg%d — PNR at/after the file end "
            "(pnr_offset=%.2fs, duration=%.2fs). The post-PNR window is "
            "degenerate; check the segment's file_start/pnr_frame_ts.",
            seg.video_id, seg.segment_id, pnr_offset, duration,
        )

    if post_ts_override:
        # Use the frozen spec timestamps (clamped so we never seek past the file).
        max_after = max(0.0, duration - pnr_offset)
        post_ts_after_pnr = [round(t, 4) for t in post_ts_override if t <= max_after + 1e-6]
        if len(post_ts_after_pnr) < len(post_ts_override):
            logger.warning(
                "plan_window: %s seg%d — %d/%d spec timestamps lie beyond the "
                "file duration and were clipped; GT will have fewer frames "
                "than the predictors' K.",
                seg.video_id, seg.segment_id,
                len(post_ts_override) - len(post_ts_after_pnr),
                len(post_ts_override),
            )
        if not post_ts_after_pnr:  # PNR at/near the very end — keep at least one.
            logger.warning(
                "plan_window: %s seg%d — no usable spec timestamps; "
                "falling back to a single frame at the file end.",
                seg.video_id, seg.segment_id,
            )
            post_ts_after_pnr = [round(min(dt, max_after or dt), 4)]
    else:
        # Determine the end of the post-PNR window (in file-time).
        if hz.source == "fixed":
            window_end = pnr_offset + hz.fixed_horizon_sec
        elif hz.source == "annotation_end" and seg.ann_end is not None:
            window_end = pnr_offset + max(0.0, seg.ann_end - seg.pnr_ts)
        else:  # "video_end" (default) or unknown annotation end
            window_end = duration
        window_end = min(window_end, duration)
        if hz.max_horizon_sec is not None:   # None → full window (no clamp)
            window_end = min(window_end, pnr_offset + hz.max_horizon_sec)

        extent = max(0.0, window_end - pnr_offset)
        k = int(extent // dt)
        k = max(1, k)
        if fc.max_post_pnr_frames is not None:   # None → full window
            k = min(k, fc.max_post_pnr_frames)
        # Post-PNR frames at PNR + i*dt (i = 1..K); schema timestamp = i*dt.
        post_ts_after_pnr = [round(i * dt, 4) for i in range(1, k + 1)]

    k = len(post_ts_after_pnr)
    post_file_ts = [min(pnr_offset + t, duration) for t in post_ts_after_pnr]

    # Sparse pre-PNR context frames — the LAST one sits at the decision point
    # (just before the PNR), the single most informative grounding frame.
    context_ts: List[float] = []
    if fc.context_frames > 0 and pnr_offset > 0.05:
        n = fc.context_frames
        last = max(0.0, pnr_offset - 0.05)
        context_ts = [round(last * (j + 1) / n, 4) for j in range(n)]

    return pnr_offset, k, post_ts_after_pnr, post_file_ts, context_ts


# ── Prompt rendering ─────────────────────────────────────────────────────
def _context_str(seg: FullSegmentItem) -> str:
    return f"Dataset: {seg.dataset}. Video: {seg.video_id} (segment {seg.segment_id})."


def _timestamps_block(offsets: List[float], idx_start: int) -> str:
    return "\n".join(
        f"      - frame_index {idx_start + j}: t = +{t:.3f} s"
        for j, t in enumerate(offsets)
    )


def build_event_prompt(
    prompts: Dict[str, str], seg: FullSegmentItem, n_context: int, n_event: int,
) -> Tuple[str, str]:
    mapping = {
        "context": _context_str(seg),
        "n_context": str(n_context),
        "n_event": str(n_event),
    }
    system = prompts.get("event_system", "").strip()
    instruction = Template(prompts.get("event_instruction", "")).safe_substitute(mapping)
    return system, instruction


#: Default $prev_state for the first chunk of a segment.
_FIRST_PREV_STATE = (
    "(none — these are the first post-PNR frames; edge_deltas for "
    "frame_index 0 must be an empty list)"
)


def build_frame_prompt(
    prompts: Dict[str, str], seg: FullSegmentItem, cfg: GroundTruthConfig,
    n_context: int, chunk_offsets: List[float], idx_start: int,
    event_description: str = "", prev_state: str = "",
) -> Tuple[str, str]:
    dt = 1.0 / cfg.frames.fps if cfg.frames.fps > 0 else 1.0
    mapping = {
        "context": _context_str(seg),
        "fps": f"{cfg.frames.fps:g}",
        "dt": f"{dt:.3f}",
        "n_post": str(len(chunk_offsets)),
        "n_context": str(n_context),
        "idx_start": str(idx_start),
        "idx_end": str(idx_start + len(chunk_offsets) - 1),
        "timestamps_block": _timestamps_block(chunk_offsets, idx_start),
        "event_description": event_description or "(unavailable)",
        "prev_state": prev_state or _FIRST_PREV_STATE,
    }
    system = prompts.get("frame_system", "").strip()
    instruction = Template(prompts.get("frame_instruction", "")).safe_substitute(mapping)
    return system, instruction


# ── Chunking ─────────────────────────────────────────────────────────────
def _chunks(n: int, size: int) -> List[Tuple[int, int]]:
    """Return ``[(start, end), …]`` index ranges (end exclusive) of width ≤ size."""
    size = max(1, size)
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def _prev_state_json(
    interactions: List[Dict[str, Any]], scene_graphs: List[Dict[str, Any]],
) -> str:
    """Compact JSON of the LAST annotated frame's state, for chunk chaining.

    Fed into the next chunk's ``$prev_state`` so node ids stay stable and the
    first frame's ``edge_deltas`` have a real reference across chunk
    boundaries.  Returns ``""`` when nothing usable was annotated yet.
    """
    state: Dict[str, Any] = {}
    last_sg = next(
        (f for f in reversed(scene_graphs)
         if isinstance(f, dict) and (f.get("nodes") or f.get("edges"))),
        None,
    )
    if last_sg is not None:
        state["scene_graph"] = {
            "frame_index": last_sg.get("frame_index"),
            "nodes": last_sg.get("nodes", []),
            "edges": last_sg.get("edges", []),
        }
    last_in = next(
        (f for f in reversed(interactions)
         if isinstance(f, dict) and f.get("interactions")),
        None,
    )
    if last_in is not None:
        state["interactions"] = last_in.get("interactions", [])
    return json.dumps(state, ensure_ascii=False) if state else ""


def _annotate_frames(
    client: OpenRouterClient, model: str, cfg: GroundTruthConfig,
    prompts: Dict[str, str], seg: FullSegmentItem,
    context_blocks: List[Any], n_context: int,
    offsets: List[float], file_ts: List[float], idx_start: int,
    prev_state: str, raw_dir: Optional[Path], stats: Dict[str, int],
    event_description: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Annotate one span of post-PNR frames, splitting on failure/truncation.

    A chunk whose completion is truncated (``finish_reason=length``) or fails
    to parse is split into halves and each half retried — chaining
    ``prev_state`` through so ids/deltas stay consistent.  A single frame
    that still fails is stamped empty and counted in ``stats["failed_frames"]``.

    Returns ``(interactions, scene_graphs, prev_state_out)``.
    """
    n = len(offsets)
    fr_system, fr_instruction = build_frame_prompt(
        prompts, seg, cfg, n_context, offsets, idx_start,
        event_description=event_description, prev_state=prev_state,
    )
    key = f"frames_{idx_start:04d}_{idx_start + n - 1:04d}.json"

    def _images() -> List[Any]:
        return context_blocks + F.extract_frames_at_timestamps(
            seg.video_path, file_ts, max_edge=cfg.frames.max_edge,
        )

    res = _cached_call(client, model, cfg, fr_system, fr_instruction,
                       _images, raw_dir, key)
    if not res.get("cached"):
        stats["api_calls"] += 1
    parsed = res["parsed"] if isinstance(res["parsed"], dict) else {}
    truncated = res.get("finish_reason") == "length"
    usable = (
        not truncated
        and not parsed.get("parse_error")
        and (parsed.get("interactions") or parsed.get("scene_graphs"))
    )

    if not usable:
        if n > 1:
            stats["splits"] += 1
            logger.warning(
                "  frames %d..%d: %s — splitting into halves and retrying.",
                idx_start, idx_start + n - 1,
                "completion truncated (finish_reason=length)" if truncated
                else "unusable response",
            )
            mid = n // 2
            l_in, l_sg, prev1 = _annotate_frames(
                client, model, cfg, prompts, seg, context_blocks, n_context,
                offsets[:mid], file_ts[:mid], idx_start,
                prev_state, raw_dir, stats, event_description,
            )
            r_in, r_sg, prev2 = _annotate_frames(
                client, model, cfg, prompts, seg, context_blocks, n_context,
                offsets[mid:], file_ts[mid:], idx_start + mid,
                prev1, raw_dir, stats, event_description,
            )
            return l_in + r_in, l_sg + r_sg, prev2
        stats["failed_frames"] += n
        logger.error("  frame %d: annotation failed even as a single-frame "
                     "call — stamped empty.", idx_start)
        return (_stamp_chunk([], idx_start, offsets),
                _stamp_chunk([], idx_start, offsets), prev_state)

    interactions = _stamp_chunk(parsed.get("interactions") or [], idx_start, offsets)
    scene_graphs = _stamp_chunk(parsed.get("scene_graphs") or [], idx_start, offsets)
    new_prev = _prev_state_json(interactions, scene_graphs) or prev_state
    return interactions, scene_graphs, new_prev


# ── API helpers ──────────────────────────────────────────────────────────
def _call(
    client: OpenRouterClient, model: str, cfg: GroundTruthConfig,
    system: str, instruction: str, imgs: List[Any],
) -> Dict[str, Any]:
    """One chat call → ``{"raw", "parsed", "finish_reason"}``.

    ``imgs`` entries may be PIL images or pre-encoded data-URI strings.
    ``finish_reason == "length"`` means the completion was truncated — the
    caller must treat the chunk as failed and split it, not parse garbage.
    """
    content = OpenRouterClient.build_content(
        instruction, imgs,
        image_detail=cfg.frames.image_detail, quality=cfg.frames.jpeg_quality,
    )
    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    if hasattr(client, "chat_full"):
        res = client.chat_full(model, messages)
        raw, finish = res.get("text", ""), res.get("finish_reason")
    else:  # minimal clients (e.g. the DashScope experimental one)
        raw, finish = client.chat(model, messages), None
    return {"raw": raw, "parsed": parse_json_from_response(raw),
            "finish_reason": finish}


def _cached_call(
    client: OpenRouterClient, model: str, cfg: GroundTruthConfig,
    system: str, instruction: str, images_fn: Any,
    raw_dir: Optional[Path], key: str,
) -> Dict[str, Any]:
    """``_call`` with a raw-response sidecar cache.

    A cached raw response is reused only when it still parses as JSON —
    unparseable raws are re-queried (and overwritten), so a transient model
    failure never gets locked in.  ``images_fn`` is a thunk so frame
    extraction is skipped entirely on a cache hit.
    """
    if raw_dir is not None:
        path = raw_dir / key
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                parsed = parse_json_from_response(cached.get("raw", ""))
                if isinstance(parsed, dict) and not parsed.get("parse_error") \
                        and cached.get("finish_reason") != "length":
                    logger.debug("  raw-cache hit: %s", key)
                    return {"raw": cached.get("raw", ""), "parsed": parsed,
                            "finish_reason": cached.get("finish_reason"),
                            "cached": True}
            except (json.JSONDecodeError, OSError):
                pass

    res = _call(client, model, cfg, system, instruction, images_fn())
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        with open(raw_dir / key, "w", encoding="utf-8") as f:
            json.dump({"raw": res["raw"],
                       "finish_reason": res.get("finish_reason")},
                      f, ensure_ascii=False)
    return res


def _stamp_chunk(
    items: List[Dict[str, Any]], idx_start: int, offsets: List[float],
) -> List[Dict[str, Any]]:
    """Force exactly ``len(offsets)`` entries with the right frame_index/timestamp.

    Entries carrying a valid in-range ``frame_index`` are placed at that
    index (models often skip or duplicate frames); the rest fill remaining
    slots positionally.  Missing entries become empty dicts so the sequence
    stays aligned to the requested timestamps.
    """
    n = len(offsets)
    if len(items) != n:
        logger.warning(
            "_stamp_chunk: model returned %d entries for %d frames "
            "(idx %d..%d) — aligning by frame_index where possible.",
            len(items), n, idx_start, idx_start + n - 1,
        )

    by_idx: Dict[int, Dict[str, Any]] = {}
    leftovers: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        fi = it.get("frame_index")
        try:
            fi = int(fi)
        except (TypeError, ValueError):
            fi = None
        if fi is not None and idx_start <= fi < idx_start + n and fi not in by_idx:
            by_idx[fi] = it
        else:
            leftovers.append(it)

    out: List[Dict[str, Any]] = []
    pos = 0
    for j, t in enumerate(offsets):
        fi = idx_start + j
        item = by_idx.get(fi)
        if item is None and pos < len(leftovers):
            item = leftovers[pos]
            pos += 1
        item = dict(item) if isinstance(item, dict) else {}
        item["frame_index"] = fi
        item["timestamp_sec"] = t
        out.append(item)
    return out


# ── Entry point ──────────────────────────────────────────────────────────
def run_segment(
    client: OpenRouterClient,
    cfg: GroundTruthConfig,
    model: str,
    seg: FullSegmentItem,
    prompts: Dict[str, str],
    seg_spec: Optional[SegmentSpec] = None,
    raw_cache_dir: Optional[Path] = None,
) -> GlobalPrediction:
    """Generate ground truth for one full-segment video.

    When ``seg_spec`` is provided (from the shared timestamp spec), the post-PNR
    frames are annotated at exactly its timestamps, so this GT aligns 1:1 with
    the predictors' outputs.

    ``raw_cache_dir`` (per-segment) stores every raw API response; on a re-run
    only failed calls are re-billed.  When the event pass fails, more than half
    the frames fail, or more than half the frames come back without a usable
    ``interactions`` list, the result is flagged ``mode="parse_error"`` so the
    driver refuses to write it and ``skip_existing`` cannot entomb a hollow
    ground-truth file.
    """
    fc = cfg.frames
    duration = F.get_video_duration(seg.video_path)

    override = (
        seg_spec.timestamps if (seg_spec is not None and cfg.timestamps.use) else None
    )
    (pnr_offset, k, post_ts_after_pnr,
     post_file_ts, context_ts) = plan_window(seg, duration, cfg, post_ts_override=override)

    n_chunks = len(_chunks(k, fc.max_images_per_call))
    logger.info(
        "  %s seg%d: dur=%.2fs pnr@%.2fs → K=%d post-PNR frames "
        "(%d context, %d chunk(s))%s",
        seg.video_id, seg.segment_id, duration, pnr_offset, k,
        len(context_ts), n_chunks, " [spec]" if override else "",
    )

    stats: Dict[str, int] = {"api_calls": 0, "splits": 0, "failed_frames": 0}

    context_imgs = (
        F.extract_frames_at_timestamps(seg.video_path, context_ts, max_edge=fc.max_edge)
        if context_ts else []
    )
    # Encode the context frames ONCE — they are re-sent with every call.
    context_blocks: List[Any] = [
        encode_image(im, quality=fc.jpeg_quality) for im in context_imgs
    ]

    # ── EVENT pass: sparse frames across the whole post-PNR window ────────
    window_end = post_file_ts[-1] if post_file_ts else duration
    n_event = max(1, fc.event_frames)
    if window_end > pnr_offset + 1e-6:
        event_ts = [
            round(pnr_offset + (window_end - pnr_offset) * (j + 1) / n_event, 4)
            for j in range(n_event)
        ]
    else:
        event_ts = [window_end]
    ev_system, ev_instruction = build_event_prompt(
        prompts, seg, len(context_imgs), len(event_ts),
    )
    ev = _cached_call(
        client, model, cfg, ev_system, ev_instruction,
        lambda: context_blocks + F.extract_frames_at_timestamps(
            seg.video_path, event_ts, max_edge=fc.max_edge,
        ),
        raw_cache_dir, "event.json",
    )
    if not ev.get("cached"):
        stats["api_calls"] += 1
    ev_parsed = ev["parsed"] if isinstance(ev["parsed"], dict) else {}
    event_ok = bool(ev_parsed) and not ev_parsed.get("parse_error")
    if not event_ok:
        logger.error("  %s seg%d: EVENT pass failed to parse.",
                     seg.video_id, seg.segment_id)
    description = str(ev_parsed.get("description", "") or "")
    event_text = str(ev_parsed.get("event", "") or "") or description

    # ── FRAME passes: chunked, chained, split-on-truncation ───────────────
    interactions: List[Dict[str, Any]] = []
    scene_graphs: List[Dict[str, Any]] = []
    prev_state = ""   # first chunk gets the "(none …)" default in the prompt
    for ci, (s, e) in enumerate(_chunks(k, fc.max_images_per_call)):
        ch_in, ch_sg, prev_state = _annotate_frames(
            client, model, cfg, prompts, seg, context_blocks,
            len(context_imgs), post_ts_after_pnr[s:e], post_file_ts[s:e],
            s, prev_state, raw_cache_dir, stats,
            event_description=description,
        )
        interactions.extend(ch_in)
        scene_graphs.extend(ch_sg)
        logger.debug("    chunk %d/%d: frames %d..%d", ci + 1, n_chunks, s, e)

    # ── Quality accounting (strict multi-interaction schema) ──────────────
    n_empty_inter = sum(1 for f in interactions if not normalize_interactions(f))
    n_empty_sg = sum(
        1 for f in scene_graphs if not (f.get("nodes") or f.get("edges"))
    )
    if n_empty_inter:
        logger.warning(
            "  %s seg%d: %d/%d frames have no usable 'interactions' list "
            "(model may be ignoring the multi-interaction schema).",
            seg.video_id, seg.segment_id, n_empty_inter, k,
        )

    pred = GlobalPrediction(
        video_id=seg.video_id,
        segment_id=seg.segment_id,
        dataset=seg.dataset,
        horizon="post_pnr",
        mode="groundtruth",
        vlm_model=model,
        event_prediction=EventPrediction.from_dict(
            {"event": event_text, "time_horizon": "after PNR", "confidence": 1.0}
        ),
        interaction_anticipation=InteractionPrediction.from_dict(
            {"fps": fc.fps, "n_frames": len(interactions), "frames": interactions}
        ),
        scene_graph_anticipation=SceneGraphPrediction.from_dict(
            {"fps": fc.fps, "n_frames": len(scene_graphs), "frames": scene_graphs}
        ),
        reasoning=description,
        raw_response=str(ev.get("raw", ""))[:2000],
    )
    pred.stage_context["gt_window"] = {
        "pnr_offset_sec": round(pnr_offset, 4),
        "duration_sec": round(duration, 4),
        "fps": fc.fps,
        "K": k,
        "n_chunks": n_chunks,
        "from_spec": bool(override),
        "event_parse_ok": event_ok,
        "api_calls": stats["api_calls"],
        "chunk_splits": stats["splits"],
        "failed_frames": stats["failed_frames"],
        "empty_interaction_frames": n_empty_inter,
        "empty_scene_graph_frames": n_empty_sg,
    }

    # ── Refuse hollow ground truth ─────────────────────────────────────────
    fail_frac = stats["failed_frames"] / k if k else 1.0
    empty_frac = n_empty_inter / k if k else 1.0
    if (not event_ok) or fail_frac > 0.5 or empty_frac > 0.5:
        logger.error(
            "  %s seg%d: GT rejected (event_ok=%s, failed=%.0f%%, "
            "empty_interactions=%.0f%%) — flagged parse_error; successful "
            "chunks stay in the raw cache for the next attempt.",
            seg.video_id, seg.segment_id, event_ok,
            fail_frac * 100, empty_frac * 100,
        )
        pred.mode = "parse_error"
    return pred
