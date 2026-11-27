"""
Experimental Ground-Truth Generator — QwenCloud (DashScope) Direct.

Identical to experimental_padded_gt.py but hits DashScope directly
(https://dashscope.aliyuncs.com/compatible-mode/v1) instead of OpenRouter,
so we can compare latency of Qwen 3.7 Plus native vs. proxied.

Requires:
    export DASHSCOPE_API_KEY=<your_api_key>
    (or add DASHSCOPE_API_KEY=<your_api_key> to /path/to/.env)
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Tuple

# ── Bootstrap the repo onto sys.path ─────────────────────────────────────
_REPO = Path("/path/to/VideoWorldModelsOOD")
sys.path.insert(0, str(_REPO))

from configs import set_config_path                                      # noqa: E402
from anticipation.common import frames as F                              # noqa: E402
from anticipation.common.schema.global_schema import (                   # noqa: E402
    EventPrediction, GlobalPrediction,
    InteractionPrediction, SceneGraphPrediction,
)
from anticipation.common.timestamp_spec import (                         # noqa: E402
    SegmentSpec, load_spec_if_exists,
)
from anticipation.common.vlm_runner import parse_json_from_response      # noqa: E402
from anticipation.groundtruth.config import GroundTruthConfig            # noqa: E402
from anticipation.groundtruth.openrouter_client import OpenRouterClient  # noqa: E402
from anticipation.groundtruth.pipeline import groundtruth_pipeline as gp # noqa: E402
from anticipation.groundtruth.segment_iter import (                      # noqa: E402
    FullSegmentItem, collect_full_segments,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-5s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# =====================================================================
# Experimental settings
# =====================================================================
N_LOCAL_DESIRED = 9       # 9 history frames + 1st target = 10-frame window
MAX_IMAGES_PER_CALL = 6   # chunk size → 17 API calls for 17 frames


# ── Patched prompt builder ───────────────────────────────────────────────
def build_frame_prompt_patched(
    prompts: Dict[str, str],
    seg: FullSegmentItem,
    cfg: GroundTruthConfig,
    n_context: int,
    n_local: int,
    chunk_offsets: List[float],
    idx_start: int,
) -> Tuple[str, str]:
    """Like ``gp.build_frame_prompt`` but injects ``$n_local`` into the prompt."""
    dt = 1.0 / cfg.frames.fps if cfg.frames.fps > 0 else 1.0
    mapping = {
        "context": gp._context_str(seg),
        "fps": f"{cfg.frames.fps:g}",
        "dt": f"{dt:.3f}",
        "n_post": str(len(chunk_offsets)),
        "n_context": str(n_context),
        "n_local": str(n_local),
        "idx_start": str(idx_start),
        "idx_end": str(idx_start + len(chunk_offsets) - 1),
        "timestamps_block": gp._timestamps_block(chunk_offsets, idx_start),
        # Core-template placeholders this experimental path doesn't thread.
        "event_description": "(unavailable)",
        "prev_state": gp._FIRST_PREV_STATE,
    }

    system = prompts.get("frame_system", "").strip()

    # Patch the instruction template in-memory to mention local context
    raw = prompts.get("frame_instruction", "")
    raw = raw.replace(
        "context frame(s) for grounding, followed by $n_post post-PNR frames sampled at",
        (
            "context frame(s) for global grounding. Next, you are shown $n_local local context\n"
            "  frame(s) that immediately precede the target frames — use them to understand\n"
            "  the motion trajectory leading into the target moment. Finally, you are shown\n"
            "  $n_post target post-PNR frames sampled at"
        ),
    )
    raw = raw.replace(
        "Annotate EACH of the $n_post post-PNR frames.",
        "Annotate EACH of the $n_post TARGET frames (ignore the context frames).",
    )

    instruction = Template(raw).safe_substitute(mapping)
    return system, instruction


# ── Patched run_segment ──────────────────────────────────────────────────
def run_segment_padded(
    client: OpenRouterClient,
    cfg: GroundTruthConfig,
    model: str,
    seg: FullSegmentItem,
    prompts: Dict[str, str],
    seg_spec: Optional[SegmentSpec] = None,
) -> GlobalPrediction:
    """Run the standard GT pipeline with local-context padding."""
    fc = cfg.frames
    duration = F.get_video_duration(seg.video_path)

    override = (
        seg_spec.timestamps if (seg_spec is not None and cfg.timestamps.use) else None
    )
    (pnr_offset, k, post_ts_after_pnr,
     post_file_ts, context_ts) = gp.plan_window(
        seg, duration, cfg, post_ts_override=override,
    )

    chunk_list = gp._chunks(k, MAX_IMAGES_PER_CALL)
    n_chunks = len(chunk_list)
    logger.info(
        "  %s seg%d: dur=%.2fs pnr@%.2fs → K=%d post-PNR frames "
        "(%d context, %d chunk(s), n_local=%d)%s",
        seg.video_id, seg.segment_id, duration, pnr_offset, k,
        len(context_ts), n_chunks, N_LOCAL_DESIRED,
        " [spec]" if override else "",
    )

    # Pre-PNR context (sparse, from beginning of video)
    context_imgs = (
        F.extract_frames_at_timestamps(
            seg.video_path, context_ts, max_edge=fc.max_edge,
        )
        if context_ts else []
    )

    # ── EVENT pass (unchanged) ───────────────────────────────────────────
    window_end = post_file_ts[-1] if post_file_ts else duration
    n_event = max(1, fc.event_frames)
    if window_end > pnr_offset + 1e-6:
        event_ts = [
            round(pnr_offset + (window_end - pnr_offset) * (j + 1) / n_event, 4)
            for j in range(n_event)
        ]
    else:
        event_ts = [window_end]
    event_imgs = context_imgs + F.extract_frames_at_timestamps(
        seg.video_path, event_ts, max_edge=fc.max_edge,
    )
    ev_system, ev_instruction = gp.build_event_prompt(
        prompts, seg, len(context_imgs), len(event_ts),
    )
    logger.info("  Running EVENT pass (%d images)...", len(event_imgs))
    ev = gp._call(client, model, cfg, ev_system, ev_instruction, event_imgs)
    ev_parsed = ev["parsed"] if isinstance(ev["parsed"], dict) else {}
    description = str(ev_parsed.get("description", "") or "")
    event_text = str(ev_parsed.get("event", "") or "") or description

    # ── FRAME passes with LOCAL CONTEXT PADDING ──────────────────────────
    interactions: List[Dict[str, Any]] = []
    scene_graphs: List[Dict[str, Any]] = []
    dt = 1.0 / fc.fps if fc.fps > 0 else 1.0

    for ci, (s, e) in enumerate(chunk_list):
        chunk_offsets = post_ts_after_pnr[s:e]
        chunk_file_ts = post_file_ts[s:e]
        idx_start = s

        # Extract up to N_LOCAL_DESIRED continuous frames before this chunk
        t_first = chunk_file_ts[0]
        local_ts = []
        for step in range(N_LOCAL_DESIRED, 0, -1):
            t_loc = t_first - (step * dt)
            if t_loc >= 0:
                local_ts.append(t_loc)
        local_imgs = (
            F.extract_frames_at_timestamps(
                seg.video_path, local_ts, max_edge=fc.max_edge,
            )
            if local_ts else []
        )
        n_local = len(local_imgs)

        target_imgs = F.extract_frames_at_timestamps(
            seg.video_path, chunk_file_ts, max_edge=fc.max_edge,
        )

        # Assemble: [global ctx] + [local ctx] + [target frames]
        chunk_imgs = context_imgs + local_imgs + target_imgs

        fr_system, fr_instruction = build_frame_prompt_patched(
            prompts, seg, cfg,
            len(context_imgs), n_local, chunk_offsets, idx_start,
        )
        logger.info(
            "    Chunk %d/%d: frames %d..%d  "
            "(images: %d global + %d local + %d target = %d total)",
            ci + 1, n_chunks, idx_start, e - 1,
            len(context_imgs), n_local, len(target_imgs), len(chunk_imgs),
        )
        res = gp._call(client, model, cfg, fr_system, fr_instruction, chunk_imgs)
        parsed = res["parsed"] if isinstance(res["parsed"], dict) else {}
        interactions.extend(
            gp._stamp_chunk(
                parsed.get("interactions", []) or [], idx_start, chunk_offsets,
            )
        )
        scene_graphs.extend(
            gp._stamp_chunk(
                parsed.get("scene_graphs", []) or [], idx_start, chunk_offsets,
            )
        )

    # ── Assemble the GlobalPrediction ────────────────────────────────────
    pred = GlobalPrediction(
        video_id=seg.video_id,
        segment_id=seg.segment_id,
        dataset=seg.dataset,
        horizon="post_pnr",
        mode="groundtruth",
        vlm_model=model,
        event_prediction=EventPrediction.from_dict(
            {"event": event_text, "time_horizon": "after PNR", "confidence": 1.0},
        ),
        interaction_anticipation=InteractionPrediction.from_dict(
            {"fps": fc.fps, "n_frames": len(interactions), "frames": interactions},
        ),
        scene_graph_anticipation=SceneGraphPrediction.from_dict(
            {"fps": fc.fps, "n_frames": len(scene_graphs), "frames": scene_graphs},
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
        "experimental_n_local": N_LOCAL_DESIRED,
    }
    return pred


# ── Main ─────────────────────────────────────────────────────────────────
def main() -> None:
    config_path = str(_REPO / "configs" / "anticipation" / "groundtruth_utd.yaml")
    set_config_path(config_path)
    cfg = GroundTruthConfig.load()

    # Override chunk size to our experimental value
    cfg.frames.max_images_per_call = MAX_IMAGES_PER_CALL

    # ── Point at DashScope instead of OpenRouter ─────────────────────────
    model = "qwen3-vl-plus"   # DashScope model name for Qwen 3 VL Plus
    client = OpenRouterClient(cfg.provider)
    client.cfg.base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    client.cfg.api_key_env = "DASHSCOPE_API_KEY"
    client.cfg.max_tokens = 8192
    client.cfg.timeout_sec = 600.0
    logger.info("Using DashScope directly: %s", client.cfg.base_url)

    prompts = gp._load_prompts()

    # Load the shared timestamp spec
    ts_spec = (
        load_spec_if_exists(cfg.timestamp_spec_dir(), "captaincook")
        if cfg.timestamps.use else None
    )
    if ts_spec:
        logger.info("Timestamp spec loaded: %d segments", len(ts_spec))

    # Collect segments via the standard iterator
    segments = collect_full_segments(cfg, "captaincook")
    logger.info("Found %d captaincook segments", len(segments))

    # Process only the first segment for this experiment
    segments = segments[:1]

    out_dir = Path("/path/to/outputs/groundtruth") / "dashscope_qwen3-vl-plus" / "captaincook"
    out_dir.mkdir(parents=True, exist_ok=True)

    for seg in segments:
        out_path = out_dir / f"{seg.video_id}.json"
        seg_spec = ts_spec.get(seg.video_id, seg.segment_id) if ts_spec else None

        logger.info("=" * 72)
        logger.info("  Processing %s (seg %d)  [DashScope direct]", seg.video_id, seg.segment_id)
        logger.info("=" * 72)

        t0 = time.time()
        pred = run_segment_padded(client, cfg, model, seg, prompts, seg_spec=seg_spec)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(pred.to_dict(), f, indent=2, ensure_ascii=False)

        elapsed = time.time() - t0
        logger.info("  Done! Saved to %s (%.1fs)", out_path, elapsed)

    # ── Quick uniqueness check ───────────────────────────────────────────
    for seg in segments:
        out_path = out_dir / f"{seg.video_id}.json"
        with open(out_path) as f:
            data = json.load(f)
        ia = data.get("interaction_anticipation", {}).get("frames", [])
        sg = data.get("scene_graph_anticipation", {}).get("frames", [])
        unique_ia = len({
            json.dumps({k: v for k, v in fr.items() if k not in ("frame_index", "timestamp_sec")}, sort_keys=True)
            for fr in ia
        })
        unique_sg = len({
            json.dumps({k: v for k, v in fr.items() if k not in ("frame_index", "timestamp_sec")}, sort_keys=True)
            for fr in sg
        })
        logger.info("  %s: %d/%d unique interactions, %d/%d unique scene graphs",
                     seg.video_id, unique_ia, len(ia), unique_sg, len(sg))


if __name__ == "__main__":
    main()
