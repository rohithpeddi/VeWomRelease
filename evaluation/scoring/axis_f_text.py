"""
Axis F — Text-conditioning faithfulness (textual_anticipation runs).

Given the per-chunk anticipated prompts (``anticipation/textual/<ds>/
<segment>_anticipation.json``), two questions are scored:

- ``prompt_adherence_gen``  : does the GENERATED video realise the
  anticipated text? (per-chunk text↔frame similarity)
- ``prompt_correctness_orig`` : was the anticipated text RIGHT — scored
  against the ORIGINAL post-PNR window. This decomposes every
  text-conditioned failure into "bad anticipation text" vs "bad
  generation of correct text".
- ``conditioning_realisation`` : adherence_gen / correctness_orig capped
  at 1 — how much of the (correct part of the) anticipated future the
  generation actually realised.

Two backends:

- **clip** (preferred, needs GPU + local ``clip-vit-l-14`` weights): the
  prompts are embedded with the SAME CLIP model that produced the cached
  ``clip_features/features.npy``, so text↔frame cosine similarities live
  in one joint space. Raw CLIP text↔image cosines concentrate around
  0.15-0.35; they are rescaled by ``clip_text_sim_range``.
- **lexical** (fallback, CPU-only): content-token recall of the prompt in
  the video/frame captions.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from evaluation.scoring.alignment import MODE_FULL_VIDEO
from evaluation.scoring.common import clamp01, safe_mean, token_recall
from evaluation.scoring.context import VideoPairContext

logger = logging.getLogger(__name__)

_clip_backend = None  # module-level singleton, loaded once per process
_clip_backend_attempted = False  # distinguishes "not tried yet" from "tried, failed"


def _get_clip_backend():
    """Lazy-load CLIPBackend (torch); returns None when unavailable.

    Memoizes on a separate ``_attempted`` flag rather than on
    ``_clip_backend is not None`` — the load can fail transiently (a node
    driver hiccup, a momentary OOM) partway through a run, and the old
    ``is not None`` check treated the failure sentinel as truthy on retry
    (``False is not None`` → True), returning the literal ``False`` to the
    caller instead of ``None``. ``compute()`` then called
    ``False.embed_texts(...)``, crashing every remaining video in the
    process instead of falling back to lexical as intended.
    """
    global _clip_backend, _clip_backend_attempted
    if _clip_backend_attempted:
        return _clip_backend
    _clip_backend_attempted = True
    try:
        import os

        from evaluation.tools.backends.clip_backend import CLIPBackend

        # Axis F only needs the CLIP *text* encoder to embed a handful of
        # short prompt strings (the frame features are already cached), so
        # a GPU is unnecessary — and forcing CPU sidesteps CUDA-context
        # init failures on memory-saturated shared nodes. Default stays
        # 'cuda'; set AXIS_F_CLIP_DEVICE=cpu to run the text encoder on CPU.
        device = os.environ.get("AXIS_F_CLIP_DEVICE", "cuda")
        backend = CLIPBackend(device=device)
        backend.load()
        _clip_backend = backend
    except Exception as e:  # torch/weights missing — fall back to lexical
        logger.warning("CLIP text backend unavailable (%s); using lexical fallback.", e)
        _clip_backend = None
    return _clip_backend


def _chunk_bounds(
    num_frames: int, num_chunks: int, start_frame: int = 0
) -> List[Optional[range]]:
    """Split [start_frame, num_frames) into num_chunks contiguous FRAME
    ranges.

    The list is index-aligned with the prompt list; a chunk that would be
    empty (more prompts than frames) is None and skipped by the scorers.
    """
    if num_frames <= start_frame or num_chunks <= 0:
        return []
    edges = np.linspace(start_frame, num_frames, num_chunks + 1).astype(int)
    return [
        range(edges[i], edges[i + 1]) if edges[i + 1] > edges[i] else None
        for i in range(num_chunks)
    ]


def _clip_adherence(
    text_embs: np.ndarray,
    feats: np.ndarray,
    chunks: List[Optional[range]],
    sim_range: List[float],
    frame_interval: int = 1,
) -> Optional[float]:
    """Chunks hold FRAME indices; feature row = frame // frame_interval."""
    lo, hi = float(sim_range[0]), float(sim_range[1])
    scores = []
    for k, rng in enumerate(chunks):
        if rng is None:
            continue
        rows = sorted({i // frame_interval for i in rng if i // frame_interval < feats.shape[0]})
        if not rows:
            continue
        cos = float(np.mean(feats[rows] @ text_embs[k]))
        scores.append(clamp01((cos - lo) / (hi - lo)) if hi > lo else clamp01(cos))
    return safe_mean(scores)


def _lexical_adherence(
    prompts: List[str],
    caption: str,
    frame_caps: Dict[str, Any],
    chunks: List[Optional[range]],
) -> Optional[float]:
    scores = []
    for k, rng in enumerate(chunks):
        if rng is None:
            continue
        texts = [
            frame_caps.get(str(i), {}).get("caption", "")
            for i in rng
            if str(i) in frame_caps
        ]
        joined = " ".join(t for t in texts if t) or caption
        rec = token_recall(prompts[k], joined)
        if rec is not None:
            scores.append(rec)
    return safe_mean(scores)


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if not ctx.prompts:
        metrics["prompt_adherence_gen"] = {
            "score": None, "reason": "no anticipated prompts supplied",
        }
        return metrics

    prompts = [p["positive_prompt"] for p in ctx.prompts]
    use_clip = bool(ctx.param("use_clip_text", False))
    sim_range = ctx.param("clip_text_sim_range", [0.10, 0.35])

    gen_feats = ctx.gen_clip()
    orig_feats = ctx.orig_clip()
    o_int = max(1, int(ctx.orig("clip_extractor").get("frame_interval", 1) or 1))
    g_int = max(1, int(ctx.gen("clip_extractor").get("frame_interval", 1) or 1))
    gen_n = ctx.align.gen_num_frames or (
        gen_feats.shape[0] * g_int if gen_feats is not None else 0
    )
    # The anticipation prompts describe the FUTURE. In future_only mode
    # the generated video carries `gen_start` prepended context frames —
    # chunking from 0 would score prompt k against copied conditioning
    # content. Start the prompt chunks at the first generated frame.
    gen_lo = ctx.align.window_start_gen
    gen_chunks = _chunk_bounds(gen_n, len(prompts), start_frame=gen_lo)

    # Original post-PNR window split into the same number of chunks,
    # index-aligned with the prompts (None for empty chunks).
    orig_window = [o for o, _ in ctx.align.pairs]
    orig_chunks: List[Optional[range]] = []
    if orig_window:
        edges = np.linspace(0, len(orig_window), len(prompts) + 1).astype(int)
        for i in range(len(prompts)):
            lo, hi = int(edges[i]), int(edges[i + 1])
            if hi > lo:
                orig_chunks.append(range(orig_window[lo], orig_window[hi - 1] + 1))
            else:
                orig_chunks.append(None)

    method = "lexical"
    adherence_gen = adherence_orig = None
    if use_clip and gen_feats is not None:
        backend = _get_clip_backend()
        if backend is not None:
            text_embs = backend.embed_texts(prompts)
            adherence_gen = _clip_adherence(
                text_embs, gen_feats, gen_chunks, sim_range, g_int
            )
            if orig_feats is not None and orig_chunks:
                adherence_orig = _clip_adherence(
                    text_embs, orig_feats, orig_chunks, sim_range, o_int
                )
            method = "clip"

    if method == "lexical":
        gen_caption = ctx.gen("video_captioner").get("caption", "")
        gen_fc = ctx.gen("frame_captioner").get("frame_captions", {}) or {}
        adherence_gen = _lexical_adherence(prompts, gen_caption, gen_fc, gen_chunks)
        orig_caption = ctx.orig("video_captioner").get("caption", "")
        orig_fc = ctx.orig("frame_captioner").get("frame_captions", {}) or {}
        adherence_orig = _lexical_adherence(prompts, orig_caption, orig_fc, orig_chunks)

    metrics["prompt_adherence_gen"] = {
        "score": adherence_gen,
        "method": method,
        "num_chunks": len(prompts),
    }
    metrics["prompt_correctness_orig"] = {
        "score": adherence_orig,
        "method": method,
    }
    if adherence_gen is not None and adherence_orig is not None and adherence_orig > 1e-6:
        metrics["conditioning_realisation"] = {
            "score": clamp01(adherence_gen / adherence_orig),
        }
    else:
        metrics["conditioning_realisation"] = {"score": None}
    return metrics
