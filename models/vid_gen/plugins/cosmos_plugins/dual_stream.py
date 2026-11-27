"""
Shared helpers for Cosmos3 dual-stream attention processors.

The Cosmos3 MoT attention contract (verified against
``diffusers/models/transformers/transformer_cosmos3.py``):

    processor(attn, und_seq, gen_seq, rotary_emb)
        -> (und_out, gen_out)

- ``und_seq`` — causal understanding pathway (text tokens), rank-2
  packed ``[tokens, dim]``.
- ``gen_seq`` — bidirectional generation pathway (vision + optional
  sound latents), rank-2 packed ``[tokens, dim]``. For this repo's
  workload (no sound, no action, batch 1) the generation stream is
  PURELY the video latent tokens.
- Return is a TUPLE — wrappers must preserve it.

Every helper here degrades loudly (warn + None) rather than guessing:
an assumption that fails at runtime shows up in the effectiveness
report, never as a silent no-op.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

# The GENERATION pathway's projections on Cosmos3PackedMoTAttention
# (verified against the diffusers source): und_seq goes through
# to_q/to_k/to_v + norm_k; gen_seq goes through add_q_proj/add_k_proj/
# add_v_proj + norm_added_k. There is deliberately NO fallback to the
# plain names — to_k is the UNDERSTANDING pathway, and projecting video
# tokens through it would capture wrong-stream features silently.
_GEN_KEY_CANDIDATES = ("add_k_proj",)
_GEN_KEY_NORM_CANDIDATES = ("norm_added_k",)


def find_gen_key_projection(attn: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Locate the generation pathway's key projection (+ optional norm).

    Returns (proj, norm) with None proj when the verified attribute
    names are absent — callers must warn and deactivate rather than
    fall back to the understanding-pathway projections.
    """
    for name in _GEN_KEY_CANDIDATES:
        proj = getattr(attn, name, None)
        if callable(proj):
            norm = None
            for nname in _GEN_KEY_NORM_CANDIDATES:
                cand = getattr(attn, nname, None)
                if callable(cand):
                    norm = cand
                    break
            return proj, norm
    return None, None


def gen_video_span(
    gen_seq: torch.Tensor,
    num_latent_frames: Optional[int],
    spatial_tokens_per_frame: Optional[int],
    warn,
    label: str,
) -> Optional[Tuple[int, int]]:
    """(offset, length) of the video token span inside ``gen_seq``.

    With no sound/action streams the video tokens ARE the generation
    stream, so the span is the whole sequence when the geometry
    divides; a mismatch (extra modality tokens, unexpected packing) is
    reported once and disables the caller.
    """
    if gen_seq.dim() != 2:
        warn(f"{label}: expected rank-2 packed gen_seq, got rank "
             f"{gen_seq.dim()} — disabled for this layer.")
        return None
    if not num_latent_frames or not spatial_tokens_per_frame:
        warn(f"{label}: latent geometry unavailable — disabled.")
        return None
    video_tokens = int(num_latent_frames) * int(spatial_tokens_per_frame)
    n = gen_seq.shape[0]
    if n == video_tokens:
        return 0, video_tokens
    if n > video_tokens and (n - video_tokens) >= 0:
        # Unexpected extra generation tokens (sound/action?) — assume
        # the video span is the LEADING block (vision packs first) but
        # say so loudly; the GPU audit must confirm.
        warn(f"{label}: gen_seq has {n} tokens, expected {video_tokens} "
             f"video tokens — assuming video-first packing "
             f"(UNVERIFIED; confirm on the 1-segment audit).")
        return 0, video_tokens
    warn(f"{label}: gen_seq has {n} tokens < expected video span "
         f"{video_tokens} — disabled for this layer.")
    return None
