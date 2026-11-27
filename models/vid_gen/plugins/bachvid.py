"""
BachVid Plugin — Identity Feature Caching (Lightweight Variant).

Training-free identity preservation via attention-feature caching across
chunked generation.  During chunk 0, caches self-attention **outputs** at
anchor-frame token positions from identity-critical transformer layers.
During chunks 1+, blends the cached features back into the same
positions to pull the generation toward the established identity.

Reference:
    "BachVid: Training-Free Consistent Background and Character Video
    Generation" (2025).

This implements the **lightweight variant** suitable for video
continuation (vs. multi-shot story generation):
- Caches from chunk 0's denoising pass (no separate identity video)
- Only caches the anchor-frame positions (1-3 latent frames, not all)
- Caches from identity-critical layers (first/last 25% of depth)
- Supports CPU offloading between chunks for memory efficiency

IMPORTANT: this plugin only works when the SAME plugin instance is
reused across all chunks of a segment (the cache lives on the instance).
The model wrapper must keep the PluginStack alive across
``generate_continuation`` calls — creating a fresh stack per chunk
silently disables injection.

Overhead: ~5% during cache (chunk 0), ~8% during injection (chunks 1+).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

from models.vid_gen.plugins.base import InferencePlugin, is_temporal_self_attention

logger = logging.getLogger(__name__)


def count_transformer_blocks(transformer: Any) -> int:
    """Count the main transformer blocks of a DiT.

    Prefers the standard module-list attributes (``blocks`` /
    ``transformer_blocks``); falls back to counting distinct top-level
    ``blocks.<N>`` module names.  Never substring-matches arbitrary
    submodules (a Wan 14B model has thousands of modules whose names
    contain "block").
    """
    for attr in ("blocks", "transformer_blocks"):
        blocks = getattr(transformer, attr, None)
        if blocks is not None:
            try:
                return len(blocks)
            except TypeError:
                pass

    indices = set()
    for name, _ in transformer.named_modules():
        m = re.match(r"^(?:transformer_)?blocks\.(\d+)$", name)
        if m:
            indices.add(int(m.group(1)))
    return len(indices)


def _select_identity_layers(
    total_blocks: int,
    mode: str = "auto",
    explicit_layers: Optional[List[int]] = None,
) -> List[int]:
    """Select transformer block indices for identity caching.

    Parameters
    ----------
    total_blocks : int
        Total number of transformer blocks in the DiT.
    mode : str
        ``"auto"`` (first/last 25%) or ``"explicit"``.
    explicit_layers : list of int, optional
        Explicit block indices (when mode is not auto).

    Returns
    -------
    list of int
        Block indices to cache from.
    """
    if mode != "auto" and explicit_layers:
        return sorted(set(explicit_layers))

    # Auto: first 25% and last 25% of blocks
    quarter = max(1, total_blocks // 4)
    first = list(range(quarter))
    last = list(range(total_blocks - quarter, total_blocks))
    return sorted(set(first + last))


class BachVidCacheProcessor:
    """Attention processor that caches / injects identity features.

    Both caching and injection operate on the attention **output** at
    anchor-frame token positions, so the cached features and the
    injection site live in the same representation space.

    Parameters
    ----------
    original_processor : Any
        The base attention processor.
    plugin : BachVidPlugin
        Parent plugin instance.
    block_idx : int
        Transformer block index.
    """

    def __init__(self, original_processor, plugin: "BachVidPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, hidden_states, *args, **kwargs):
        """Run attention and cache/inject output features as appropriate."""
        output = self._original(attn, hidden_states, *args, **kwargs)

        # Cross-attention safety net.
        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )
        if is_cross:
            return output

        plugin = self._plugin
        if plugin._mode not in ("cache", "inject") or plugin.probe_active:
            # Probe re-forwards (TTO plugins) must not advance the CFG
            # branch counter or contaminate the cache.
            return output

        step_idx = plugin._current_step
        # Wan pipelines run the conditional and unconditional CFG branches
        # as SEQUENTIAL transformer calls; the per-step call index tells
        # them apart so each branch caches/injects its own features.
        branch_idx = plugin._next_branch_index(self._block_idx)

        if plugin._mode == "cache":
            self._cache_features(output, step_idx, branch_idx)
        else:
            output = self._inject_features(output, step_idx, branch_idx)

        return output

    def _anchor_token_span(self, seq_len: int) -> Optional[Tuple[int, int]]:
        """(offset, n_tokens) of the anchor latent frames' token span.

        Reference latents may be PREPENDED to the video token sequence by
        some diffusers builds, so the video's first latent frame does not
        necessarily start at token 0.  The video occupies the LAST
        ``num_latent_frames * spatial`` tokens; the anchor frames are the
        leading frames of that tail-aligned span.
        """
        plugin = self._plugin
        spatial = plugin._spatial_per_frame
        if not spatial or spatial < 1:
            plugin.warn_once(
                "BachVid: spatial_tokens_per_frame unavailable — cannot "
                "align tokens to latent frames; plugin inactive."
            )
            return None
        if seq_len % spatial != 0:
            plugin.warn_once(
                f"BachVid: sequence length {seq_len} not divisible by "
                f"spatial_tokens_per_frame={spatial}; plugin inactive "
                f"for this layer."
            )
            return None

        offset = 0
        num_latent = plugin._num_latent_frames
        if num_latent:
            video_tokens = int(num_latent) * spatial
            if video_tokens > seq_len:
                plugin.warn_once(
                    f"BachVid: sequence length {seq_len} is shorter than "
                    f"the expected video span ({video_tokens} tokens) — "
                    f"plugin inactive for this layer."
                )
                return None
            offset = seq_len - video_tokens

        anchor_tokens = plugin._anchor_frame_count * spatial
        if offset + anchor_tokens > seq_len:
            return None
        return offset, anchor_tokens

    def _cache_features(self, output: torch.Tensor, step_idx: int,
                        branch_idx: int) -> None:
        """Cache anchor-position attention output from the current step."""
        plugin = self._plugin
        if step_idx % plugin._cache_every_n != 0:
            return

        span = self._anchor_token_span(output.shape[1])
        if span is None:
            return
        offset, anchor_tokens = span

        anchor_features = output[:, offset:offset + anchor_tokens].detach()
        if plugin._move_to_cpu:
            anchor_features = anchor_features.cpu()

        plugin._kv_cache[(self._block_idx, step_idx, branch_idx)] = (
            anchor_features
        )

    def _inject_features(self, output: torch.Tensor, step_idx: int,
                         branch_idx: int) -> torch.Tensor:
        """Blend cached identity features into the current output."""
        plugin = self._plugin

        # Find nearest cached step
        cached_step = (step_idx // plugin._cache_every_n) * plugin._cache_every_n
        cached = plugin._kv_cache.get(
            (self._block_idx, cached_step, branch_idx),
        )
        if cached is None:
            # Branch-count mismatch between chunks (e.g. guidance toggled)
            # — fall back to the conditional branch's cache.
            cached = plugin._kv_cache.get((self._block_idx, cached_step, 0))
        if cached is None:
            return output

        span = self._anchor_token_span(output.shape[1])
        if span is None:
            return output
        offset, anchor_tokens = span

        cached_tokens = cached.shape[1]
        n_tokens = min(cached_tokens, anchor_tokens)
        if cached.shape[0] != output.shape[0]:
            plugin.warn_once(
                f"BachVid: cached batch size {cached.shape[0]} != current "
                f"{output.shape[0]} — injection skipped."
            )
            return output

        cached = cached[:, :n_tokens].to(
            device=output.device, dtype=output.dtype,
        )

        # Blend cached identity features into the anchor positions.
        strength = plugin._injection_strength
        output = output.clone()
        output[:, offset:offset + n_tokens] = (
            (1.0 - strength) * output[:, offset:offset + n_tokens]
            + strength * cached
        )
        return output


class BachVidPlugin(InferencePlugin):
    """Identity feature caching for cross-chunk character consistency.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active.
    cache_layers : str or list of int
        ``"auto"`` (first/last 25% of blocks) or explicit indices.
    cache_every_n_steps : int
        Cache features every N denoising steps (default 3).
    anchor_frame_count : int
        Number of leading **latent** frames to cache identity from
        (default 1 — with Wan's VAE, latent frame 0 is exactly pixel
        frame 0).
    injection_strength : float
        Blend factor for injected features (default 0.7).
    move_cache_to_cpu : bool
        Move cached tensors to CPU between chunks (default True).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._cache_layers_cfg = config.get("cache_layers", "auto")
        self._cache_every_n = max(1, int(config.get("cache_every_n_steps", 3)))
        self._anchor_frame_count = config.get("anchor_frame_count", 1)
        self._injection_strength = config.get("injection_strength", 0.7)
        self._move_to_cpu = config.get("move_cache_to_cpu", True)

        # Runtime state — _kv_cache intentionally survives across
        # setup/teardown cycles (cross-chunk identity memory).
        self._spatial_per_frame: Optional[int] = None
        self._num_latent_frames: Optional[int] = None
        self._mode: str = "inactive"  # "cache", "inject", "inactive"
        self._current_step: int = 0
        self._identity_layers: List[int] = []
        # Key: (block_idx, step_idx, cfg_branch_idx).
        self._kv_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}
        # Per-block call counter within the current denoising step —
        # distinguishes the sequential cond/uncond CFG branches.
        self._step_call_counts: Dict[int, int] = {}
        self._shared: Optional[Dict[str, Any]] = None
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "bachvid"

    @property
    def probe_active(self) -> bool:
        """True while a TTO plugin runs a gradient probe re-forward —
        probe calls must not advance the CFG branch counter."""
        return bool(self._shared and self._shared.get("probe_active"))

    def _next_branch_index(self, block_idx: int) -> int:
        """Return this block's call index within the current step.

        0 = first (conditional) CFG branch, 1 = second (unconditional).
        Reset every step by :meth:`on_step_end`.
        """
        idx = self._step_call_counts.get(block_idx, 0)
        self._step_call_counts[block_idx] = idx + 1
        return idx

    def warn_once(self, message: str) -> None:
        """Log a warning the first time; debug afterwards."""
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)
        else:
            logger.debug(message)

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        self._spatial_per_frame = kwargs.get("spatial_tokens_per_frame")
        self._num_latent_frames = kwargs.get("num_latent_frames")
        self._shared = kwargs.get("shared")
        self._current_step = 0
        self._step_call_counts = {}
        self._warned = set()

        # Determine total blocks from transformer
        transformer = getattr(pipe, "transformer", None)
        total_blocks = count_transformer_blocks(transformer) \
            if transformer is not None else 0
        if total_blocks == 0:
            total_blocks = 40  # Reasonable default for Wan 14B
            logger.warning(
                "BachVid: could not count transformer blocks, assuming %d.",
                total_blocks,
            )

        # Select identity layers
        if isinstance(self._cache_layers_cfg, list):
            self._identity_layers = sorted(set(self._cache_layers_cfg))
        else:
            self._identity_layers = _select_identity_layers(total_blocks)

        # Set mode based on chunk index
        if chunk_idx == 0:
            self._mode = "cache"
            # Clear cache for fresh recording
            self._kv_cache.clear()
            logger.info(
                "BachVid: CACHE mode (chunk 0), %d identity layers "
                "(of %d blocks), every %d steps, %d anchor latent frames",
                len(self._identity_layers), total_blocks,
                self._cache_every_n, self._anchor_frame_count,
            )
        elif self._kv_cache:
            self._mode = "inject"
            logger.info(
                "BachVid: INJECT mode (chunk %d), %d cached entries, "
                "strength=%.2f",
                chunk_idx, len(self._kv_cache), self._injection_strength,
            )
        else:
            self._mode = "inactive"
            logger.warning(
                "BachVid: chunk %d but no cache available — was the "
                "PluginStack recreated between chunks? Deactivating.",
                chunk_idx,
            )

    def teardown(self, pipe: Any) -> None:
        # Don't clear cache on teardown — it persists across chunks
        self._current_step = 0

    def _is_active_layer(self, block_idx: int) -> bool:
        """Check if a block index is in the identity layer set."""
        return block_idx in self._identity_layers

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Wrap self-attention processors for identity-critical layers."""
        if self._mode == "inactive":
            return None
        if not is_temporal_self_attention(processor_key):
            return None
        if not self._is_active_layer(block_idx):
            return None
        return BachVidCacheProcessor(original_processor, self, block_idx)

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Track current step index for cache/inject timing.

        The forward that follows this callback is step ``step_index + 1``,
        so ``_current_step`` is set to that: during the forward pass of
        step *s*, ``_current_step`` is exactly *s* (storing ``step_index``
        itself would leave steps 0 and 1 sharing index 0, overwriting
        step 0's cache entries).  Cache and inject use the same
        convention, so keys stay aligned across chunks.
        """
        self._current_step = step_index + 1
        # New step → reset the per-block CFG branch counters.
        self._step_call_counts = {}
        return callback_kwargs

    def get_cache_size(self) -> int:
        """Return the number of cached entries (for diagnostics)."""
        return len(self._kv_cache)

    def clear_cache(self) -> None:
        """Explicitly clear the identity cache."""
        self._kv_cache.clear()
        logger.debug("BachVid: cache cleared.")
