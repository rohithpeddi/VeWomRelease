"""
BachVid — Cosmos3 port (dual-stream).

Cache/inject mechanics carry over conceptually; the attention call
contract does not: Cosmos3's processor is

    __call__(attn, und_seq, gen_seq, rotary_emb) -> (und_out, gen_out)

with rank-2 packed streams. The inherited Wan ``__call__`` would treat
``gen_seq`` as cross-attention context and skip everything, and its
cache/inject helpers assume a rank-3 tensor output. This port
implements the dual-stream ``__call__`` directly: it delegates to the
original processor, then caches / injects identity features on the
GENERATION output's anchor span (the leading latent frames of the
video token span), preserving the tuple return.

Cosmos-specific facts (introspection 2026-08-12):
* Blocks live under ``transformer.layers`` (64 decoder layers).
* CFG branch convention is unverified — the sequential-call counter is
  kept, and a token-count guard skips injection on mismatch. Confirm
  on the 1-segment GPU audit.

Effectiveness counters (``cached_entries`` / ``injected_calls``) feed
the CosmosPluginStack telemetry.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import torch

from models.vid_gen.plugins.bachvid import (
    BachVidPlugin,
    _select_identity_layers,
    count_transformer_blocks,
)
from models.vid_gen.plugins.cosmos_plugins.arch import get_profile
from models.vid_gen.plugins.cosmos_plugins.dual_stream import gen_video_span

logger = logging.getLogger(__name__)


class CosmosBachVidCacheProcessor:
    """Dual-stream cache/inject on the generation pathway output."""

    def __init__(self, original_processor, plugin: "CosmosBachVidPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, und_seq, gen_seq, rotary_emb):
        out = self._original(attn, und_seq, gen_seq, rotary_emb)

        plugin = self._plugin
        if plugin._mode not in ("cache", "inject") or plugin.probe_active:
            return out
        if not (isinstance(out, tuple) and len(out) == 2):
            plugin.warn_once(
                f"BachVid[cosmos3]: processor at layer {self._block_idx} "
                f"returned {type(out).__name__}, expected "
                f"(und_out, gen_out) tuple — plugin inactive here."
            )
            return out

        und_out, gen_out = out
        try:
            step_idx = plugin._current_step
            branch_idx = plugin._next_branch_index(self._block_idx)
            if plugin._mode == "cache":
                self._cache(gen_out, step_idx, branch_idx)
            else:
                gen_out = self._inject(gen_out, step_idx, branch_idx)
        except Exception as e:  # noqa: BLE001 — never break generation
            plugin.warn_once(
                f"BachVid[cosmos3]: cache/inject failed at layer "
                f"{self._block_idx}: {e} — no effect on this layer."
            )
        return und_out, gen_out

    def _anchor_span(self, gen_out: torch.Tensor) -> Optional[Tuple[int, int]]:
        plugin = self._plugin
        span = gen_video_span(
            gen_out, plugin._num_latent_frames, plugin._spatial_per_frame,
            plugin.warn_once, "BachVid[cosmos3]",
        )
        if span is None:
            return None
        offset, length = span
        anchor_tokens = (
            plugin._anchor_frame_count * int(plugin._spatial_per_frame)
        )
        if anchor_tokens > length:
            return None
        return offset, anchor_tokens

    def _cache(self, gen_out: torch.Tensor, step_idx: int,
               branch_idx: int) -> None:
        plugin = self._plugin
        if step_idx % plugin._cache_every_n != 0:
            return
        span = self._anchor_span(gen_out)
        if span is None:
            return
        offset, anchor_tokens = span
        feats = gen_out[offset:offset + anchor_tokens].detach()
        if plugin._move_to_cpu:
            feats = feats.cpu()
        plugin._kv_cache[(self._block_idx, step_idx, branch_idx)] = feats
        plugin.cached_entries += 1

    def _inject(self, gen_out: torch.Tensor, step_idx: int,
                branch_idx: int) -> torch.Tensor:
        plugin = self._plugin
        cached_step = (
            step_idx // plugin._cache_every_n
        ) * plugin._cache_every_n
        cached = plugin._kv_cache.get(
            (self._block_idx, cached_step, branch_idx),
        )
        if cached is None:
            # Branch-count mismatch between chunks — fall back to the
            # conditional branch's cache.
            cached = plugin._kv_cache.get(
                (self._block_idx, cached_step, 0),
            )
        if cached is None:
            return gen_out

        span = self._anchor_span(gen_out)
        if span is None:
            return gen_out
        offset, anchor_tokens = span

        n = min(cached.shape[0], anchor_tokens)
        if cached.shape[-1] != gen_out.shape[-1]:
            plugin.warn_once(
                f"BachVid[cosmos3]: cached dim {cached.shape[-1]} != "
                f"current {gen_out.shape[-1]} — injection skipped."
            )
            return gen_out

        cached = cached[:n].to(device=gen_out.device, dtype=gen_out.dtype)
        strength = plugin._injection_strength
        gen_out = gen_out.clone()
        gen_out[offset:offset + n] = (
            (1.0 - strength) * gen_out[offset:offset + n]
            + strength * cached
        )
        plugin.injected_calls += 1
        return gen_out


class CosmosBachVidPlugin(BachVidPlugin):
    """Identity feature caching on the Cosmos3 MoT decoder."""

    def __init__(self, config):
        super().__init__(config)
        self.cached_entries = 0
        self.injected_calls = 0

    @staticmethod
    def _count_blocks(transformer: Any) -> int:
        """Count Cosmos3 decoder layers (``transformer.layers``)."""
        layers = getattr(transformer, "layers", None)
        if layers is not None:
            try:
                return len(layers)
            except TypeError:
                pass
        return count_transformer_blocks(transformer)

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        # Mirror the Wan setup but count blocks Cosmos3-style. Calling
        # super().setup() and re-selecting afterwards would double-log a
        # wrong-block-count warning, so the (short) logic is replicated.
        self._spatial_per_frame = kwargs.get("spatial_tokens_per_frame")
        self._num_latent_frames = kwargs.get("num_latent_frames")
        self._shared = kwargs.get("shared")
        self._current_step = 0
        self._step_call_counts = {}
        self._warned = set()
        self.cached_entries = 0
        self.injected_calls = 0

        transformer = getattr(pipe, "transformer", None)
        total_blocks = self._count_blocks(transformer) \
            if transformer is not None else 0
        if total_blocks == 0:
            total_blocks = 64  # Cosmos3OmniTransformer depth (verified)
            logger.warning(
                "BachVid[cosmos3]: could not count transformer layers, "
                "assuming %d.", total_blocks,
            )

        if isinstance(self._cache_layers_cfg, list):
            self._identity_layers = sorted(set(self._cache_layers_cfg))
        else:
            self._identity_layers = _select_identity_layers(total_blocks)

        if chunk_idx == 0:
            self._mode = "cache"
            self._kv_cache.clear()
            logger.info(
                "BachVid[cosmos3]: CACHE mode (chunk 0), %d identity "
                "layers (of %d layers), every %d steps, %d anchor latent "
                "frames",
                len(self._identity_layers), total_blocks,
                self._cache_every_n, self._anchor_frame_count,
            )
        elif self._kv_cache:
            self._mode = "inject"
            logger.info(
                "BachVid[cosmos3]: INJECT mode (chunk %d), %d cached "
                "entries, strength=%.2f",
                chunk_idx, len(self._kv_cache), self._injection_strength,
            )
        else:
            self._mode = "inactive"
            logger.warning(
                "BachVid[cosmos3]: chunk %d but no cache available — was "
                "the PluginStack recreated between chunks? Deactivating.",
                chunk_idx,
            )

    def effectiveness(self) -> dict:
        """Per-MODE effective condition (cache_size alone is carryover
        state from chunk 0 and must NOT pass inject mode)."""
        report = {
            "cached_entries": self.cached_entries,
            "injected_calls": self.injected_calls,
            "cache_size": self.get_cache_size(),
        }
        if self._mode == "cache":
            report["effective"] = self.cached_entries > 0
            if report["effective"]:
                report["legit_skip"] = (
                    "chunk 0 is cache-only (injection starts at chunk 1)"
                )
        elif self._mode == "inject":
            report["effective"] = self.injected_calls > 0
        else:
            report["effective"] = False
        return report

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Wrap video-stream self-attention on identity-critical layers."""
        if self._mode == "inactive":
            return None
        if not get_profile().is_video_self_attention(processor_key):
            return None
        if not self._is_active_layer(block_idx):
            return None
        return CosmosBachVidCacheProcessor(original_processor, self, block_idx)
