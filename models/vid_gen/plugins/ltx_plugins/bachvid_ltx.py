"""
BachVid — LTX-2.5 port (torch forward hooks).

Identity feature caching across chunks, adapted to the ltx_pipelines
transformer where no processor registry exists: the LtxPluginStack
registers a forward hook per attention module; this plugin caches the
module OUTPUT's anchor-token span during chunk 0 and blends the cache
back on chunks 1+ (returning a new output from the hook — torch
replaces the module output with a hook's non-None return value).

Honest semantics (why ``plugins_ltx25.bachvid.enabled`` stays FALSE
until a GPU audit validates each of these):

* **Layer selection** — the stack reports the transformer's total
  block count at context entry (``set_block_count``), and hooks land
  only on BachVid's identity layers (first/last 25%, or explicit
  ``cache_layers``), not every attn1.
* **Call indexing, not denoising steps** — the LTX stack exposes no
  step callback, so cache/inject keys use the PER-MODULE CALL INDEX
  ``(module_name, call_idx)`` with EXACT-match lookup. Chunks with
  identical step counts and CFG structure replay the same call
  sequence, so cond/uncond branches land on distinct indices and a
  cached conditional feature can never be injected into an
  unconditional call (the old ``idx // n`` bucketing could). If the
  inject chunk's call sequence differs (different steps/CFG), lookups
  simply miss — injection count drops and the effectiveness gate
  reports it.
* **Anchor span** — the LEADING ``anchor_fraction`` of the sequence;
  coarser than the Wan/Cosmos frame-exact spans (token geometry
  unverified).
* The effectiveness counter proves tensors changed, NOT that the
  mechanism is scientifically as-intended — GPU validation decides.

Shape defensiveness: rank-3 ``(B, seq, D)`` expected (rank-2 packed
handled); anything else warns once and skips the module.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

from models.vid_gen.plugins.bachvid import (
    BachVidPlugin,
    _select_identity_layers,
)

logger = logging.getLogger(__name__)


class LtxBachVidPlugin(BachVidPlugin):
    """Identity caching on the LTX transformer via forward hooks.

    Extra configuration
    -------------------
    anchor_fraction : float
        Leading fraction of the attention output sequence treated as
        the identity anchor (default 0.1). Frame-exact anchoring
        needs verified token geometry — tune after the GPU audit.
    """

    # This plugin is ATTENTION-OUTPUT FEATURE INJECTION, not literal
    # KV-cache injection — recorded in the effectiveness report so
    # experiment labels never overclaim.
    MECHANISM = "attention-output feature injection"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._anchor_fraction = float(config.get("anchor_fraction", 0.1))
        # Renamed from the misleading cache_every_n_steps: the LTX
        # stack has no step callback, so the schedule counts MODULE
        # CALLS. The old key is accepted with a deprecation warning.
        if "cache_every_n_steps" in config \
                and "cache_every_n_calls" not in config:
            logger.warning(
                "BachVid[ltx25]: 'cache_every_n_steps' is deprecated "
                "here (there are no step callbacks on the LTX stack) — "
                "use 'cache_every_n_calls'.")
        self._cache_every_n = max(1, int(
            config.get("cache_every_n_calls",
                       config.get("cache_every_n_steps", 3))))
        # CPU cache byte budget: on exceed, caching STOPS (recorded) —
        # never unbounded growth, never silent eviction of keys the
        # inject pass will look up.
        self._max_cache_bytes = int(
            float(config.get("max_cache_mb", 512)) * 1024 * 1024)
        self.cache_bytes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.shape_mismatches = 0
        self.cache_full = False
        self.cached_entries = 0
        self.injected_calls = 0
        # module name -> monotone call counter (exact-match cache key).
        self._call_counts: Dict[str, int] = {}
        # Total transformer blocks, reported by the stack at context
        # entry — drives identity-layer selection.
        self._total_blocks: int = 0

    def set_block_count(self, n_blocks: int) -> None:
        """Called by the stack at transformer-context entry — resolves
        the identity layers now that the depth is known."""
        self._total_blocks = int(n_blocks)
        if isinstance(self._cache_layers_cfg, list):
            self._identity_layers = sorted(set(self._cache_layers_cfg))
        else:
            self._identity_layers = _select_identity_layers(n_blocks)
        logger.info(
            "BachVid[ltx25]: %d transformer blocks — identity layers "
            "%s.", n_blocks, self._identity_layers,
        )

    def setup(self, pipe: Any, *, num_frames: int, chunk_idx: int = 0,
              num_inference_steps: int = 30, **kwargs) -> None:
        self._shared = kwargs.get("shared")
        self._warned = set()
        self.cached_entries = 0
        self.injected_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.shape_mismatches = 0
        self._call_counts = {}

        if chunk_idx == 0:
            self._mode = "cache"
            self._kv_cache.clear()
            self.cache_bytes = 0
            self.cache_full = False
            logger.info(
                "BachVid[ltx25]: CACHE mode (chunk 0), anchor "
                "fraction %.2f, every %d calls.",
                self._anchor_fraction, self._cache_every_n,
            )
        elif self._kv_cache:
            self._mode = "inject"
            logger.info(
                "BachVid[ltx25]: INJECT mode (chunk %d), %d cached "
                "entries, strength=%.2f",
                chunk_idx, len(self._kv_cache), self._injection_strength,
            )
        else:
            self._mode = "inactive"
            logger.warning(
                "BachVid[ltx25]: chunk %d but no cache — was the "
                "PluginStack recreated between chunks? Deactivating.",
                chunk_idx,
            )
        # Identity layers are resolved by set_block_count at ctx entry.
        self._identity_layers = None

    def teardown(self, pipe: Any) -> None:
        self._call_counts = {}

    # -- hook factory (the LtxPluginStack surface) -----------------------

    def make_forward_hook(self, module_name: str, block_idx: int):
        """Hook for this attention module, or None (non-identity layer).

        Identity-layer filtering: only the first/last-25% blocks (or
        explicit cache_layers) get hooks — never every attn1. A module
        with no parseable index (-1) is skipped when selection is
        available (unknown depth position = not provably an identity
        layer).
        """
        if self._mode == "inactive":
            return None
        if self._identity_layers is not None:
            if block_idx < 0 or block_idx not in self._identity_layers:
                return None
        elif block_idx >= 0:
            self.warn_once(
                "BachVid[ltx25]: set_block_count was not called — "
                "identity-layer selection unavailable; hooking every "
                "matched module (stack too old?)."
            )

        plugin = self

        def _hook(module, args, output):
            try:
                return plugin._on_attention_output(
                    module_name, block_idx, output,
                )
            except Exception as e:  # noqa: BLE001 — never break gen
                plugin.warn_once(
                    f"BachVid[ltx25]: hook failed on {module_name}: "
                    f"{e} — no effect on this module."
                )
                return None

        return _hook

    # -- cache / inject on outputs ----------------------------------------

    def _coerce(self, output) -> Tuple[Optional[torch.Tensor], Any]:
        """(tensor, container) — supports raw tensors and 1-tuples."""
        if torch.is_tensor(output):
            return output, None
        if isinstance(output, tuple) and output \
                and torch.is_tensor(output[0]):
            return output[0], output
        return None, None

    def _anchor_span(self, seq_len: int) -> Tuple[int, int]:
        n = max(1, int(seq_len * self._anchor_fraction))
        return 0, n

    def _on_attention_output(self, module_name: str, block_idx: int,
                             output):
        tensor, container = self._coerce(output)
        if tensor is None:
            self.warn_once(
                f"BachVid[ltx25]: unsupported attention output type "
                f"{type(output).__name__} on {module_name} — skipped."
            )
            return None
        if tensor.dim() == 2:
            tensor3 = tensor.unsqueeze(0)
        elif tensor.dim() == 3:
            tensor3 = tensor
        else:
            self.warn_once(
                f"BachVid[ltx25]: rank-{tensor.dim()} attention output "
                f"on {module_name} — skipped."
            )
            return None

        # EXACT per-module call index as the key: chunks with the same
        # step count and CFG structure replay the same call sequence,
        # so cond/uncond branches occupy distinct indices and can never
        # cross-contaminate (the old idx//n bucketing could reuse one
        # entry across multiple CFG calls). Sequence drift between
        # chunks -> lookup misses -> the effectiveness gate reports it.
        idx = self._call_counts.get(module_name, 0)
        self._call_counts[module_name] = idx + 1
        key = (module_name, idx)

        offset, n_tok = self._anchor_span(tensor3.shape[1])
        if self._mode == "cache":
            if idx % max(self._cache_every_n, 1) == 0:
                if self.cache_full:
                    return None
                feats = tensor3[:, offset:offset + n_tok].detach()
                # Always materialize a COPY: a slice is a view backed
                # by the FULL attention tensor's storage — keeping it
                # would pin that whole allocation while cache_bytes
                # accounts only for the slice. (.to(copy=True) forces
                # the copy even when the tensor is already on CPU.)
                feats = (feats.to("cpu", copy=True) if self._move_to_cpu
                         else feats.clone())
                nbytes = feats.element_size() * feats.nelement()
                if self.cache_bytes + nbytes > self._max_cache_bytes:
                    # Stop caching (never evict — the inject pass would
                    # silently miss evicted keys) and record it.
                    self.cache_full = True
                    self.warn_once(
                        f"BachVid[ltx25]: cache byte budget "
                        f"({self._max_cache_bytes // (1024*1024)} MB) "
                        f"reached after {self.cached_entries} entries — "
                        f"caching stopped for this run."
                    )
                    return None
                self._kv_cache[key] = feats
                self.cache_bytes += nbytes
                self.cached_entries += 1
            return None  # no mutation during cache

        cached = self._kv_cache.get(key)
        if cached is None:
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        n = min(cached.shape[1], n_tok)
        if cached.shape[-1] != tensor3.shape[-1] \
                or cached.shape[0] != tensor3.shape[0]:
            self.shape_mismatches += 1
            self.warn_once(
                f"BachVid[ltx25]: cache shape {tuple(cached.shape)} "
                f"mismatches output {tuple(tensor3.shape)} on "
                f"{module_name} — injection skipped."
            )
            return None
        cached = cached[:, :n].to(device=tensor3.device,
                                  dtype=tensor3.dtype)
        s = self._injection_strength
        new = tensor3.clone()
        new[:, offset:offset + n] = (
            (1.0 - s) * new[:, offset:offset + n] + s * cached
        )
        self.injected_calls += 1
        if tensor.dim() == 2:
            new = new.squeeze(0)
        if container is not None:
            return (new,) + tuple(container[1:])
        return new

    # -- telemetry ----------------------------------------------------------

    def effectiveness(self) -> dict:
        report = {
            "mechanism": self.MECHANISM,
            "cached_entries": self.cached_entries,
            "injected_calls": self.injected_calls,
            "cache_size": len(self._kv_cache),
            "cache_bytes": self.cache_bytes,
            "cache_full": self.cache_full,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "shape_mismatches": self.shape_mismatches,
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
