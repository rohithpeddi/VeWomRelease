"""
MemAlign Plugin — retrieval-gated cross-chunk memory via test-time
optimization.

Training-free recast of MemLearner ("Learning to Query Context Memory
for Video World Models", ECCV 2026) for the chunked Wan-VACE
continuation pipeline.  MemLearner trains noise-initialized query tokens
that read a bank of clean context latents through the SHALLOW DiT
blocks; that retrieval policy cannot be reproduced without training, but
its functional goal — revisited/persistent content should match what
was generated before — decomposes into:

- a **memory bank** of shallow-block self-attention KEY features cached
  from every chunk's main forward (keys are the model's own retrieval
  index: matching probe keys against bank keys measures similarity in
  exactly the geometry the frozen model uses to decide "what is the
  same thing" — unlike BachVid's attention *outputs*, which are
  mixtures over all tokens), and
- a **retrieval-gated consistency loss** optimized on the latents at
  test time (the IntentAlign mechanism: truncated grad-enabled
  re-forward through the shallow blocks, RMS-normalized gradient steps
  on the generated latent frames only).

For each generated-region token the loss pulls its key toward its soft
top-k bank matches — but only through a hard gate that is the
hand-crafted stand-in for MemLearner's learned queries:

    gate_i = sigmoid((s_max_i - s0 - ramp * age_i) / beta)
             * mutual_i * static_i

- ``s0`` similarity threshold (CALIBRATE from diagnose mode);
- ``ramp * age`` — memory from older chunks must match much more
  strongly to anchor anything (the post-PNR staleness defense: the
  scene changes irreversibly and old memory must not pull it back);
- ``mutual_i`` — mutual-nearest-neighbor check (repeated-texture
  defense);
- ``static_i`` — tokens in the top ``motion_exclude_frac`` of latent
  temporal difference are NEVER anchored (the frozen-motion firewall:
  consistency priors clamp only slowly-varying identity/scene content;
  high-motion content stays free so genuine future dynamics survive).

The gate, top-k indices, and softmax weights are all detached — only
the probe-key/bank-key cosine carries gradient, so guidance cannot
open its own gate.

Like BachVid, the bank lives on the plugin instance and survives
teardown; the PluginStack must persist across chunks.  Chunk 0 only
fills the bank (there is nothing to retrieve yet); chunks 1+ retrieve.
Context-region tokens are never captured as probes and never updated —
they are real/carried-over content.

Modes:
    ``diagnose`` — capture-only: records top-1 similarities, matched
        bank positions, mutual-match flags and motion scores per step,
        plus a pooled raw-latent bank for offline correspondence
        verification; dumps npz per chunk at teardown.  RUN THIS FIRST:
        if frozen shallow keys do not localize cross-chunk
        correspondence on your data, guide mode has nothing to
        retrieve.  Calibrate ``gate_s0`` from the dumped similarity
        distributions before enabling guide.
    ``guide`` — gradient guidance (requires a bank, i.e. chunk >= 1).

Overhead (guide): the probe is a truncated forward+backward through
``max(probe_blocks)+1`` shallow blocks — with defaults comparable to
IntentAlign's ~10-15% per chunk.  Bank capture adds <1%; the retrieval
matmul is negligible.  Diagnose mode: ~1-3%.  Bank: ~10-20 MB fp16 CPU
per chunk at 832x480 defaults.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from models.vid_gen.plugins.base import (
    InferencePlugin,
    is_temporal_self_attention,
    iter_pipe_transformers,
)

logger = logging.getLogger(__name__)

#: Smoke-test gate (F2c).  With MEMALIGN_STRICT=1 a probe failure
#: aborts the run instead of silently disabling guidance for the
#: chunk -- a smoke test must not be able to pass by degrading.
STRICT = os.environ.get("MEMALIGN_STRICT", "") not in ("", "0")


class _EarlyExit(Exception):
    """Raised by the truncation hook to stop the probe forward early."""


# ---------------------------------------------------------------------------
# Memory bank
# ---------------------------------------------------------------------------

class MemoryBank:
    """Cross-chunk store of pooled shallow-attention key features.

    Entries are keyed ``(chunk_idx, block_idx, step_key)`` where
    ``step_key`` is a denoising step index (int) or ``"clean"`` (final-
    latent re-encode).  Values are ``(n_tokens, d)`` fp16 tensors
    (CPU-offloaded when configured).  ``latents[chunk_idx]`` holds a
    pooled raw-latent snapshot for offline correspondence verification.
    """

    def __init__(self, move_to_cpu: bool = True):
        self.move_to_cpu = move_to_cpu
        self.entries: Dict[Tuple[int, int, Any], torch.Tensor] = {}
        self.frames: Dict[int, int] = {}      # chunk -> frames per entry
        self.latents: Dict[int, torch.Tensor] = {}

    def put(self, chunk: int, block: int, step_key: Any,
            feats: torch.Tensor, n_frames: int) -> None:
        feats = feats.detach().to(torch.float16)
        if self.move_to_cpu:
            feats = feats.cpu()
        self.entries[(chunk, block, step_key)] = feats
        self.frames[chunk] = n_frames

    def chunks(self) -> List[int]:
        return sorted({k[0] for k in self.entries})

    def evict(self, keep_first: bool, keep_last: int,
              current_chunk: int) -> None:
        """Keep chunk 0 (optionally) + the last ``keep_last`` chunks."""
        past = [c for c in self.chunks() if c < current_chunk]
        retained = set(past[-keep_last:]) if keep_last > 0 else set()
        if keep_first and past:
            retained.add(past[0])
        drop = [k for k in self.entries if k[0] < current_chunk
                and k[0] not in retained]
        for k in drop:
            del self.entries[k]
        for c in list(self.latents):
            if c < current_chunk and c not in retained:
                del self.latents[c]

    def slice(
        self, block: int, step_key: Any, device, current_chunk: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Concatenate all past chunks' entries for (block, step_key).

        Returns ``(features (M, d) fp32 on device, ages (M,), meta
        (M, 2) [chunk, frame])`` or None when the bank has nothing for
        this key.  Falls back per chunk to the nearest available step
        key for the block.
        """
        feats, ages, meta = [], [], []
        for chunk in self.chunks():
            if chunk >= current_chunk:
                continue
            entry = self.entries.get((chunk, block, step_key))
            if entry is None:
                candidates = [
                    k[2] for k in self.entries
                    if k[0] == chunk and k[1] == block
                    and isinstance(k[2], int)
                ]
                if not candidates:
                    continue
                if isinstance(step_key, int):
                    nearest = min(candidates,
                                  key=lambda s: abs(s - step_key))
                else:
                    nearest = max(candidates)
                entry = self.entries[(chunk, block, nearest)]
            n_frames = self.frames.get(chunk, 0)
            n_tokens = entry.shape[0]
            per_frame = n_tokens // max(n_frames, 1)
            feats.append(entry)
            ages.append(torch.full((n_tokens,),
                                   float(current_chunk - chunk)))
            frame_idx = torch.arange(n_tokens) // max(per_frame, 1)
            meta.append(torch.stack([
                torch.full((n_tokens,), float(chunk)),
                frame_idx.float(),
            ], dim=1))
        if not feats:
            return None
        return (
            torch.cat(feats).to(device=device, dtype=torch.float32),
            torch.cat(ages).to(device),
            torch.cat(meta).to(device),
        )


# ---------------------------------------------------------------------------
# Attention processor — key capture on shallow self-attention blocks
# ---------------------------------------------------------------------------

class MemAlignKeyProcessor:
    """Wraps ``attn1`` of the probe blocks.  Passthrough + key capture.

    Capture modes (decided by the plugin's state machine):

    - **bank** — main forward, cond branch, no-grad: pooled keys of the
      bank region (all frames on chunk 0, generated frames after).
    - **diagnose** — main forward, cond branch, no-grad: pooled keys of
      the generated region (for similarity recording).
    - **probe** — inside the guided-update replay, grad-bearing pooled
      keys of the generated region (the loss input).
    - **clean** — inside the final-latent replay, no-grad bank capture.
    """

    def __init__(self, original_processor, plugin: "MemAlignPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, hidden_states, *args, **kwargs):
        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )
        if not is_cross:
            try:
                self._maybe_capture(attn, hidden_states)
            except Exception as e:  # noqa: BLE001 — never break generation
                self._plugin.warn_once(
                    f"MemAlign: key capture failed at block "
                    f"{self._block_idx}: {e}"
                )
        return self._original(attn, hidden_states, *args, **kwargs)

    def _maybe_capture(self, attn, hidden_states) -> None:
        plugin = self._plugin
        if plugin._in_probe:
            if plugin.capture_state == "probe":
                feats = self._pooled_keys(attn, hidden_states,
                                          region="gen", grad=True)
                if feats is not None:
                    plugin._probe_buffer[self._block_idx] = feats
            return
        if plugin._in_clean:
            feats = self._pooled_keys(attn, hidden_states,
                                      region="bank", grad=False)
            if feats is not None:
                plugin._clean_staging[self._block_idx] = feats.detach()
            return
        if plugin.capture_state == "bank" and plugin.is_cond_branch():
            feats = self._pooled_keys(attn, hidden_states,
                                      region="bank", grad=False)
            if feats is not None:
                plugin._bank_staging[self._block_idx] = feats.detach()
        elif plugin.capture_state == "diagnose" \
                and plugin.is_cond_branch():
            feats = self._pooled_keys(attn, hidden_states,
                                      region="gen", grad=False)
            if feats is not None:
                plugin._diag_probe[self._block_idx] = feats.detach()

    def _pooled_keys(
        self, attn, hidden_states, region: str, grad: bool,
    ) -> Optional[torch.Tensor]:
        """Pool the region's hidden states, project through the block's
        own key path (``norm_k(to_k(.))``), select a strided head
        subset, and flatten to ``(n_tokens, d)``."""
        plugin = self._plugin
        if hidden_states.dim() != 3:
            return None
        seq_len = hidden_states.shape[1]
        spatial = plugin.spatial_tokens_per_frame
        n_lat = plugin.num_latent_frames
        if not spatial or not n_lat:
            return None
        offset = seq_len - n_lat * spatial
        if offset < 0 or offset % spatial != 0:
            # offset < 0: a windowed re-invocation (FreeLong local
            # branch) or misalignment — a window slice's length is
            # divisible by ``spatial``, so this full-sequence guard is
            # load-bearing, not just a divisibility check.
            plugin.warn_once(
                f"MemAlign: sequence length {seq_len} does not cover "
                f"{n_lat} full latent frames (window slice or reference "
                f"tokens misalignment) — capture skipped."
            )
            return None

        ctx_lat = plugin.context_latent_frames or 0
        if region == "gen" or (region == "bank"
                               and plugin._chunk_idx > 0):
            lo = offset + ctx_lat * spatial
        else:
            lo = offset
        hi = offset + n_lat * spatial
        if hi <= lo:
            return None

        hs = hidden_states[:1, lo:hi]
        if not grad:
            hs = hs.detach()

        P = max(1, int(plugin.spatial_pool))
        if P > 1 and spatial % P == 0:
            F_here = hs.shape[1] // spatial
            D = hs.shape[-1]
            hs = hs.view(1, F_here, spatial // P, P, D).mean(dim=3)
            hs = hs.reshape(1, F_here * (spatial // P), D)

        key = attn.to_k(hs)
        norm_k = getattr(attn, "norm_k", None)
        if norm_k is not None:
            key = norm_k(key)

        heads = attn.heads
        head_dim = key.shape[-1] // heads
        n_tok = key.shape[1]
        k = key.view(1, n_tok, heads, head_dim)
        n_probe = int(plugin.probe_heads or 0)
        if 0 < n_probe < heads:
            head_idx = torch.linspace(
                0, heads - 1, n_probe, device=k.device,
            ).round().long().unique()
            k = k.index_select(2, head_idx)
        return k.reshape(n_tok, -1)  # (n_tokens, d)


# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------

class MemAlignPlugin(InferencePlugin):
    """Retrieval-gated cross-chunk memory consistency (TTO).

    Configuration
    -------------
    enabled : bool
    mode : str
        ``"diagnose"`` (capture + dump, default) or ``"guide"``.
    probe_blocks : list of int
        Shallow self-attention blocks to cache/probe (default [2, 4] —
        MemLearner's query layers live at ~18% depth; sweep 0-5 in
        diagnose mode).
    probe_heads : int
        Evenly-strided head subset for key features (default 8;
        0 = all).
    spatial_pool : int
        Flat spatial pooling factor (default 4 → 390 pooled tokens per
        latent frame at 832x480).
    bank_capture_every_n : int
        Main-forward bank snapshot grid (default 4).
    bank_step_range : list of float
        Step-fraction window for bank snapshots (default [0.0, 0.55] —
        must cover the probe's active range).
    guidance_lr : float
        RMS-normalized latent step (default 0.05 — a consistency prior
        should be gentler than IntentAlign's event objective).
    inner_steps, every_n_steps, active_step_range :
        As IntentAlign (defaults 1 / 2 / [0.0, 0.5]).
    topk : int
        Soft top-k bank matches per token (default 8).
    tau : float
        Softmax temperature over top-k similarities (default 0.07).
    gate_s0, gate_beta : float
        Similarity gate midpoint / width (defaults 0.55 / 0.03).
        CALIBRATE s0 from diagnose-mode similarity distributions.
    gate_s0_age_ramp : float
        Added to s0 per chunk of memory age (default 0.02) — stale
        memory must match more strongly.
    mutual_match : bool
        Require mutual nearest-neighbor agreement (default true).
    motion_exclude_frac : float
        Fraction of highest-motion generated tokens never anchored
        (default 0.25).
    keep_last_chunks : int
        Bank eviction: retain chunk 0 + this many most recent chunks
        (default 3).
    move_bank_to_cpu : bool
        Offload bank entries to CPU (default true).
    cfg_branch : str
        ``"first"`` (Wan) or ``"last"``.
    diagnostic_dir : str
        Diagnose dump directory
        (default ``outputs/memalign_diagnostics``).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._mode = str(config.get("mode", "diagnose")).lower()
        self._probe_blocks = sorted(set(
            int(b) for b in config.get("probe_blocks", [2, 4])
        ))
        self.probe_heads = int(config.get("probe_heads", 8))
        self.spatial_pool = int(config.get("spatial_pool", 4))
        self._bank_every_n = max(1, int(
            config.get("bank_capture_every_n", 4)))
        self._bank_range = config.get("bank_step_range", [0.0, 0.55])
        self._lr = float(config.get("guidance_lr", 0.05))
        self._inner_steps = int(config.get("inner_steps", 1))
        self._every_n = max(1, int(config.get("every_n_steps", 2)))
        self._active_range = config.get("active_step_range", [0.0, 0.5])
        self._topk = int(config.get("topk", 8))
        self._tau = float(config.get("tau", 0.07))
        self._s0 = float(config.get("gate_s0", 0.55))
        self._beta = float(config.get("gate_beta", 0.03))
        self._age_ramp = float(config.get("gate_s0_age_ramp", 0.02))
        self._mutual = bool(config.get("mutual_match", True))
        self._motion_frac = float(config.get("motion_exclude_frac", 0.25))
        self._keep_last = int(config.get("keep_last_chunks", 3))
        self._cfg_branch = str(config.get("cfg_branch", "first"))
        self._diag_dir = config.get(
            "diagnostic_dir", "outputs/memalign_diagnostics",
        )

        # Persistent across chunks (like BachVid's cache):
        self._bank = MemoryBank(
            move_to_cpu=bool(config.get("move_bank_to_cpu", True)),
        )

        # Runtime state (reset per chunk in setup)
        self._active = False
        self._shared: Optional[Dict[str, Any]] = None
        self.capture_state: Optional[str] = None
        self.spatial_tokens_per_frame: Optional[int] = None
        self.num_latent_frames: Optional[int] = None
        self.context_latent_frames: Optional[int] = None
        self._num_steps: int = 30
        self._chunk_idx: int = 0
        self._prehook_handles: List[Any] = []
        self._captured_call: Optional[Tuple[tuple, dict]] = None
        # Which transformer module produced _captured_call — probe and
        # clean re-forwards must replay through the SAME module on
        # two-stage pipelines (transformer vs transformer_2).
        self._captured_module: Optional[Any] = None
        self._main_calls_this_step: int = 0
        self._in_probe: bool = False
        self._in_clean: bool = False
        self._probe_buffer: Dict[int, torch.Tensor] = {}
        self._bank_staging: Dict[int, torch.Tensor] = {}
        self._clean_staging: Dict[int, torch.Tensor] = {}
        self._diag_probe: Dict[int, torch.Tensor] = {}
        self._static_mask: Optional[torch.Tensor] = None
        self._diag_records: List[Dict[str, Any]] = []
        self._disabled_this_chunk: bool = False
        # D1/F2c activity record — what actually happened this chunk.
        # Read back through stats(); the plugin must never be judged
        # "active" by the absence of a warning again.
        self._probe_phase: str = "idle"
        self._update_attempts: int = 0
        self._updates_applied: int = 0
        self._update_oom: int = 0
        self._update_noop: int = 0
        self._params_frozen_n: int = 0
        self._vace_kept: int = 0
        # Live gate telemetry for the current guided step (F4a).
        self._gate_tel: List[Dict[str, Any]] = []
        self._gate_log: List[Dict[str, Any]] = []
        self._chunk_stats: List[Dict[str, Any]] = []
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "memalign"

    def warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)
        else:
            logger.debug(message)

    def is_cond_branch(self) -> bool:
        if self._cfg_branch == "last":
            return self._main_calls_this_step >= 2
        return self._main_calls_this_step == 1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        self._num_steps = num_inference_steps
        # Close the record for the chunk that just ended BEFORE
        # _chunk_idx moves on, then start the new one clean.  The
        # stack is persistent across segments, so chunk 0 also has
        # to drop the previous segment's records.
        self._flush_chunk_stats()
        if chunk_idx == 0:
            self._chunk_stats = []
            # Gate telemetry is per-segment too; without this it
            # would accumulate across all 519 segments of a run.
            self._gate_log = []
        self._chunk_idx = chunk_idx
        self._active = False
        self._disabled_this_chunk = False
        self._probe_phase = "idle"
        self._update_attempts = 0
        self._updates_applied = 0
        self._update_oom = 0
        self._update_noop = 0
        self._shared = kwargs.get("shared")
        self.capture_state = None
        self._captured_call = None
        self._captured_module = None
        self._main_calls_this_step = 0
        self._probe_buffer = {}
        self._bank_staging = {}
        self._clean_staging = {}
        self._diag_probe = {}
        self._static_mask = None
        self._diag_records = []
        self._warned = set()

        self.spatial_tokens_per_frame = kwargs.get(
            "spatial_tokens_per_frame")
        self.num_latent_frames = kwargs.get("num_latent_frames")
        self.context_latent_frames = kwargs.get("context_latent_frames")

        if self._mode not in ("diagnose", "guide"):
            self.warn_once(
                f"MemAlign: unknown mode {self._mode!r} — plugin inactive."
            )
            return
        if not self.spatial_tokens_per_frame or not self.num_latent_frames:
            self.warn_once(
                "MemAlign: token geometry unavailable — plugin inactive."
            )
            return
        if self.context_latent_frames is None:
            self.warn_once(
                "MemAlign: caller did not supply context_latent_frames — "
                "cannot isolate the generated region; plugin inactive."
            )
            return
        transformers = list(iter_pipe_transformers(pipe))
        if not transformers:
            self.warn_once(
                "MemAlign: transformer block list not found — plugin "
                "inactive."
            )
            return
        # Validate probe blocks against the shallowest transformer so
        # the truncated re-forwards' exit block exists on whichever runs.
        block_counts = []
        for _, transformer in transformers:
            blocks = getattr(transformer, "blocks", None) or getattr(
                transformer, "transformer_blocks", None,
            )
            if blocks is None or len(blocks) < 1:
                self.warn_once(
                    "MemAlign: transformer block list not found — plugin "
                    "inactive."
                )
                return
            block_counts.append(len(blocks))
        min_blocks = min(block_counts)
        self._probe_blocks = [b for b in self._probe_blocks
                              if 0 <= b < min_blocks]
        if not self._probe_blocks:
            self.warn_once(
                "MemAlign: no valid probe blocks — plugin inactive."
            )
            return

        if chunk_idx == 0:
            # Fresh segment: reset the bank (BachVid convention).
            self._bank.entries.clear()
            self._bank.frames.clear()
            self._bank.latents.clear()
        else:
            self._bank.evict(keep_first=True, keep_last=self._keep_last,
                             current_chunk=chunk_idx)

        for _, transformer in transformers:
            try:
                self._prehook_handles.append(
                    transformer.register_forward_pre_hook(
                        self._forward_pre_hook, with_kwargs=True,
                    )
                )
            except TypeError:
                self.warn_once(
                    "MemAlign: torch build lacks with_kwargs forward "
                    "pre-hooks — plugin inactive."
                )
                self._remove_prehooks()
                return

        self._active = True
        # Arm capture for step 0 if it lies on the bank grid.
        self.capture_state = (
            "bank" if self._on_bank_grid(0) else
            ("diagnose" if self._diagnose_step(0) else None)
        )
        logger.info(
            "MemAlign: setup ok (mode=%s, chunk=%d, probe_blocks=%s, "
            "bank chunks=%s, gen latent frames %s..%s)",
            self._mode, chunk_idx, self._probe_blocks,
            self._bank.chunks(), self.context_latent_frames,
            self.num_latent_frames,
        )

    def _remove_prehooks(self) -> None:
        for handle in self._prehook_handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._prehook_handles = []

    def teardown(self, pipe: Any) -> None:
        self._remove_prehooks()
        if self._mode == "diagnose" and self._diag_records:
            try:
                self._flush_diagnostics()
            except Exception as e:  # noqa: BLE001
                logger.warning("MemAlign: diagnostic flush failed: %s", e)
        # The bank itself persists across chunks — do not clear it.
        self._captured_call = None
        self._captured_module = None
        self._probe_buffer = {}
        self._bank_staging = {}
        self._clean_staging = {}
        self._diag_probe = {}
        self._diag_records = []
        self.capture_state = None
        self._active = False

    # ------------------------------------------------------------------
    # Attention wrapping — shallow self-attention (attn1) only
    # ------------------------------------------------------------------

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        if not is_temporal_self_attention(processor_key):
            return None
        if block_idx not in self._probe_blocks:
            return None
        return MemAlignKeyProcessor(original_processor, self, block_idx)

    # ------------------------------------------------------------------
    # Forward-call capture (cond-branch gating + replay kwargs)
    # ------------------------------------------------------------------

    def _forward_pre_hook(self, module, args, kwargs):
        if self._in_probe or self._in_clean or not self._active:
            return None
        self._main_calls_this_step += 1
        take_first = self._cfg_branch != "last"
        if take_first:
            if self._main_calls_this_step == 1:
                self._captured_call = (args, dict(kwargs))
                self._captured_module = module
        else:
            self._captured_call = (args, dict(kwargs))
            self._captured_module = module
        return None

    # ------------------------------------------------------------------
    # Step scheduling
    # ------------------------------------------------------------------

    def _in_active_range(self, step_index: int) -> bool:
        frac = step_index / max(self._num_steps, 1)
        return self._active_range[0] <= frac <= self._active_range[1]

    def _on_bank_grid(self, step_index: int) -> bool:
        frac = step_index / max(self._num_steps, 1)
        return (
            step_index % self._bank_every_n == 0
            and self._bank_range[0] <= frac <= self._bank_range[1]
        )

    def _diagnose_step(self, step_index: int) -> bool:
        return (
            self._mode == "diagnose"
            and self._chunk_idx > 0
            and self._in_active_range(step_index)
            and step_index % self._every_n == 0
        )

    def _nearest_bank_step(self, step_index: int) -> int:
        grid = [s for s in range(self._num_steps)
                if self._on_bank_grid(s)]
        if not grid:
            return 0
        return min(grid, key=lambda s: abs(s - step_index))

    # ------------------------------------------------------------------
    # Step callback
    # ------------------------------------------------------------------

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self._active:
            return callback_kwargs
        try:
            # 1. Commit bank features captured during this step's forward.
            n_frames = self._bank_region_frames()
            for block, feats in self._bank_staging.items():
                self._bank.put(self._chunk_idx, block, step_index,
                               feats, n_frames)
            self._bank_staging = {}

            # 2. Diagnose-mode similarity recording.
            if self._diag_probe and "latents" in callback_kwargs:
                self._record_diagnostics(step_index, callback_kwargs)
            self._diag_probe = {}

            # 3. Guided update (chunks 1+ only — chunk 0 has no memory).
            if (
                self._mode == "guide"
                and self._chunk_idx > 0
                and not self._disabled_this_chunk
                and self._in_active_range(step_index)
                and step_index % self._every_n == 0
                and self._captured_call is not None
                and "latents" in callback_kwargs
                and self._bank.entries
            ):
                self._update_static_mask(callback_kwargs["latents"])
                self._guided_update(pipe, step_index, callback_kwargs)

            # 4. Final step: clean re-encode + pooled-latent snapshot.
            if step_index >= self._num_steps - 1:
                self._final_step_capture(pipe, callback_kwargs)

            # 5. Arm capture for the NEXT step.
            nxt = step_index + 1
            if self._on_bank_grid(nxt):
                self.capture_state = "bank"
            elif self._diagnose_step(nxt):
                self.capture_state = "diagnose"
            else:
                self.capture_state = None
        except torch.cuda.OutOfMemoryError as e:
            # D1: the allocation that failed, the phase it failed in
            # and the per-device peaks are the whole diagnosis — the
            # old handler threw all three away and left a message
            # that was invisible at the default log level.
            self._disabled_this_chunk = True
            self._probe_buffer = {}
            self._update_oom += 1
            detail = " ".join(str(e).split())[:400]
            peaks = self._device_peaks()
            phase = self._probe_phase
            self._probe_phase = "idle"
            torch.cuda.empty_cache()
            logger.warning(
                "MemAlign: OOM in guided update — chunk %d, step %d, "
                "phase %s, probe_blocks %s, params_frozen %d. "
                "Guidance disabled for the rest of this chunk. "
                "torch: %s | peaks: %s",
                self._chunk_idx, step_index, phase, self._probe_blocks,
                self._params_frozen_n, detail, peaks,
            )
            if STRICT:
                raise
        except Exception as e:  # noqa: BLE001 — must never crash gen
            # F2d: keep the traceback; a one-line warning was how
            # this plugin stayed broken without anyone noticing.
            self._probe_phase = "idle"
            logger.debug(
                "MemAlign: step update failed (chunk %s, step %s)",
                self._chunk_idx, step_index, exc_info=True,
            )
            self.warn_once(f"MemAlign: step update failed: {e} — "
                           f"step skipped.")
            if STRICT:
                raise
        finally:
            self._main_calls_this_step = 0
        return callback_kwargs

    def _bank_region_frames(self) -> int:
        n_lat = int(self.num_latent_frames or 0)
        ctx = int(self.context_latent_frames or 0)
        return n_lat if self._chunk_idx == 0 else max(n_lat - ctx, 0)

    # ------------------------------------------------------------------
    # Motion mask (frozen-motion firewall)
    # ------------------------------------------------------------------

    def _update_static_mask(self, latents: torch.Tensor) -> None:
        """Per generated pooled token: True = static enough to anchor."""
        if latents.dim() != 5:
            self._static_mask = None
            return
        with torch.no_grad():
            T = latents.shape[2]
            offset = max(T - int(self.num_latent_frames), 0)
            g0 = offset + int(self.context_latent_frames or 0)
            if g0 < 1 or g0 >= T:
                self._static_mask = None
                return
            z = latents[0].float()                       # (C, T, H, W)
            # Temporal difference of each generated frame vs predecessor.
            diff = (z[:, g0:] - z[:, g0 - 1:-1]).abs().mean(dim=0)
            # Pool the (H, W) latent grid onto the pooled-token grid:
            # patch (2, 2) x flat spatial pool P along width.
            P = max(1, int(self.spatial_pool))
            pooled = F.avg_pool2d(
                diff.unsqueeze(1), kernel_size=(2, 2 * P),
            ).squeeze(1)                                 # (Tg, h', w')
            motion = pooled.reshape(-1)                  # (Tg * pooled,)
            if motion.numel() < 4:
                self._static_mask = None
                return
            thresh = torch.quantile(
                motion, 1.0 - self._motion_frac,
            )
            self._static_mask = motion < thresh
            self._motion_scores = motion

    # ------------------------------------------------------------------
    # Retrieval-gated loss
    # ------------------------------------------------------------------

    def _retrieve(
        self, K_p: torch.Tensor, bank: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detached chunked top-k retrieval.

        Returns ``(topk_val (T, k), topk_idx (T, k), colmax (M,))``.
        """
        k = min(self._topk, bank.shape[0])
        vals, idxs = [], []
        colmax = torch.full((bank.shape[0],), -1.0, device=bank.device)
        with torch.no_grad():
            for lo in range(0, K_p.shape[0], 1024):
                S = K_p[lo:lo + 1024] @ bank.T          # (rows, M)
                v, i = S.topk(k, dim=-1)
                vals.append(v)
                idxs.append(i)
                colmax = torch.maximum(colmax, S.max(dim=0).values)
        return torch.cat(vals), torch.cat(idxs), colmax

    def _memory_loss(self, step_index: int) -> Optional[torch.Tensor]:
        if not self._probe_buffer:
            return None
        device = next(iter(self._probe_buffer.values())).device
        bank_step = self._nearest_bank_step(step_index + 1)
        losses = []
        for block, K_raw in self._probe_buffer.items():
            sliced = self._bank.slice(block, bank_step, device,
                                      self._chunk_idx)
            if sliced is None:
                continue
            bank, ages, _meta = sliced
            bank_n = F.normalize(bank, dim=-1)           # detached
            K_p = F.normalize(K_raw.float(), dim=-1)     # grad-bearing

            topk_val, topk_idx, colmax = self._retrieve(
                K_p.detach(), bank_n,
            )
            s_max = topk_val[:, 0]
            top1 = topk_idx[:, 0]

            # Gate (all detached): similarity threshold + age ramp
            # + mutual NN + motion mask.
            s0_eff = self._s0 + self._age_ramp * ages[top1]
            gate = torch.sigmoid((s_max - s0_eff) / self._beta)
            mutual_ok = None
            static_ok = None
            if self._mutual:
                mutual_ok = (
                    s_max >= colmax[top1] - 1e-4
                ).float()
                gate = gate * mutual_ok
            if self._static_mask is not None \
                    and self._static_mask.shape[0] == gate.shape[0]:
                static_ok = self._static_mask.to(gate.dtype)
                gate = gate * static_ok
            gate = gate.detach()

            # F4a: record what the gate ACTUALLY passes.  All of
            # this is detached and O(T); none of it touches the
            # graph or the returned loss.
            with torch.no_grad():
                n_tok = int(gate.numel())
                raw = torch.sigmoid((s_max - s0_eff) / self._beta)
                tel = {
                    "block": int(block),
                    "tokens": n_tok,
                    "gate_sum": float(gate.sum()),
                    "gate_mean": float(gate.mean()),
                    "gate_frac_gt_half": float(
                        (gate > 0.5).float().mean()),
                    "sigmoid_mean": float(raw.mean()),
                    "smax_mean": float(s_max.mean()),
                    "smax_p90": float(torch.quantile(
                        s_max.float(), 0.9)) if n_tok else 0.0,
                    "s0_eff_mean": float(s0_eff.mean()),
                    "elig_mutual": float(
                        (mutual_ok > 0).float().mean())
                    if mutual_ok is not None else None,
                    "elig_static": float(
                        (static_ok > 0).float().mean())
                    if static_ok is not None else None,
                }
                self._gate_tel.append(tel)

            if float(gate.sum()) < 1e-6:
                tel["skipped"] = True
                continue

            w = torch.softmax(topk_val / self._tau, dim=-1).detach()
            rows = bank_n[topk_idx]                      # (T, k, d)
            cos = (K_p.unsqueeze(1) * rows).sum(dim=-1)  # (T, k) grad
            per_token = (w * (1.0 - cos)).sum(dim=-1)    # (T,)
            losses.append(
                (gate * per_token).sum() / (gate.sum() + 1e-8)
            )
        if not losses:
            return None
        return torch.stack(losses).mean()

    # ------------------------------------------------------------------
    # Guided update — IntentAlign's truncated re-forward skeleton
    # ------------------------------------------------------------------

    def _next_timestep_like(self, pipe, step_index: int, ref):
        scheduler = getattr(pipe, "scheduler", None)
        timesteps = getattr(scheduler, "timesteps", None)
        if timesteps is None or step_index + 1 >= len(timesteps):
            return None
        t_next = timesteps[step_index + 1]
        return (ref * 0 + t_next.to(ref.device, ref.dtype))

    def _gen_region_mask(self, latents: torch.Tensor) -> torch.Tensor:
        T = latents.shape[2]
        offset_frames = max(T - int(self.num_latent_frames), 0)
        g0 = offset_frames + int(self.context_latent_frames or 0)
        mask = torch.zeros(T, dtype=torch.bool, device=latents.device)
        if g0 < T:
            mask[g0:] = True
        return mask

    def _set_probe_flag(self, value: bool) -> None:
        if self._shared is not None:
            self._shared["probe_active"] = value

    # ------------------------------------------------------------------
    # Probe instrumentation and exact-graph helpers
    # ------------------------------------------------------------------

    @staticmethod
    @contextlib.contextmanager
    def _params_frozen(module: Any):
        """Freeze every parameter of ``module`` for the probe (fix F1a).

        The memory loss is a function of the latents alone — the probe
        only ever asks for ``d loss / d z``.  Autograd cannot know that
        while ``requires_grad`` is True, so for every Linear it saves
        the layer input needed for a ``grad_weight`` that is never
        computed.  Freezing removes those saved tensors and leaves
        ``g_z`` bit-identical: it is an exact optimization, not an
        approximation.  The diffusers loader only calls ``.eval()``
        (``modeling_utils.py``), so parameters arrive here trainable.
        """
        touched = [p for p in module.parameters() if p.requires_grad]
        for p in touched:
            p.requires_grad_(False)
        try:
            yield len(touched)
        finally:
            for p in touched:
                p.requires_grad_(True)

    @staticmethod
    @contextlib.contextmanager
    def _vace_prefix(module: Any, exit_block: int):
        """Keep only the VACE blocks the probe can consume (F1b).

        The hint list is built by running every ``vace_block``, then
        reversed and popped once per main layer in
        ``config.vace_layers``.  A probe exiting at main block
        ``exit_block`` pops exactly one hint per ``vace_layers`` entry
        ``<= exit_block``, so only that many leading blocks matter.
        They are chained through ``control_hidden_states``, so the
        leading prefix is self-contained and the narrowing is exact.

        Yields the number of blocks kept, or ``None`` when the model
        does not have the structure this assumes -- in which case
        nothing is touched and the probe runs as before.
        """
        blocks = getattr(module, "vace_blocks", None)
        cfg = getattr(module, "config", None)
        layers = list(getattr(cfg, "vace_layers", None) or [])
        if blocks is None or not layers or len(blocks) != len(layers):
            # Unrecognised structure: do not guess.
            yield None
            return

        keep = sum(1 for lay in layers if lay <= exit_block)
        if keep < 1 or keep >= len(blocks):
            yield None
            return

        original = blocks
        try:
            module.vace_blocks = torch.nn.ModuleList(
                [original[i] for i in range(keep)])
            yield keep
        finally:
            module.vace_blocks = original

    @staticmethod
    def _device_peaks() -> str:
        """Per-device allocated/peak/reserved GiB, for D1 logging."""
        if not torch.cuda.is_available():
            return "cpu"
        out = []
        for d in range(torch.cuda.device_count()):
            out.append(
                "cuda:%d alloc=%.2f peak=%.2f resv=%.2f" % (
                    d,
                    torch.cuda.memory_allocated(d) / 2 ** 30,
                    torch.cuda.max_memory_allocated(d) / 2 ** 30,
                    torch.cuda.max_memory_reserved(d) / 2 ** 30,
                )
            )
        return "; ".join(out)

    def _flush_chunk_stats(self) -> None:
        """Close the record for the chunk that just finished."""
        if self._update_attempts or self._updates_applied:
            self._chunk_stats.append({
                "chunk": int(self._chunk_idx),
                "mode": self._mode,
                "probe_blocks": list(self._probe_blocks),
                "attempts": int(self._update_attempts),
                "applied": int(self._updates_applied),
                "oom": int(self._update_oom),
                "noop": int(self._update_noop),
                "params_frozen": int(self._params_frozen_n),
                "vace_blocks_run": int(self._vace_kept),
            })

    def stats(self) -> Dict[str, Any]:
        """Activity record for the driver's sidecar (F2a/F2b).

        ``PluginStack.teardown`` discards plugin return values, so the
        record has to be pulled explicitly rather than returned.
        """
        self._flush_chunk_stats()
        self._update_attempts = 0
        self._updates_applied = 0
        self._update_oom = 0
        self._update_noop = 0
        chunks = list(self._chunk_stats)
        guided = [c for c in chunks if c["chunk"] > 0]
        return {
            "plugin": "memalign",
            "mode": self._mode,
            "probe_blocks": list(self._probe_blocks),
            "chunks": chunks,
            "guide_capable_chunks": len(guided),
            "chunks_with_update": sum(
                1 for c in guided if c["applied"] > 0),
            "updates_applied": sum(c["applied"] for c in chunks),
            "update_attempts": sum(c["attempts"] for c in chunks),
            "update_oom": sum(c["oom"] for c in chunks),
            "gate": self._gate_summary(),
        }

    def _gate_summary(self) -> Dict[str, Any]:
        """Aggregate the live gate telemetry for the sidecar."""
        if not self._gate_log:
            return {}
        tels = [t for r in self._gate_log for t in r["gate"]]
        if not tels:
            return {"updates": len(self._gate_log)}

        def avg(key):
            vals = [t[key] for t in tels if t.get(key) is not None]
            return round(sum(vals) / len(vals), 6) if vals else None

        return {
            "updates": len(self._gate_log),
            "gate_frac_gt_half": avg("gate_frac_gt_half"),
            "gate_mean": avg("gate_mean"),
            "smax_mean": avg("smax_mean"),
            "s0_eff_mean": avg("s0_eff_mean"),
            "elig_mutual": avg("elig_mutual"),
            "elig_static": avg("elig_static"),
            "blocks_skipped_empty_gate": sum(
                1 for t in tels if t.get("skipped")),
            "delta_rms_mean": round(sum(
                r["delta_rms"] for r in self._gate_log)
                / len(self._gate_log), 8),
            "loss_first": round(self._gate_log[0]["loss"], 6),
            "loss_last": round(self._gate_log[-1]["loss"], 6),
        }

    def _guided_update(
        self,
        pipe: Any,
        step_index: int,
        callback_kwargs: Dict[str, Any],
    ) -> None:
        # Replay through the transformer that produced the captured call
        # (on two-stage pipelines this may be transformer_2).
        transformer = self._captured_module
        if transformer is None:
            transformer = pipe.transformer
        blocks = getattr(transformer, "blocks", None) or getattr(
            transformer, "transformer_blocks",
        )
        latents = callback_kwargs["latents"]
        args, kw = self._captured_call
        exit_block = max(self._probe_blocks)
        self._update_attempts += 1

        # F1a: the probe only ever asks for d(loss)/dz, so freezing
        # the parameters for its duration is exact and drops every
        # linear input saved for a grad_weight that is never taken.
        with self._vace_prefix(transformer, exit_block) as n_vace, \
                self._params_frozen(transformer) as n_frozen, \
                torch.inference_mode(False), torch.enable_grad():
            if n_vace is not None and n_vace != self._vace_kept:
                self._vace_kept = n_vace
                logger.debug(
                    "MemAlign: probe runs %d VACE block(s) for exit "
                    "block %d.", n_vace, exit_block,
                )
            elif n_vace is None:
                self.warn_once(
                    "MemAlign: unrecognised VACE structure — probe "
                    "runs the full control path (expect high VRAM)."
                )
            if n_frozen and n_frozen != self._params_frozen_n:
                self._params_frozen_n = n_frozen
                logger.debug(
                    "MemAlign: froze %d trainable parameter tensors "
                    "for the probe.", n_frozen,
                )
            replay_kw = {}
            for k, v in kw.items():
                replay_kw[k] = v.clone() if torch.is_tensor(v) else v
            replay_args = tuple(
                a.clone() if torch.is_tensor(a) else a for a in args
            )
            ref_hidden = replay_kw.get("hidden_states")
            if ref_hidden is None and replay_args:
                ref_hidden = replay_args[0]
            if ref_hidden is None:
                self.warn_once(
                    "MemAlign: captured transformer call has no "
                    "hidden_states — cannot guide."
                )
                return
            if ref_hidden.shape[0] != latents.shape[0]:
                self.warn_once(
                    "MemAlign: batched-CFG transformer input detected — "
                    "guidance requires sequential CFG branches; skipping."
                )
                return
            if ref_hidden.shape != latents.shape:
                self.warn_once(
                    f"MemAlign: latent shape {tuple(latents.shape)} != "
                    f"transformer input {tuple(ref_hidden.shape)} — "
                    f"cannot substitute latents; skipping."
                )
                return

            ref_t = replay_kw.get("timestep")
            if torch.is_tensor(ref_t):
                t_next = self._next_timestep_like(pipe, step_index, ref_t)
                if t_next is not None:
                    replay_kw["timestep"] = t_next

            gen_mask = self._gen_region_mask(latents)
            if not bool(gen_mask.any()):
                return

            z = latents.detach().clone().to(ref_hidden.dtype)
            for _ in range(max(1, self._inner_steps)):
                z_work = z.clone().requires_grad_(True)
                if "hidden_states" in replay_kw:
                    replay_kw["hidden_states"] = z_work
                else:
                    replay_args = (z_work,) + tuple(replay_args[1:])

                self._probe_buffer = {}
                self._in_probe = True
                self.capture_state = "probe"
                self._set_probe_flag(True)

                def _exit_hook(_m, _i, _o):
                    raise _EarlyExit()

                exit_handle = blocks[exit_block] \
                    .register_forward_hook(_exit_hook)
                self._probe_phase = "replay_forward"
                try:
                    try:
                        transformer(*replay_args, **replay_kw)
                    except _EarlyExit:
                        pass
                finally:
                    exit_handle.remove()
                    self._in_probe = False
                    self.capture_state = None
                    self._set_probe_flag(False)

                self._probe_phase = "loss"
                self._gate_tel = []
                loss = self._memory_loss(step_index)
                self._probe_buffer = {}
                if loss is None or not loss.requires_grad:
                    self._update_noop += 1
                    self._probe_phase = "idle"
                    logger.debug(
                        "MemAlign step %d: no gated matches — "
                        "no update.", step_index,
                    )
                    return

                self._probe_phase = "backward"
                g_z = torch.autograd.grad(loss, [z_work],
                                          allow_unused=True)[0]
                if g_z is None:
                    self._update_noop += 1
                    self._probe_phase = "idle"
                    return
                self._probe_phase = "apply"
                g = g_z.float()
                rms = g.pow(2).mean().sqrt() + 1e-8
                step = (self._lr * g / rms).to(z.dtype)
                step = step * gen_mask.view(1, 1, -1, 1, 1).to(z.dtype)
                z = (z - step).detach()

                # F4a: the two numbers that say whether the update
                # did anything measurable to the latents.
                with torch.no_grad():
                    rec = {
                        "chunk": int(self._chunk_idx),
                        "step": int(step_index),
                        "loss": float(loss.detach()),
                        "grad_rms": float(rms),
                        "delta_rms": float(
                            step.float().pow(2).mean().sqrt()),
                        "delta_max": float(step.float().abs().max()),
                        "gate": list(self._gate_tel),
                    }
                    self._gate_log.append(rec)
                    logger.debug(
                        "MemAlign gate chunk %d step %d: loss=%.5f "
                        "grad_rms=%.3e delta_rms=%.3e %s",
                        self._chunk_idx, step_index, rec["loss"],
                        rec["grad_rms"], rec["delta_rms"],
                        "; ".join(
                            "b%d gate_sum=%.1f/%d frac>0.5=%.3f "
                            "smax=%.3f" % (
                                t["block"], t["gate_sum"], t["tokens"],
                                t["gate_frac_gt_half"], t["smax_mean"])
                            for t in self._gate_tel),
                    )

            # E6: z carries ref_hidden.dtype (bf16), so writing it
            # back wholesale re-quantizes the CONTEXT frames even
            # though gen_mask zeroed their update.  Keep every
            # non-generated position bit-identical to the input.
            with torch.no_grad():
                z_out = z.to(latents.dtype)
                keep = gen_mask.view(1, 1, -1, 1, 1)
                callback_kwargs["latents"] = torch.where(
                    keep, z_out, latents)
            self._updates_applied += 1
            self._probe_phase = "idle"
            logger.debug(
                "MemAlign step %d: applied guided update "
                "(chunk %d, exit block %d, probe_blocks %s, "
                "frozen %d).", step_index, self._chunk_idx,
                exit_block, self._probe_blocks, self._params_frozen_n,
            )

    # ------------------------------------------------------------------
    # Final-step capture: clean bank re-encode + pooled latent snapshot
    # ------------------------------------------------------------------

    def _final_step_capture(
        self, pipe: Any, callback_kwargs: Dict[str, Any],
    ) -> None:
        latents = callback_kwargs.get("latents")
        if latents is None or latents.dim() != 5:
            return

        # Pooled raw-latent snapshot for offline correspondence checks.
        with torch.no_grad():
            T = latents.shape[2]
            offset = max(T - int(self.num_latent_frames), 0)
            lo_f = offset if self._chunk_idx == 0 else \
                offset + int(self.context_latent_frames or 0)
            z = latents[0, :, lo_f:].float()             # (C, Tf, H, W)
            P = max(1, int(self.spatial_pool))
            pooled = F.avg_pool2d(z, kernel_size=(2, 2 * P))
            C, Tf = pooled.shape[0], pooled.shape[1]
            snap = pooled.permute(1, 2, 3, 0).reshape(Tf, -1, C)
            self._bank.latents[self._chunk_idx] = (
                snap.reshape(-1, C).to(torch.float16).cpu()
            )

        # Clean re-encode of the final latents through the probe blocks
        # (best-case timestep-consistent bank features for diagnostics).
        if self._mode != "diagnose" or self._captured_call is None:
            return
        # Re-encode through the transformer the captured call ran on.
        transformer = self._captured_module
        if transformer is None:
            transformer = getattr(pipe, "transformer", None)
        blocks = getattr(transformer, "blocks", None) or getattr(
            transformer, "transformer_blocks", None,
        )
        if blocks is None:
            return
        args, kw = self._captured_call
        # The scheduler hands back ``latents`` in float32; the real forward
        # runs the transformer in its own (bf16) compute dtype — the pipeline
        # casts before calling it. Reproduce that cast: feeding raw float32
        # latents into the bf16 patch-embedding conv raises "Input type
        # (float) and bias type (BFloat16) should be the same", so the clean
        # re-encode is silently caught-and-skipped and no "clean" bank
        # features are captured. Match the dtype the captured real call used.
        ref_hidden = kw.get("hidden_states")
        if ref_hidden is None and args:
            ref_hidden = args[0]
        target_dtype = (
            ref_hidden.dtype if torch.is_tensor(ref_hidden)
            else latents.dtype
        )
        lat_in = latents.to(target_dtype)
        replay_kw = {k: v for k, v in kw.items()}
        if "hidden_states" in replay_kw:
            replay_kw["hidden_states"] = lat_in
            replay_args = args
        else:
            replay_args = (lat_in,) + tuple(args[1:])

        self._clean_staging = {}
        self._in_clean = True
        self._set_probe_flag(True)

        def _exit_hook(_m, _i, _o):
            raise _EarlyExit()

        exit_handle = blocks[max(self._probe_blocks)] \
            .register_forward_hook(_exit_hook)
        try:
            with torch.no_grad():
                try:
                    transformer(*replay_args, **replay_kw)
                except _EarlyExit:
                    pass
        finally:
            exit_handle.remove()
            self._in_clean = False
            self._set_probe_flag(False)

        n_frames = self._bank_region_frames()
        for block, feats in self._clean_staging.items():
            self._bank.put(self._chunk_idx, block, "clean",
                           feats, n_frames)
        self._clean_staging = {}

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _record_diagnostics(
        self, step_index: int, callback_kwargs: Dict[str, Any],
    ) -> None:
        self._update_static_mask(callback_kwargs["latents"])
        for block, K_raw in self._diag_probe.items():
            sliced = self._bank.slice(
                block, self._nearest_bank_step(step_index),
                K_raw.device, self._chunk_idx,
            )
            if sliced is None:
                continue
            bank, ages, meta = sliced
            bank_n = F.normalize(bank, dim=-1)
            K_p = F.normalize(K_raw.float(), dim=-1)
            topk_val, topk_idx, colmax = self._retrieve(K_p, bank_n)
            top1 = topk_idx[:, 0]
            rec = {
                "step": step_index,
                "block": block,
                "top1_sim": topk_val[:, 0].to(torch.float16).cpu(),
                "topk_sim": topk_val.to(torch.float16).cpu(),
                "top1_meta": torch.cat([
                    meta[top1], ages[top1, None],
                ], dim=1).to(torch.float16).cpu(),
                "mutual": (
                    topk_val[:, 0] >= colmax[top1] - 1e-4
                ).cpu(),
            }
            if getattr(self, "_motion_scores", None) is not None:
                rec["motion"] = (
                    self._motion_scores.to(torch.float16).cpu()
                )
            self._diag_records.append(rec)

    def _flush_diagnostics(self) -> None:
        import numpy as np

        os.makedirs(self._diag_dir, exist_ok=True)
        stem = f"memalign_chunk{self._chunk_idx:03d}"

        arrays: Dict[str, Any] = {
            "steps": np.asarray([r["step"] for r in self._diag_records]),
            "blocks": np.asarray([r["block"] for r in self._diag_records]),
            "top1_sim": np.stack([
                r["top1_sim"].numpy() for r in self._diag_records
            ]),
            "topk_sim": np.stack([
                r["topk_sim"].numpy() for r in self._diag_records
            ]),
            "top1_meta": np.stack([
                r["top1_meta"].numpy() for r in self._diag_records
            ]),
            "mutual": np.stack([
                r["mutual"].numpy() for r in self._diag_records
            ]),
        }
        motion = [r["motion"].numpy() for r in self._diag_records
                  if "motion" in r]
        if motion:
            arrays["motion"] = np.stack(motion)
        # Pooled raw-latent snapshots of every retained chunk — the
        # offline script verifies a match by comparing the probe token's
        # latent patch against the MATCHED chunk's patch, so it needs
        # the earlier chunks' snapshots too.
        for chunk, lat in self._bank.latents.items():
            arrays[f"pooled_latents_chunk{chunk:03d}"] = lat.numpy()

        npz_path = os.path.join(self._diag_dir, f"{stem}.npz")
        np.savez_compressed(npz_path, **arrays)

        # Gate-pass fractions on an s0 grid — the calibration curve.
        s0_grid = [round(0.40 + 0.05 * i, 2) for i in range(8)]
        top1 = arrays["top1_sim"]
        gate_pass = {
            str(s0): float((top1 >= s0).mean()) for s0 in s0_grid
        }
        meta = {
            "chunk_idx": self._chunk_idx,
            "mode": self._mode,
            "probe_blocks": self._probe_blocks,
            "spatial_pool": self.spatial_pool,
            "probe_heads": self.probe_heads,
            "num_latent_frames": self.num_latent_frames,
            "context_latent_frames": self.context_latent_frames,
            "bank_chunks": self._bank.chunks(),
            "n_records": len(self._diag_records),
            "gate_pass_fraction_by_s0": gate_pass,
            "top1_meta_columns": ["chunk", "frame", "age"],
        }
        with open(
            os.path.join(self._diag_dir, f"{stem}.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(meta, f, indent=2)
        logger.info(
            "MemAlign: wrote %d diagnostic records → %s",
            len(self._diag_records), npz_path,
        )
