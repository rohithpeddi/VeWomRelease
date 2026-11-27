"""
MemAlign — Cosmos3 port (dual-stream + packed-forward replay).

Retrieval-gated cross-chunk memory via test-time optimization, adapted
to the Cosmos3 MoT decoder. What carries over from the Wan
implementation: the memory bank, the retrieval-gated loss (similarity
gate + age ramp + mutual-NN + motion firewall), the step scheduling,
and the diagnose/guide state machine. What must be overridden:

* **Key capture** — the attention contract is
  ``__call__(attn, und_seq, gen_seq, rotary_emb) -> (und_out, gen_out)``
  with rank-2 packed streams; keys are pooled from the GENERATION
  stream's video span and projected through the gen pathway's own key
  projection (located by name probing — Cosmos3PackedMoTAttention keeps
  separate per-pathway Q/K/V/O).
* **Block discovery** — decoder layers live under
  ``transformer.layers`` (64), not ``blocks``/``transformer_blocks``.
* **Probe replay** — the captured forward call carries the noisy video
  latents in ``vision_tokens`` (list of per-item pre-patchify tensors),
  not ``hidden_states``; the guided update swaps a grad-enabled copy of
  the callback latents into that slot. The swap requires an exact (or
  channels-last) shape match and skips loudly otherwise.
* **Clean re-encode** — the Wan hidden_states replay cannot work here;
  the diagnose-mode clean capture is disabled (pooled-latent snapshots
  are kept — they only need the callback latents).

VRAM WARNING: gradient probes re-forward ``max(probe_blocks)+1`` of 64
layers of a 64B model sharded across GPUs. The Wan 14B run needed
probe_blocks=[2] / probe_heads=4 to survive on A100-80; start there and
expect the built-in OOM self-disable to trigger if it does not fit.
Diagnose mode (the default) carries none of this risk.

Effectiveness counters (``bank_puts`` / ``guided_updates`` /
``diag_steps``) feed the CosmosPluginStack telemetry.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from models.vid_gen.plugins.memalign import MemAlignPlugin, _EarlyExit
from models.vid_gen.plugins.cosmos_plugins.arch import get_profile
from models.vid_gen.plugins.cosmos_plugins.dual_stream import (
    find_gen_key_projection,
    gen_video_span,
)

logger = logging.getLogger(__name__)


class CosmosMemAlignKeyProcessor:
    """Dual-stream passthrough + gen-stream key capture."""

    def __init__(self, original_processor, plugin: "CosmosMemAlignPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, und_seq, gen_seq, rotary_emb):
        try:
            self._maybe_capture(attn, gen_seq)
        except Exception as e:  # noqa: BLE001 — never break generation
            self._plugin.warn_once(
                f"MemAlign[cosmos3]: key capture failed at layer "
                f"{self._block_idx}: {e}"
            )
        return self._original(attn, und_seq, gen_seq, rotary_emb)

    def _maybe_capture(self, attn, gen_seq) -> None:
        plugin = self._plugin
        if plugin._in_probe:
            if plugin.capture_state == "probe":
                feats = self._pooled_keys(attn, gen_seq, region="gen",
                                          grad=True)
                if feats is not None:
                    plugin._probe_buffer[self._block_idx] = feats
            return
        if plugin._in_clean:
            return  # clean re-encode disabled on cosmos (see module doc)
        if plugin.capture_state == "bank" and plugin.is_cond_branch():
            feats = self._pooled_keys(attn, gen_seq, region="bank",
                                      grad=False)
            if feats is not None:
                plugin._bank_staging[self._block_idx] = feats.detach()
        elif plugin.capture_state == "diagnose" \
                and plugin.is_cond_branch():
            feats = self._pooled_keys(attn, gen_seq, region="gen",
                                      grad=False)
            if feats is not None:
                plugin._diag_probe[self._block_idx] = feats.detach()

    def _pooled_keys(
        self, attn, gen_seq: torch.Tensor, region: str, grad: bool,
    ) -> Optional[torch.Tensor]:
        """Pool the region of the video span, project through the gen
        pathway's key path, select a head subset, flatten to (n, d)."""
        plugin = self._plugin
        spatial = plugin.spatial_tokens_per_frame
        n_lat = plugin.num_latent_frames
        span = gen_video_span(
            gen_seq, n_lat, spatial, plugin.warn_once, "MemAlign[cosmos3]",
        )
        if span is None:
            return None
        offset, _length = span

        ctx_lat = plugin.context_latent_frames or 0
        if region == "gen" or (region == "bank"
                               and plugin._chunk_idx > 0):
            lo = offset + ctx_lat * int(spatial)
        else:
            lo = offset
        hi = offset + int(n_lat) * int(spatial)
        if hi <= lo:
            return None

        hs = gen_seq[lo:hi].unsqueeze(0)  # (1, n, D)
        if not grad:
            hs = hs.detach()

        P = max(1, int(plugin.spatial_pool))
        if P > 1 and int(spatial) % P == 0:
            F_here = hs.shape[1] // int(spatial)
            D = hs.shape[-1]
            hs = hs.view(1, F_here, int(spatial) // P, P, D).mean(dim=3)
            hs = hs.reshape(1, F_here * (int(spatial) // P), D)

        to_k, norm_k = find_gen_key_projection(attn)
        if to_k is None:
            plugin.warn_once(
                "MemAlign[cosmos3]: could not locate the generation "
                "pathway's key projection on "
                f"{type(attn).__name__} — plugin inactive. Run the "
                "arch inspector to find the projection attribute names."
            )
            return None
        key = to_k(hs)

        # Cosmos3 uses grouped-query attention: add_k_proj outputs
        # num_key_value_heads x head_dim (Super: 8 x 128 = 1024), NOT
        # num_attention_heads x head_dim (64 x 128). Reshape by KV
        # heads, and apply norm_added_k AFTER the per-head reshape —
        # the official processor's order (RMSNorm over head_dim).
        width = key.shape[-1]
        head_dim = getattr(attn, "head_dim", None)
        kv_heads = getattr(attn, "num_key_value_heads", None)
        if not kv_heads and head_dim:
            kv_heads = max(1, width // int(head_dim))
        if not head_dim and kv_heads:
            head_dim = max(1, width // int(kv_heads))
        if not kv_heads or not head_dim \
                or int(kv_heads) * int(head_dim) != width:
            plugin.warn_once(
                f"MemAlign[cosmos3]: key width {width} does not factor "
                f"into kv_heads({kv_heads}) x head_dim({head_dim}) — "
                f"capture skipped."
            )
            return None
        kv_heads, head_dim = int(kv_heads), int(head_dim)

        n_tok = key.shape[1]
        k = key.view(1, n_tok, kv_heads, head_dim)
        if norm_k is not None:
            k = norm_k(k)
        n_probe = int(plugin.probe_heads or 0)
        if 0 < n_probe < kv_heads:
            head_idx = torch.linspace(
                0, kv_heads - 1, n_probe, device=k.device,
            ).round().long().unique()
            k = k.index_select(2, head_idx)
        return k.reshape(n_tok, -1)  # (n_tokens, d)


class CosmosMemAlignPlugin(MemAlignPlugin):
    """Retrieval-gated cross-chunk memory on the Cosmos3 MoT decoder."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bank_puts = 0
        self.guided_updates = 0
        self.diag_steps = 0
        self.probes_run = 0
        self.probe_features_captured = 0
        self.losses_evaluated = 0
        self.gate_rejections = 0

    # -- block discovery (layers, not blocks) ---------------------------

    @staticmethod
    def _layer_list(transformer: Any):
        layers = getattr(transformer, "layers", None)
        if layers is not None:
            return layers
        return getattr(transformer, "blocks", None) or getattr(
            transformer, "transformer_blocks", None,
        )

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        # Replicates the Wan setup with Cosmos layer discovery (single
        # transformer; ``layers`` attribute). Kept in the subclass so
        # the Wan file stays untouched.
        self._num_steps = num_inference_steps
        self._chunk_idx = chunk_idx
        self._active = False
        self._disabled_this_chunk = False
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
        self.bank_puts = 0
        self.guided_updates = 0
        self.diag_steps = 0
        self.probes_run = 0
        self.probe_features_captured = 0
        self.losses_evaluated = 0
        self.gate_rejections = 0

        self.spatial_tokens_per_frame = kwargs.get(
            "spatial_tokens_per_frame")
        self.num_latent_frames = kwargs.get("num_latent_frames")
        self.context_latent_frames = kwargs.get("context_latent_frames")

        if self._mode not in ("diagnose", "guide"):
            self.warn_once(
                f"MemAlign[cosmos3]: unknown mode {self._mode!r} — "
                f"plugin inactive."
            )
            return
        if not self.spatial_tokens_per_frame or not self.num_latent_frames:
            self.warn_once(
                "MemAlign[cosmos3]: token geometry unavailable — "
                "plugin inactive."
            )
            return
        if self.context_latent_frames is None:
            self.warn_once(
                "MemAlign[cosmos3]: caller did not supply "
                "context_latent_frames — plugin inactive."
            )
            return

        transformer = getattr(pipe, "transformer", None)
        layers = self._layer_list(transformer) \
            if transformer is not None else None
        if layers is None or len(layers) < 1:
            self.warn_once(
                "MemAlign[cosmos3]: transformer layer list not found — "
                "plugin inactive."
            )
            return
        self._probe_blocks = [b for b in self._probe_blocks
                              if 0 <= b < len(layers)]
        if not self._probe_blocks:
            self.warn_once(
                "MemAlign[cosmos3]: no valid probe blocks — plugin "
                "inactive."
            )
            return

        if chunk_idx == 0:
            self._bank.entries.clear()
            self._bank.frames.clear()
            self._bank.latents.clear()
        else:
            self._bank.evict(keep_first=True, keep_last=self._keep_last,
                             current_chunk=chunk_idx)

        try:
            self._prehook_handles.append(
                transformer.register_forward_pre_hook(
                    self._forward_pre_hook, with_kwargs=True,
                )
            )
        except TypeError:
            self.warn_once(
                "MemAlign[cosmos3]: torch build lacks with_kwargs "
                "forward pre-hooks — plugin inactive."
            )
            self._remove_prehooks()
            return

        self._active = True
        self.capture_state = (
            "bank" if self._on_bank_grid(0) else
            ("diagnose" if self._diagnose_step(0) else None)
        )
        logger.info(
            "MemAlign[cosmos3]: setup ok (mode=%s, chunk=%d, "
            "probe_blocks=%s, bank chunks=%s)",
            self._mode, chunk_idx, self._probe_blocks, self._bank.chunks(),
        )

    # -- attention wrapping ---------------------------------------------

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        if not get_profile().is_video_self_attention(processor_key):
            return None
        if block_idx not in self._probe_blocks:
            return None
        return CosmosMemAlignKeyProcessor(original_processor, self,
                                          block_idx)

    # -- telemetry -------------------------------------------------------

    def on_step_end(self, pipe, step_index, timestep, callback_kwargs):
        n_bank_before = len(self._bank.entries)
        n_diag_before = len(self._diag_records)
        result = super().on_step_end(
            pipe, step_index, timestep, callback_kwargs,
        )
        self.bank_puts += len(self._bank.entries) - n_bank_before
        self.diag_steps += len(self._diag_records) - n_diag_before
        return result

    def effectiveness(self) -> dict:
        """Per-MODE effective condition, not any-positive-counter:

        - diagnose: diag/bank capture happened.
        - guide, chunk 0: bank filled (guidance starts at chunk 1).
        - guide, chunk 1+: a guided update landed; probes that ran but
          were fully gate-rejected are a legitimate (flagged) outcome.
        """
        report = {
            "bank_puts": self.bank_puts,
            "guided_updates": self.guided_updates,
            "diag_steps": self.diag_steps,
            "probes_run": self.probes_run,
            "probe_features_captured": self.probe_features_captured,
            "losses_evaluated": self.losses_evaluated,
            "gate_rejections": self.gate_rejections,
            "bank_size": len(self._bank.entries),
        }
        if self._mode == "diagnose":
            report["effective"] = (
                self.bank_puts > 0 or self.diag_steps > 0
            )
            if report["effective"]:
                report["legit_skip"] = "diagnose mode is capture-only"
        elif self._chunk_idx == 0:
            report["effective"] = self.bank_puts > 0
            if report["effective"]:
                report["legit_skip"] = (
                    "chunk 0 fills the bank (guidance starts at chunk 1)"
                )
        else:  # guide, chunk 1+
            report["effective"] = self.guided_updates > 0
            if not report["effective"]:
                # Probes that ran but captured ZERO key features mean
                # capture is broken (projection/geometry) — NOT a gate
                # outcome; stay ineffective. Only real captured
                # features fully rejected by the gate/bank count as a
                # legitimate calibration outcome.
                if self.gate_rejections > 0 \
                        and self.probe_features_captured > 0:
                    report["effective"] = True
                    report["legit_skip"] = (
                        "features captured but the gate/bank rejected "
                        "all matches — calibrate gate_s0 from "
                        "diagnose-mode dumps"
                    )
        return report

    # -- probe replay (vision_tokens swap) -------------------------------

    def _find_vision_slot(
        self, kw: Dict[str, Any], latents: torch.Tensor,
    ) -> Optional[str]:
        """Locate the captured-forward kwarg holding the noisy video
        latents: a list of tensors whose first entry matches the
        callback latents' element count."""
        target = latents[0].numel() if latents.dim() >= 1 else 0
        for key in ("vision_tokens",):
            val = kw.get(key)
            if isinstance(val, (list, tuple)) and val \
                    and torch.is_tensor(val[0]) \
                    and val[0].numel() == target:
                return key
        # Fallback: any list-of-tensors kwarg with a matching entry.
        for key, val in kw.items():
            if isinstance(val, (list, tuple)) and val \
                    and torch.is_tensor(val[0]) \
                    and val[0].numel() == target:
                return key
        return None

    def _guided_update(
        self,
        pipe: Any,
        step_index: int,
        callback_kwargs: Dict[str, Any],
    ) -> None:
        transformer = self._captured_module
        if transformer is None:
            transformer = getattr(pipe, "transformer", None)
        layers = self._layer_list(transformer)
        if layers is None:
            self.warn_once(
                "MemAlign[cosmos3]: no layer list on the captured "
                "transformer — cannot guide."
            )
            return
        latents = callback_kwargs["latents"]
        if latents.dim() != 5:
            self.warn_once(
                f"MemAlign[cosmos3]: callback latents rank "
                f"{latents.dim()} (expected 5) — cannot map the "
                f"generated region; guidance skipped."
            )
            return
        args, kw = self._captured_call
        exit_block = max(self._probe_blocks)

        with torch.inference_mode(False), torch.enable_grad():
            replay_kw = {}
            for k, v in kw.items():
                if torch.is_tensor(v):
                    replay_kw[k] = v.clone()
                elif isinstance(v, (list, tuple)) and v \
                        and all(torch.is_tensor(t) for t in v):
                    replay_kw[k] = [t.clone() for t in v]
                else:
                    replay_kw[k] = v
            replay_args = tuple(
                a.clone() if torch.is_tensor(a) else a for a in args
            )

            slot = self._find_vision_slot(replay_kw, latents)
            if slot is None:
                self.warn_once(
                    "MemAlign[cosmos3]: captured forward call has no "
                    "vision_tokens entry matching the callback latents "
                    "— cannot substitute latents; guidance skipped."
                )
                return
            ref_vis = replay_kw[slot][0]

            # Shape mapping — rank-agnostic: the captured vision tensor
            # may keep a leading batch dim ([1, C, T, H, W]) or not
            # ([C, T, H, W]); compare against the batchless callback
            # latents after squeezing leading singleton dims, allowing
            # a channels-last permutation. The substitution below views
            # back to ref_vis's ORIGINAL shape either way.
            lat0 = latents[0]
            core = ref_vis
            while core.dim() > lat0.dim() and core.shape[0] == 1:
                core = core.squeeze(0)
            permute = None
            if core.shape == lat0.shape:
                permute = tuple(range(lat0.dim()))
            elif lat0.dim() == 4 and \
                    core.shape == lat0.permute(1, 2, 3, 0).shape:
                permute = (1, 2, 3, 0)
            if permute is None:
                self.warn_once(
                    f"MemAlign[cosmos3]: vision token shape "
                    f"{tuple(ref_vis.shape)} does not map onto callback "
                    f"latents {tuple(lat0.shape)} — guidance skipped."
                )
                return

            gen_mask = self._gen_region_mask(latents)
            if not bool(gen_mask.any()):
                return

            z = latents.detach().clone()
            for _ in range(max(1, self._inner_steps)):
                z_work = z.clone().requires_grad_(True)
                substituted = (
                    z_work[0].permute(*permute)
                    .reshape(ref_vis.shape)      # restore batch dim if any
                    .to(ref_vis.dtype)
                )
                replay_kw[slot] = [substituted] + [
                    t for t in replay_kw[slot][1:]
                ]

                self._probe_buffer = {}
                self._in_probe = True
                self.capture_state = "probe"
                self._set_probe_flag(True)

                def _exit_hook(_m, _i, _o):
                    raise _EarlyExit()

                exit_handle = layers[exit_block] \
                    .register_forward_hook(_exit_hook)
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

                # Count only AFTER the replay completed — a replay/
                # shape/projection failure raises (caught by the
                # parent's step handler) and must NOT register as a
                # probe. Distinguish capture failure (empty buffer —
                # NOT legitimate) from gate/bank rejection of real
                # captured features (a calibration outcome).
                self.probes_run += 1
                captured = len(self._probe_buffer)
                self.probe_features_captured += captured
                loss = self._memory_loss(step_index)
                self._probe_buffer = {}
                if loss is None or not loss.requires_grad:
                    if captured > 0:
                        self.gate_rejections += 1
                    logger.debug(
                        "MemAlign[cosmos3] step %d: %s — no update.",
                        step_index,
                        "gate/bank rejected all matches" if captured
                        else "probe captured NO features",
                    )
                    return
                self.losses_evaluated += 1

                g_z = torch.autograd.grad(loss, [z_work],
                                          allow_unused=True)[0]
                if g_z is None:
                    return
                g = g_z.float()
                rms = g.pow(2).mean().sqrt() + 1e-8
                step = (self._lr * g / rms).to(z.dtype)
                step = step * gen_mask.view(1, 1, -1, 1, 1).to(z.dtype)
                z = (z - step).detach()

            callback_kwargs["latents"] = z.to(latents.dtype)
            self.guided_updates += 1
            logger.debug(
                "MemAlign[cosmos3] step %d: applied guided update "
                "(exit layer %d).", step_index, exit_block,
            )

    # -- clean re-encode: disabled on cosmos -----------------------------

    def _final_step_capture(
        self, pipe: Any, callback_kwargs: Dict[str, Any],
    ) -> None:
        """Pooled-latent snapshot only — the Wan clean re-encode replays
        via hidden_states, which does not exist on the Cosmos forward."""
        latents = callback_kwargs.get("latents")
        if latents is None or latents.dim() != 5:
            return
        import torch.nn.functional as F  # local: matches parent style

        with torch.no_grad():
            T = latents.shape[2]
            offset = max(T - int(self.num_latent_frames), 0)
            lo_f = offset if self._chunk_idx == 0 else \
                offset + int(self.context_latent_frames or 0)
            z = latents[0, :, lo_f:].float()
            P = max(1, int(self.spatial_pool))
            pooled = F.avg_pool2d(z, kernel_size=(2, 2 * P))
            C = pooled.shape[0]
            snap = pooled.permute(1, 2, 3, 0).reshape(-1, C)
            self._bank.latents[self._chunk_idx] = (
                snap.to(torch.float16).cpu()
            )
