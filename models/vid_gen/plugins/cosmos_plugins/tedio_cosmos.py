"""
TeDiO — Cosmos3 port (dual-stream).

The Wan mechanics (per-frame pooled similarity, diagonal smoothness
metric, tail-aligned latent smoothing) carry over — the Cosmos3 VAE is
literally ``AutoencoderKLWan``, so latent geometry matches. What does
NOT carry over is the attention call contract: Cosmos3's processor is

    __call__(attn, und_seq, gen_seq, rotary_emb) -> (und_out, gen_out)

with rank-2 packed streams — the inherited Wan ``__call__`` would
classify every call as cross-attention (``gen_seq`` lands in the
encoder_hidden_states slot) and silently record nothing. This port
implements the dual-stream ``__call__`` directly: it delegates to the
original processor (preserving the tuple return) and records temporal
structure from the GENERATION stream's video token span.

Effectiveness counters (``recorded_calls`` on the plugin) feed the
CosmosPluginStack telemetry so a no-op run fails loudly instead of
masquerading as an ablation arm.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from models.vid_gen.plugins.tedio import TeDiOPlugin
from models.vid_gen.plugins.cosmos_plugins.arch import get_profile
from models.vid_gen.plugins.cosmos_plugins.dual_stream import gen_video_span


class CosmosTeDiOAttnProcessor:
    """Dual-stream wrapper: passthrough + gen-stream recording."""

    def __init__(self, original_processor, recorder: "CosmosTeDiOPlugin",
                 block_idx: int):
        self._original = original_processor
        self._recorder = recorder
        self._block_idx = block_idx

    def __call__(self, attn, und_seq, gen_seq, rotary_emb):
        rec = self._recorder
        if rec.should_record and not rec.probe_active:
            try:
                self._record(gen_seq)
            except Exception as e:  # noqa: BLE001 — never break generation
                rec.warn_once(
                    f"TeDiO[cosmos3]: recording failed at layer "
                    f"{self._block_idx}: {e} — no effect on this layer."
                )
        return self._original(attn, und_seq, gen_seq, rotary_emb)

    def _record(self, gen_seq: torch.Tensor) -> None:
        rec = self._recorder
        spatial = rec._spatial_per_frame
        num_latent = getattr(rec, "_num_latent_frames", None)
        span = gen_video_span(
            gen_seq, num_latent, spatial, rec.warn_once, "TeDiO[cosmos3]",
        )
        if span is None or int(num_latent) < 2:
            return
        offset, length = span

        # Rank-2 packed [tokens, D] — pool spatial tokens per latent
        # frame (T-major patch ordering per vision_token_shapes (T,H,W)).
        D = gen_seq.shape[-1]
        h = gen_seq[offset:offset + length].detach()
        h = h.reshape(1, int(num_latent), int(spatial), D).mean(dim=2)

        h_norm = F.normalize(h.float(), dim=-1)
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))  # (1, T, T)
        # SHARDED-TRANSFORMER SAFETY (found on gpu-node 2026-08-16):
        # layers live on different GPUs under the explicit device map,
        # so per-layer matrices must land on ONE device before the
        # parent's torch.stack aggregation (it crashed mixing cuda:1
        # into cuda:0 tensors). cuda:0 is the pipeline's execution
        # device — latents smoothed in on_step_end live there too.
        # (T,T) is tiny; the transfer is negligible.
        if sim.device.type == "cuda" and sim.device.index not in (0, None):
            sim = sim.to("cuda:0")
        rec._accumulate_scores(sim.squeeze(0))
        rec.recorded_calls += 1


class CosmosTeDiOPlugin(TeDiOPlugin):
    """Temporal diagonal optimization on the Cosmos3 MoT decoder."""

    def __init__(self, config):
        super().__init__(config)
        self.recorded_calls = 0
        self.corrections_applied = 0

    def setup(self, pipe: Any, *, num_frames: int, **kwargs) -> None:
        # The Cosmos recorder needs the video-token count, which the Wan
        # plugin never stores (it derives frames from seq_len instead).
        self._num_latent_frames = kwargs.get("num_latent_frames")
        self.recorded_calls = 0
        self.corrections_applied = 0
        super().setup(pipe, num_frames=num_frames, **kwargs)

    def on_step_end(self, pipe, step_index, timestep, callback_kwargs):
        before = callback_kwargs.get("latents")
        result = super().on_step_end(
            pipe, step_index, timestep, callback_kwargs,
        )
        after = result.get("latents")
        if before is not None and after is not None and after is not before:
            self.corrections_applied += 1
        return result

    def effectiveness(self) -> dict:
        """Effective = instrumentation recorded temporal structure;
        zero corrections with recording is a legitimate outcome
        (smoothness stayed above threshold)."""
        report = {
            "recorded_calls": self.recorded_calls,
            "corrections_applied": self.corrections_applied,
            "effective": self.recorded_calls > 0,
        }
        if self.recorded_calls > 0 and self.corrections_applied == 0:
            report["legit_skip"] = (
                "recorded but smoothness never fell below threshold"
            )
        return report

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Wrap video-stream self-attention processors only."""
        if not get_profile().is_video_self_attention(processor_key):
            return None
        if self._target_layers != "all":
            if isinstance(self._target_layers, list):
                if block_idx not in self._target_layers:
                    return None
        return CosmosTeDiOAttnProcessor(original_processor, self, block_idx)
