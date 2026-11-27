"""
LVSA Plugin — Sparse Attention for Long Video.

Replaces dense temporal attention with structured sparse patterns plus
rotating global anchor frames.  Prevents frozen/repetitive output for
long sequences.

Reference:
    "LVSA: Long Video Sparse Attention for Efficient Generation" (2025).

Algorithm:
    - Each latent frame attends to a local window of nearby frames
    - Plus a set of global anchor frames that rotate every N steps
    - Anchor rotation ensures all frames eventually get global context

Implementation notes
--------------------
* Frame arithmetic is in **latent** frames (the DiT's temporal axis).
* The mask is injected via the processor's ``attention_mask`` argument
  (SDPA boolean semantics: True = attend).  If the installed diffusers
  attention processor does not accept ``attention_mask``, the plugin
  deactivates with a warning.
* NOTE: with a dense boolean mask, SDPA does **not** get faster — the
  claimed compute savings require a fused sparse kernel.  This plugin
  currently provides the *quality* pattern (local + rotating anchors),
  not the speedup.  Above ``max_mask_seq_len`` tokens it deactivates
  rather than allocating a multi-GB mask.

Disabled by default (quality tradeoff).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from models.vid_gen.plugins.base import InferencePlugin, is_temporal_self_attention
from models.vid_gen.plugins.freeloc import (
    DEFAULT_MAX_MASK_SEQ_LEN,
    processor_accepts_attention_mask,
)

logger = logging.getLogger(__name__)


def build_sparse_attention_mask(
    n_frames: int,
    spatial_per_frame: int,
    local_window: int = 16,
    global_anchors: Optional[List[int]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build structured sparse attention mask with local window + global anchors.

    Parameters
    ----------
    n_frames : int
        Number of latent frames.
    spatial_per_frame : int
        Number of spatial tokens per latent frame.
    local_window : int
        Total width of the local attention window (frames within
        ``local_window // 2`` of the query frame are attended).
    global_anchors : list of int
        Frame indices that serve as global anchors (all frames attend to them).
    device : torch.device, optional
        Device for the mask tensor.

    Returns
    -------
    torch.Tensor
        Boolean mask ``(T*S, T*S)``.  True = attend, False = mask.
    """
    if global_anchors is None:
        global_anchors = []

    idx = torch.arange(n_frames, device=device)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()

    half_w = local_window // 2
    frame_mask = dist <= half_w  # local window (includes self)

    for a in global_anchors:
        if 0 <= a < n_frames:
            frame_mask[:, a] = True

    # Expand to token level
    token_mask = frame_mask.repeat_interleave(
        spatial_per_frame, dim=0,
    ).repeat_interleave(spatial_per_frame, dim=1)

    return token_mask


def compute_rotating_anchors(
    n_frames: int,
    n_anchors: int,
    step_idx: int,
    rotation_period: int,
) -> list:
    """Compute global anchor frame indices with rotation.

    Anchors are evenly spaced across the temporal extent and shift
    by 1 position every ``rotation_period`` denoising steps.

    Parameters
    ----------
    n_frames : int
        Total latent frames.
    n_anchors : int
        Number of global anchors.
    step_idx : int
        Current denoising step index.
    rotation_period : int
        How often anchors shift position.

    Returns
    -------
    list of int
        Anchor frame indices.
    """
    if n_anchors < 1 or n_frames < 2:
        return []

    n_anchors = min(n_anchors, n_frames)
    shift = (step_idx // max(1, rotation_period)) % n_frames

    # Evenly spaced base positions
    base = [
        int(i * n_frames / n_anchors) for i in range(n_anchors)
    ]

    # Apply rotation
    anchors = [(pos + shift) % n_frames for pos in base]

    return sorted(set(anchors))


class LVSAAttnProcessor:
    """Attention processor with structured sparse attention mask.

    Parameters
    ----------
    original_processor : Any
        The base attention processor.
    plugin : LVSAPlugin
        Parent plugin instance.
    block_idx : int
        Transformer block index.
    """

    def __init__(self, original_processor, plugin: "LVSAPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx
        self._supports_mask = processor_accepts_attention_mask(
            original_processor,
        )

    def __call__(self, attn, hidden_states, *args, **kwargs):
        """Run attention with sparse mask."""
        plugin = self._plugin

        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )
        if is_cross:
            return self._original(attn, hidden_states, *args, **kwargs)

        if not self._supports_mask:
            plugin.warn_once(
                "LVSA: attention processor does not accept "
                "attention_mask — plugin has no effect."
            )
            return self._original(attn, hidden_states, *args, **kwargs)

        # Wan's attention module passes (encoder_hidden_states,
        # attention_mask, rotary_emb) POSITIONALLY, so attention_mask may
        # occupy args[1]; injecting it via kwargs then raises "got
        # multiple values for argument 'attention_mask'".
        if kwargs.get("attention_mask") is not None or (
                len(args) >= 2 and args[1] is not None):
            return self._original(attn, hidden_states, *args, **kwargs)

        mask = plugin._get_current_mask(
            hidden_states.shape[1], hidden_states.device,
        )
        if mask is not None:
            if len(args) >= 2:
                args = list(args)
                args[1] = mask
            else:
                kwargs["attention_mask"] = mask

        return self._original(attn, hidden_states, *args, **kwargs)


class LVSAPlugin(InferencePlugin):
    """Structured sparse attention with rotating global anchors.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active (default False).
    local_window : int
        Local attention window size in latent frames (default 16).
    n_global_anchors : int
        Number of global anchor frames (default 4).
    anchor_rotation_period : int
        Rotate anchors every N denoising steps (default 5).
    max_mask_seq_len : int
        Deactivate above this token count (default 16384).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._local_window = config.get("local_window", 16)
        self._n_anchors = config.get("n_global_anchors", 4)
        self._rotation_period = config.get("anchor_rotation_period", 5)
        self._max_mask_seq_len = config.get(
            "max_mask_seq_len", DEFAULT_MAX_MASK_SEQ_LEN,
        )

        # Runtime state
        self._spatial_per_frame: Optional[int] = None
        self._current_step: int = 0
        self._current_mask: Optional[torch.Tensor] = None
        self._current_anchors: list = []
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "lvsa"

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
        self._current_step = 0
        self._current_mask = None
        self._warned = set()
        logger.info(
            "LVSA: setup — window=%d latent frames, %d global anchors "
            "(rotate every %d steps), spatial/frame=%s",
            self._local_window, self._n_anchors,
            self._rotation_period, self._spatial_per_frame,
        )

    def teardown(self, pipe: Any) -> None:
        self._current_mask = None
        self._current_step = 0

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        if not is_temporal_self_attention(processor_key):
            return None
        return LVSAAttnProcessor(original_processor, self, block_idx)

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Update step counter and invalidate mask if anchors rotated.

        The forward that follows this callback is step ``step_index + 1``,
        so state is prepared for that step — using ``step_index`` itself
        would rotate anchors one denoising step late.
        """
        old_step = self._current_step
        next_step = step_index + 1
        self._current_step = next_step

        # Check if anchors should rotate
        period = max(1, self._rotation_period)
        if old_step // period != next_step // period:
            self._current_mask = None  # Force rebuild

        return callback_kwargs

    def _get_current_mask(
        self, seq_len: int, device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Get the current sparse attention mask."""
        spatial = self._spatial_per_frame
        if not spatial or spatial < 1:
            self.warn_once(
                "LVSA: spatial_tokens_per_frame unavailable — "
                "plugin inactive."
            )
            return None

        if seq_len % spatial != 0:
            self.warn_once(
                f"LVSA: sequence length {seq_len} not divisible by "
                f"spatial_tokens_per_frame={spatial} — plugin inactive."
            )
            return None

        if seq_len > self._max_mask_seq_len:
            self.warn_once(
                f"LVSA: seq_len={seq_len} exceeds max_mask_seq_len="
                f"{self._max_mask_seq_len}; a dense mask would need "
                f"~{seq_len * seq_len / 1e9:.1f} GB — plugin inactive. "
                f"Reduce resolution or raise max_mask_seq_len explicitly."
            )
            return None

        n_frames = seq_len // spatial
        if n_frames < 2:
            return None

        # Recompute mask if invalidated or shape changed
        if (self._current_mask is None
                or self._current_mask.shape[0] != seq_len):
            anchors = compute_rotating_anchors(
                n_frames, self._n_anchors,
                self._current_step, self._rotation_period,
            )
            self._current_anchors = anchors

            self._current_mask = build_sparse_attention_mask(
                n_frames=n_frames,
                spatial_per_frame=spatial,
                local_window=self._local_window,
                global_anchors=anchors,
                device=device,
            )

            sparsity = 1.0 - self._current_mask.float().mean().item()
            logger.debug(
                "LVSA: rebuilt mask (step=%d, anchors=%s, sparsity=%.1f%%)",
                self._current_step, anchors, sparsity * 100,
            )

        return self._current_mask.to(device)
