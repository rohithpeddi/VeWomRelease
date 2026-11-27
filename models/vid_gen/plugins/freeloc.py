"""
FreeLOC Plugin — Position/Context OOD Correction.

Applies tiered sparse attention masks over temporal distance to reduce
out-of-distribution effects when the temporal extent grows.

Reference:
    "FreeLOC: Training-Free Context Length Extension via Relative Position
    Re-encoding and Tiered Sparse Attention" (2025).

Implementation notes
--------------------
* Frame arithmetic is in **latent** frames (the DiT's temporal axis).
* The mask is injected via the processor's ``attention_mask`` argument
  (SDPA boolean semantics: True = attend).  If the installed diffusers
  attention processor does not accept/forward ``attention_mask``, the
  plugin logs a warning and deactivates.
* A dense token-level mask is O(seq_len²) memory.  Above
  ``max_mask_seq_len`` tokens the plugin deactivates instead of
  allocating multi-GB masks (and silently breaking flash attention).

Disabled by default — chunked generation sidesteps the worst OOD issues.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Dict, Optional

import torch

from models.vid_gen.plugins.base import InferencePlugin, is_temporal_self_attention

logger = logging.getLogger(__name__)

# Above this sequence length a dense (seq, seq) bool mask becomes
# prohibitively large (16384² ≈ 268 MB) — refuse rather than OOM.
DEFAULT_MAX_MASK_SEQ_LEN = 16384


def processor_accepts_attention_mask(processor: Any) -> bool:
    """Check whether an attention processor's __call__ takes attention_mask."""
    try:
        params = inspect.signature(processor.__call__).parameters
    except (TypeError, ValueError):
        return False
    return "attention_mask" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def build_tiered_attention_mask(
    n_frames: int,
    spatial_per_frame: int,
    local_window: int = 8,
    mid_range_stride: int = 4,
    global_stride: int = 16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a tiered sparse attention mask for temporal tokens.

    Three tiers based on temporal distance (in latent frames):
    - **Tier 1 (local, < local_window):** Full attention
    - **Tier 2 (mid, local_window to 4*local_window):** Every mid_range_stride-th frame
    - **Tier 3 (global, > 4*local_window):** Every global_stride-th frame

    Parameters
    ----------
    n_frames : int
        Number of latent frames.
    spatial_per_frame : int
        Number of spatial tokens per latent frame.
    local_window : int
        Radius for full local attention.
    mid_range_stride : int
        Frame stride for mid-range attention.
    global_stride : int
        Frame stride for global attention.
    device : torch.device, optional
        Device for the mask tensor.

    Returns
    -------
    torch.Tensor
        Boolean attention mask of shape ``(T*S, T*S)``.
        True = attend, False = mask.
    """
    idx = torch.arange(n_frames, device=device)
    dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()

    is_local = dist < local_window
    is_mid = (dist >= local_window) & (dist < local_window * 4)
    is_far = dist >= local_window * 4

    stride_mid = (idx % mid_range_stride == 0).unsqueeze(0).expand(
        n_frames, -1,
    )
    stride_far = (idx % global_stride == 0).unsqueeze(0).expand(
        n_frames, -1,
    )
    diagonal = torch.eye(n_frames, dtype=torch.bool, device=device)

    frame_mask = (
        is_local
        | (is_mid & (stride_mid | diagonal))
        | (is_far & (stride_far | diagonal))
    )

    # Expand to token level: (T*S, T*S)
    token_mask = frame_mask.repeat_interleave(
        spatial_per_frame, dim=0,
    ).repeat_interleave(spatial_per_frame, dim=1)

    return token_mask


class FreeLOCAttnProcessor:
    """Attention processor with tiered sparse temporal attention mask.

    Parameters
    ----------
    original_processor : Any
        The base attention processor.
    plugin : FreeLOCPlugin
        Parent plugin instance.
    block_idx : int
        Transformer block index.
    """

    def __init__(self, original_processor, plugin: "FreeLOCPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx
        self._supports_mask = processor_accepts_attention_mask(
            original_processor,
        )

    def __call__(self, attn, hidden_states, *args, **kwargs):
        """Run attention with tiered sparse mask applied."""
        plugin = self._plugin

        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )
        if is_cross:
            return self._original(attn, hidden_states, *args, **kwargs)

        if not self._supports_mask:
            plugin.warn_once(
                "FreeLOC: attention processor does not accept "
                "attention_mask — plugin has no effect."
            )
            return self._original(attn, hidden_states, *args, **kwargs)

        # Wan's attention module passes (encoder_hidden_states,
        # attention_mask, rotary_emb) POSITIONALLY, so attention_mask may
        # occupy args[1]; injecting it via kwargs then raises "got
        # multiple values for argument 'attention_mask'".
        if kwargs.get("attention_mask") is not None or (
                len(args) >= 2 and args[1] is not None):
            # Never override an externally supplied mask.
            return self._original(attn, hidden_states, *args, **kwargs)

        mask = plugin._get_attention_mask(
            hidden_states.shape[1], hidden_states.device,
        )
        if mask is not None:
            if len(args) >= 2:
                args = list(args)
                args[1] = mask
            else:
                kwargs["attention_mask"] = mask

        return self._original(attn, hidden_states, *args, **kwargs)


class FreeLOCPlugin(InferencePlugin):
    """Position/context OOD correction via tiered sparse attention.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active (default False).
    local_window : int
        Radius for full local attention, in latent frames (default 8).
    mid_range_stride : int
        Frame stride for mid-range attention (default 4).
    global_stride : int
        Frame stride for global attention (default 16).
    max_mask_seq_len : int
        Deactivate above this token count (default 16384) to avoid
        allocating enormous dense masks.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._local_window = config.get("local_window", 8)
        self._mid_range_stride = config.get("mid_range_stride", 4)
        self._global_stride = config.get("global_stride", 16)
        self._max_mask_seq_len = config.get(
            "max_mask_seq_len", DEFAULT_MAX_MASK_SEQ_LEN,
        )

        # Runtime state
        self._spatial_per_frame: Optional[int] = None
        self._attention_mask: Optional[torch.Tensor] = None
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "freeloc"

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
        self._attention_mask = None  # Built lazily
        self._warned = set()
        logger.info(
            "FreeLOC: setup — local=%d, mid_stride=%d, global_stride=%d "
            "(latent frames), spatial/frame=%s",
            self._local_window, self._mid_range_stride,
            self._global_stride, self._spatial_per_frame,
        )

    def teardown(self, pipe: Any) -> None:
        self._attention_mask = None

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        if not is_temporal_self_attention(processor_key):
            return None
        return FreeLOCAttnProcessor(original_processor, self, block_idx)

    def _get_attention_mask(
        self, seq_len: int, device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Get or build the tiered attention mask."""
        spatial = self._spatial_per_frame
        if not spatial or spatial < 1:
            self.warn_once(
                "FreeLOC: spatial_tokens_per_frame unavailable — "
                "plugin inactive."
            )
            return None

        if seq_len % spatial != 0:
            self.warn_once(
                f"FreeLOC: sequence length {seq_len} not divisible by "
                f"spatial_tokens_per_frame={spatial} — plugin inactive."
            )
            return None

        if seq_len > self._max_mask_seq_len:
            self.warn_once(
                f"FreeLOC: seq_len={seq_len} exceeds max_mask_seq_len="
                f"{self._max_mask_seq_len}; a dense mask would need "
                f"~{seq_len * seq_len / 1e9:.1f} GB — plugin inactive. "
                f"Reduce resolution or raise max_mask_seq_len explicitly."
            )
            return None

        n_frames = seq_len // spatial
        if n_frames < 2:
            return None

        if (self._attention_mask is not None
                and self._attention_mask.shape[0] == seq_len):
            return self._attention_mask.to(device)

        self._attention_mask = build_tiered_attention_mask(
            n_frames=n_frames,
            spatial_per_frame=spatial,
            local_window=self._local_window,
            mid_range_stride=self._mid_range_stride,
            global_stride=self._global_stride,
            device=device,
        )

        logger.debug(
            "FreeLOC: built attention mask (%d×%d), sparsity=%.1f%%",
            seq_len, seq_len,
            100 * (1 - self._attention_mask.float().mean().item()),
        )

        return self._attention_mask
