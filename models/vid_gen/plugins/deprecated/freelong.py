"""
FreeLong Plugin — Dual-Branch Spectral Fusion.

Training-free method that combines full-window temporal attention with
local windowed attention.  The global branch preserves semantic/layout
continuity (low temporal frequencies); the local branch preserves fine
motion detail (high temporal frequencies).

Reference:
    Lu et al., "FreeLong: Training-Free Long Video Generation with
    SpectralBlend Temporal Attention" (NeurIPS 2024) and
    "FreeLong++: Training-Free Long Video Generation via Multi-Band
    Spectral Fusion" (2025).
    Code: https://github.com/aniki-ly/FreeLong

Algorithm (per active denoising step, per self-attention layer):
    1. **Global branch:** original attention over the full token
       sequence.
    2. **Local branch:** attention restricted to overlapping temporal
       windows of latent frames (tokens and rotary embeddings are sliced
       per window; overlapping regions are averaged).
    3. **SpectralBlend:** FFT along the **latent-frame axis**; take the
       lowest ``freq_cutoff_ratio`` fraction of temporal frequencies
       from the global branch and the rest from the local branch.

Note on frame counts: all token arithmetic uses latent frames (Wan
compresses time 4x).  ``local_window_size`` is configured in *pixel*
frames for consistency with user-facing frame counts and converted
internally.

Overhead: roughly +30-60% per active step (dual attention + FFT),
or less with ``fast_mode`` (weighted average instead of FFT).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.fft

from models.vid_gen.plugins.base import InferencePlugin, is_temporal_self_attention

logger = logging.getLogger(__name__)


def spectral_fusion(
    global_features: torch.Tensor,
    local_features: torch.Tensor,
    cutoff_ratio: float = 0.25,
    temporal_dim: int = 1,
) -> torch.Tensor:
    """Fuse global and local features in the spectral (FFT) domain.

    Takes low-frequency bands from ``global_features`` and high-frequency
    bands from ``local_features``.  ``temporal_dim`` must index a genuine
    temporal axis (latent frames) — not a flattened token axis.

    Parameters
    ----------
    global_features : torch.Tensor
        Features from full temporal window attention.
    local_features : torch.Tensor
        Features from local window attention (crisp motion detail).
    cutoff_ratio : float
        Fraction of the spectrum taken from the global branch.
        E.g. 0.25 means lowest 25% from global, rest from local.
    temporal_dim : int
        Which dimension is temporal.

    Returns
    -------
    torch.Tensor
        Fused features (same shape as inputs).
    """
    T = global_features.shape[temporal_dim]
    if T < 4:
        # Too few frames for meaningful spectral fusion
        return local_features

    # FFT along temporal dimension
    G = torch.fft.rfft(global_features.float(), dim=temporal_dim)
    L = torch.fft.rfft(local_features.float(), dim=temporal_dim)

    # Number of frequency bins
    n_freq = G.shape[temporal_dim]
    cutoff = max(1, int(n_freq * cutoff_ratio))

    # Build fused spectrum: low from global, high from local
    fused = L.clone()

    slices_low = [slice(None)] * fused.dim()
    slices_low[temporal_dim] = slice(0, cutoff)
    fused[tuple(slices_low)] = G[tuple(slices_low)]

    # IFFT back to time domain
    result = torch.fft.irfft(fused, n=T, dim=temporal_dim)

    return result.to(dtype=local_features.dtype)


def weighted_fusion(
    global_features: torch.Tensor,
    local_features: torch.Tensor,
    alpha: float = 0.3,
) -> torch.Tensor:
    """Simple weighted average fusion (fast mode fallback).

    Parameters
    ----------
    alpha : float
        Weight for global features. ``1 - alpha`` for local.
    """
    return alpha * global_features + (1.0 - alpha) * local_features


def fuse_branch_outputs(
    global_output: torch.Tensor,
    local_output: torch.Tensor,
    spatial_per_frame: int,
    cutoff_ratio: float,
) -> torch.Tensor:
    """Spectrally fuse two attention outputs along the latent-frame axis.

    Reshapes ``(B, F*S, D)`` token sequences to ``(B, F, S, D)`` so the
    FFT runs over actual latent frames, then flattens back.

    Raises
    ------
    ValueError
        If the sequence length is not divisible by ``spatial_per_frame``.
    """
    B, seq_len, D = global_output.shape
    if spatial_per_frame < 1 or seq_len % spatial_per_frame != 0:
        raise ValueError(
            f"sequence length {seq_len} not divisible by "
            f"spatial_tokens_per_frame={spatial_per_frame}"
        )
    F_frames = seq_len // spatial_per_frame

    g = global_output.reshape(B, F_frames, spatial_per_frame, D)
    l = local_output.reshape(B, F_frames, spatial_per_frame, D)
    fused = spectral_fusion(g, l, cutoff_ratio=cutoff_ratio, temporal_dim=1)
    return fused.reshape(B, seq_len, D)


def compute_window_spans(
    n_frames: int,
    window: int,
) -> List[Tuple[int, int]]:
    """Compute overlapping temporal window spans covering all frames.

    Windows of size ``window`` with 50% overlap; the last window is
    shifted back to end exactly at ``n_frames``.

    Returns
    -------
    list of (start, end)
        Frame spans (end exclusive).  Every frame is covered by at
        least one span.
    """
    if window >= n_frames:
        return [(0, n_frames)]

    stride = max(1, window // 2)
    spans = []
    start = 0
    while start + window < n_frames:
        spans.append((start, start + window))
        start += stride
    spans.append((n_frames - window, n_frames))
    return spans


def _slice_rotary_emb(rotary_emb: Any, tok_slice: slice, seq_len: int) -> Any:
    """Slice rotary embeddings along their sequence dimension.

    Handles both the complex-tensor layout (``(1, 1, seq, dim/2)``) and
    tuple-of-(cos, sin) layouts.  Returns the original object when the
    layout is unrecognised (caller must then skip windowing).
    """
    def slice_tensor(t: torch.Tensor) -> Optional[torch.Tensor]:
        # Find the axis matching seq_len (search from the end; the
        # sequence axis is -2 in the known layouts).
        for dim in range(t.dim() - 1, -1, -1):
            if t.shape[dim] == seq_len:
                index = [slice(None)] * t.dim()
                index[dim] = tok_slice
                return t[tuple(index)]
        return None

    if isinstance(rotary_emb, torch.Tensor):
        sliced = slice_tensor(rotary_emb)
        return sliced if sliced is not None else None

    if isinstance(rotary_emb, (tuple, list)):
        sliced_parts = []
        for part in rotary_emb:
            if isinstance(part, torch.Tensor):
                s = slice_tensor(part)
                if s is None:
                    return None
                sliced_parts.append(s)
            else:
                return None
        return type(rotary_emb)(sliced_parts) \
            if isinstance(rotary_emb, tuple) else sliced_parts

    return None


class FreeLongAttnProcessor:
    """Attention processor that applies dual-branch spectral fusion.

    Runs the original attention twice:
    - Full token sequence (global context, for semantic continuity)
    - Overlapping temporal windows (for crisp local motion)

    Then fuses outputs along the latent-frame frequency axis.

    Parameters
    ----------
    original_processor : Any
        The base attention processor.
    plugin : FreeLongPlugin
        Parent plugin for config access.
    block_idx : int
        Transformer block index.
    """

    def __init__(self, original_processor, plugin: "FreeLongPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, hidden_states, *args, **kwargs):
        """Run dual-branch attention with spectral fusion."""
        plugin = self._plugin

        # Cross-attention or inactive step → passthrough.
        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )
        if is_cross or not plugin._is_step_active:
            return self._original(attn, hidden_states, *args, **kwargs)

        spatial = plugin._spatial_per_frame
        seq_len = hidden_states.shape[1]

        if not spatial or spatial < 1 or seq_len % spatial != 0:
            plugin.warn_once(
                f"FreeLong: token/frame alignment unavailable "
                f"(seq_len={seq_len}, spatial/frame={spatial}) — "
                f"running plain attention."
            )
            return self._original(attn, hidden_states, *args, **kwargs)

        n_frames = seq_len // spatial
        window = plugin._local_window_latent
        if window is None or window >= n_frames or n_frames < 4:
            # No meaningful local window → global only, no extra cost.
            return self._original(attn, hidden_states, *args, **kwargs)

        # An externally supplied attention mask cannot be windowed safely.
        if kwargs.get("attention_mask") is not None:
            plugin.warn_once(
                "FreeLong: attention_mask present — cannot window; "
                "running plain attention."
            )
            return self._original(attn, hidden_states, *args, **kwargs)

        # --- Global branch: full sequence (original behavior) ---
        global_output = self._original(attn, hidden_states, *args, **kwargs)

        # --- Local branch: overlapping windowed attention ---
        local_output = self._compute_local_attention(
            attn, hidden_states, n_frames, spatial, window, kwargs,
        )
        if local_output is None:
            return global_output

        # --- Fusion ---
        if plugin._fast_mode:
            return weighted_fusion(
                global_output, local_output, alpha=plugin._cutoff_ratio,
            )
        try:
            return fuse_branch_outputs(
                global_output, local_output, spatial, plugin._cutoff_ratio,
            )
        except ValueError as e:
            plugin.warn_once(f"FreeLong: fusion failed: {e}")
            return global_output

    def _compute_local_attention(
        self,
        attn,
        hidden_states: torch.Tensor,
        n_frames: int,
        spatial: int,
        window: int,
        kwargs: Dict[str, Any],
    ) -> Optional[torch.Tensor]:
        """True windowed attention: run the original processor on
        overlapping temporal windows and average the overlaps.

        Returns None when windowing is impossible (e.g. rotary embedding
        layout unknown) so the caller can fall back to the global branch.
        """
        seq_len = hidden_states.shape[1]
        rotary_emb = kwargs.get("rotary_emb")
        spans = compute_window_spans(n_frames, window)

        output = torch.zeros_like(hidden_states)
        counts = torch.zeros(
            seq_len, device=hidden_states.device, dtype=hidden_states.dtype,
        )

        for fs, fe in spans:
            ts, te = fs * spatial, fe * spatial
            tok_slice = slice(ts, te)

            window_kwargs = dict(kwargs)
            if rotary_emb is not None:
                sliced = _slice_rotary_emb(rotary_emb, tok_slice, seq_len)
                if sliced is None:
                    self._plugin.warn_once(
                        "FreeLong: unrecognised rotary embedding layout — "
                        "local branch disabled."
                    )
                    return None
                window_kwargs["rotary_emb"] = sliced

            window_out = self._original(
                attn, hidden_states[:, tok_slice], **window_kwargs,
            )
            output[:, tok_slice] += window_out
            counts[tok_slice] += 1

        output = output / counts.clamp(min=1).unsqueeze(0).unsqueeze(-1)
        return output


class FreeLongPlugin(InferencePlugin):
    """Dual-branch spectral fusion for long-range temporal consistency.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active.
    local_window_size : int
        Size of the local attention window in **pixel** frames
        (default 16; converted to latent frames internally).
    freq_cutoff_ratio : float
        Fraction of temporal spectrum taken from the global branch
        (default 0.25).
    active_step_range : list of float
        Fraction of denoising steps during which FreeLong is active
        (default [0.2, 0.8]).
    fast_mode : bool
        If True, use weighted average instead of FFT fusion.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._local_window_cfg = config.get("local_window_size", 16)
        self._cutoff_ratio = config.get("freq_cutoff_ratio", 0.25)
        self._active_range = config.get("active_step_range", [0.2, 0.8])
        self._fast_mode = config.get("fast_mode", False)
        if config.get("num_bands", 2) > 2:
            logger.info(
                "FreeLong: num_bands > 2 (multi-band FreeLong++) is not "
                "implemented; using 2-band global/local fusion."
            )

        # Runtime state
        self._spatial_per_frame: Optional[int] = None
        self._local_window_latent: Optional[int] = None
        self._num_steps: int = 30
        self._is_step_active: bool = False
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "freelong"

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
        num_latent = kwargs.get("num_latent_frames")
        self._num_steps = num_inference_steps
        self._warned = set()
        self._is_step_active = (
            self._active_range[0] <= 0.0 <= self._active_range[1]
        )

        # Convert the pixel-frame window to latent frames.
        if num_latent and num_frames > 0:
            ratio = num_latent / num_frames
            self._local_window_latent = max(
                2, round(self._local_window_cfg * ratio),
            )
        else:
            # Assume Wan's 4x temporal compression.
            self._local_window_latent = max(2, self._local_window_cfg // 4)

        mode = "fast (weighted avg)" if self._fast_mode else "spectral (FFT)"
        logger.info(
            "FreeLong: setup — window=%d px (%d latent), cutoff=%.2f, "
            "mode=%s, active %.0f%%–%.0f%%, spatial/frame=%s",
            self._local_window_cfg, self._local_window_latent,
            self._cutoff_ratio, mode,
            self._active_range[0] * 100, self._active_range[1] * 100,
            self._spatial_per_frame,
        )

    def teardown(self, pipe: Any) -> None:
        self._is_step_active = False

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Wrap self-attention processors with dual-branch fusion."""
        if not is_temporal_self_attention(processor_key):
            return None
        return FreeLongAttnProcessor(original_processor, self, block_idx)

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Update whether the next step is in the active range."""
        next_frac = (step_index + 1) / max(self._num_steps, 1)
        self._is_step_active = (
            self._active_range[0] <= next_frac <= self._active_range[1]
        )
        return callback_kwargs
