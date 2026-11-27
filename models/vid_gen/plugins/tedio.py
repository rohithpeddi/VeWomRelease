"""
TeDiO Plugin — Temporal Diagonal Optimization.

Training-free, inference-time regularization of temporal self-attention
structure to suppress motion jitter and flickering in video diffusion.

Reference:
    Tursynbek et al., "TeDiO: Temporal Diagonal Optimization for
    Training-Free Coherent Video Diffusion" (CVPR 2026 Workshop).

Core observation: incoherent videos show irregular, fragmented temporal
diagonals in their self-attention maps.  Smooth band-diagonal patterns
correspond to stable, fluid motion.

Algorithm:
    1. During each active denoising step, pool the self-attention input
       hidden states per **latent frame** and compute a frame-to-frame
       cosine-similarity matrix (a cheap proxy for the temporal
       attention pattern).
    2. Compute the diagonal smoothness metric D(A).
    3. If D(A) < threshold, blend a temporally Gaussian-smoothed copy of
       the latents into the latents at the end of the step.

Note on frame counts: the DiT sees **latent** frames (Wan compresses
time 4x — 81 pixel frames = 21 latent frames).  All token arithmetic
here uses ``spatial_tokens_per_frame`` supplied by the caller at setup;
the per-call frame count is derived from the actual sequence length so
that extra reference-image tokens are handled transparently.

Overhead: ~10% per denoising step.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from models.vid_gen.plugins.base import InferencePlugin, is_temporal_self_attention

logger = logging.getLogger(__name__)


def compute_diagonal_smoothness(
    attn_scores: torch.Tensor,
    sigma: float = 3.0,
) -> float:
    """Compute the band-diagonal smoothness of a temporal attention matrix.

    Measures how much attention energy is concentrated near the diagonal
    (i.e. each frame attends mostly to nearby frames).

    Parameters
    ----------
    attn_scores : torch.Tensor
        Attention matrix of shape ``(T, T)`` or ``(H, T, T)`` where T is
        the number of temporal positions and H is the number of heads.
    sigma : float
        Bandwidth of the Gaussian weighting.  Larger sigma means more
        tolerance for off-diagonal attention.

    Returns
    -------
    float
        Smoothness score in [0, 1].  1 = perfect band-diagonal,
        0 = uniform/random attention.
    """
    if attn_scores.dim() == 3:
        # (H, T, T) → average over heads
        attn_scores = attn_scores.mean(dim=0)

    T = attn_scores.shape[-1]
    if T < 2:
        return 1.0

    # The scores are cosine similarities and may be negative; a
    # weighted-sum / total-sum ratio is only a [0, 1] score over a
    # nonnegative distribution, so clamp before normalizing.
    attn_scores = attn_scores.clamp(min=0)

    # Build Gaussian weighting matrix: W[i,j] = exp(-|i-j|²/(2σ²))
    idx = torch.arange(T, device=attn_scores.device, dtype=attn_scores.dtype)
    dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)).pow(2)
    weights = torch.exp(-dist_sq / (2.0 * sigma * sigma))

    # Weighted sum / total sum
    weighted = (attn_scores * weights).sum()
    total = attn_scores.sum()

    if total < 1e-8:
        return 1.0

    return (weighted / total).item()


def compute_row_smoothness(
    attn_scores: torch.Tensor,
    sigma: float = 3.0,
) -> torch.Tensor:
    """Per-frame band-diagonal concentration of a temporal attention matrix.

    The row-wise variant of :func:`compute_diagonal_smoothness`:
    ``s_f = sum_j A[f,j] W[f,j] / sum_j A[f,j]`` — how much frame f's
    attention mass stays near the diagonal.  Published on the plugin
    blackboard as a free per-frame temporal-coherence channel (consumed
    by the ug_future uncertainty estimator).

    Returns a ``(T,)`` tensor in [0, 1].
    """
    if attn_scores.dim() == 3:
        attn_scores = attn_scores.mean(dim=0)

    T = attn_scores.shape[-1]
    if T < 2:
        return torch.ones(T, device=attn_scores.device)

    # Cosine similarities may be negative — clamp so the ratio is a
    # proper [0, 1] concentration score (see compute_diagonal_smoothness).
    attn_scores = attn_scores.clamp(min=0)

    idx = torch.arange(T, device=attn_scores.device, dtype=attn_scores.dtype)
    dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)).pow(2)
    weights = torch.exp(-dist_sq / (2.0 * sigma * sigma))

    row_weighted = (attn_scores * weights).sum(dim=-1)
    row_total = attn_scores.sum(dim=-1)
    return row_weighted / (row_total + 1e-8)


def temporal_gaussian_smooth(
    latents: torch.Tensor,
    sigma_t: float = 1.0,
    temporal_dim: int = 2,
) -> torch.Tensor:
    """Apply 1D Gaussian smoothing along the temporal dimension.

    Parameters
    ----------
    latents : torch.Tensor
        Latent tensor with temporal dimension at ``temporal_dim``.
        Typical shape: ``(B, C, T, H, W)`` for video latents.
    sigma_t : float
        Temporal smoothing bandwidth.
    temporal_dim : int
        Which dimension is temporal (default 2).

    Returns
    -------
    torch.Tensor
        Smoothed latents (same shape).
    """
    T = latents.shape[temporal_dim]
    if T < 3 or sigma_t < 0.1:
        return latents

    # Build 1D Gaussian kernel
    kernel_size = min(T, max(3, int(6 * sigma_t + 1)))
    if kernel_size % 2 == 0:
        kernel_size += 1

    half = kernel_size // 2
    x = torch.arange(-half, half + 1, dtype=latents.dtype,
                      device=latents.device)
    kernel = torch.exp(-x.pow(2) / (2.0 * sigma_t * sigma_t))
    kernel = kernel / kernel.sum()

    # Move temporal dim to position for conv1d (last working dim)
    # Original: (B, C, T, H, W) → reshape to (B*C*H*W, 1, T)
    perm = list(range(latents.dim()))
    perm.remove(temporal_dim)
    perm.append(temporal_dim)
    x = latents.permute(*perm).contiguous()
    batch_shape = x.shape[:-1]
    x = x.reshape(-1, 1, T)

    # Apply conv1d with reflect padding
    pad_size = half
    x_padded = F.pad(x, (pad_size, pad_size), mode="reflect")
    kernel_1d = kernel.reshape(1, 1, -1)
    smoothed = F.conv1d(x_padded, kernel_1d)

    # Reshape back
    smoothed = smoothed.reshape(*batch_shape, T)
    inv_perm = [0] * len(perm)
    for i, p in enumerate(perm):
        inv_perm[p] = i
    smoothed = smoothed.permute(*inv_perm).contiguous()

    return smoothed


class TeDiOAttnProcessor:
    """Attention processor wrapper that records temporal structure.

    Delegates the actual attention computation to the original processor
    and captures a per-latent-frame similarity matrix for TeDiO analysis.

    Parameters
    ----------
    original_processor : Any
        The original attention processor to delegate to.
    recorder : TeDiOPlugin
        The plugin instance to report scores to.
    block_idx : int
        Transformer block index.
    """

    def __init__(self, original_processor, recorder: "TeDiOPlugin",
                 block_idx: int):
        self._original = original_processor
        self._recorder = recorder
        self._block_idx = block_idx

    def __call__(self, attn, hidden_states, *args, **kwargs):
        """Run original attention and optionally record scores."""
        # Cross-attention safety net (wrap-time filtering should already
        # exclude attn2, but processors can be called flexibly).
        is_cross = kwargs.get("encoder_hidden_states") is not None or (
            len(args) > 0 and args[0] is not None
        )

        if self._recorder.should_record and not is_cross \
                and not self._recorder.probe_active:
            try:
                self._record_temporal_scores(hidden_states)
            except Exception as e:
                self._recorder.warn_once(
                    f"TeDiO: temporal score recording failed at block "
                    f"{self._block_idx}: {e} — plugin will have no effect "
                    f"on this layer."
                )

        return self._original(attn, hidden_states, *args, **kwargs)

    def _record_temporal_scores(self, hidden_states):
        """Pool tokens per latent frame and record a similarity matrix.

        The pooled cosine-similarity matrix is a cheap proxy for the
        temporal attention pattern (capturing the real attention weights
        would require reimplementing the QKV computation).
        """
        if hidden_states.dim() != 3:
            return

        seq_len = hidden_states.shape[1]
        spatial = self._recorder._spatial_per_frame
        if not spatial or spatial < 1:
            self._recorder.warn_once(
                "TeDiO: spatial_tokens_per_frame unavailable — cannot "
                "align tokens to latent frames; recording disabled."
            )
            return

        if seq_len % spatial != 0:
            self._recorder.warn_once(
                f"TeDiO: sequence length {seq_len} is not divisible by "
                f"spatial_tokens_per_frame={spatial}; recording disabled "
                f"for this layer."
            )
            return

        n_frames = seq_len // spatial
        if n_frames < 2:
            return

        # Pool spatial tokens per latent frame to get temporal features.
        # Use first batch element only (cond branch under CFG).
        D = hidden_states.shape[-1]
        h = hidden_states[:1].reshape(1, n_frames, spatial, D).mean(dim=2)

        # Cosine similarity as proxy for temporal attention scores
        h_norm = F.normalize(h.float(), dim=-1)
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))  # (1, T, T)

        self._recorder._accumulate_scores(sim.squeeze(0))


class TeDiOPlugin(InferencePlugin):
    """Temporal diagonal optimization for motion jitter suppression.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active.
    smoothness_sigma : float
        Bandwidth for the diagonal smoothness metric (default 3.0),
        in latent frames.
    correction_alpha : float
        Latent correction strength (default 0.1).
    threshold : float
        Smoothness score below which correction is applied (default 0.3).
    active_step_range : list of float
        Fraction of denoising steps during which TeDiO is active
        (default [0.15, 0.85]).
    target_layers : str or list of int
        ``"all"`` or a list of block indices to monitor.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._sigma = config.get("smoothness_sigma", 3.0)
        self._alpha = config.get("correction_alpha", 0.1)
        self._threshold = config.get("threshold", 0.3)
        self._active_range = config.get("active_step_range", [0.15, 0.85])
        self._target_layers = config.get("target_layers", "all")

        # Runtime state
        self._spatial_per_frame: Optional[int] = None
        self._gen_latent_frames: Optional[int] = None
        self._num_steps: int = 30
        self._current_scores: list = []
        self._current_rows: list = []
        self._shared: Optional[Dict[str, Any]] = None
        self.should_record: bool = False
        self._warned: set = set()

    @property
    def probe_active(self) -> bool:
        """True while a TTO plugin runs a gradient probe re-forward —
        probe activations must not contaminate the per-step average."""
        return bool(self._shared and self._shared.get("probe_active"))

    @property
    def name(self) -> str:
        return "tedio"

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
        self._num_steps = num_inference_steps
        self._current_scores = []
        self._current_rows = []
        self._shared = kwargs.get("shared")
        self._warned = set()

        # Correction must not blur context/reference latent frames.  The
        # generated frames are the LAST (num_latent - context_latent)
        # frames of the latent tensor (tail-aligned, robust to prepended
        # reference latents).  Falls back to whole-tensor smoothing when
        # the caller supplies no geometry.
        num_latent = kwargs.get("num_latent_frames")
        context_latent = kwargs.get("context_latent_frames")
        if num_latent and context_latent is not None:
            self._gen_latent_frames = max(
                int(num_latent) - int(context_latent), 0,
            )
        else:
            self._gen_latent_frames = None
        # Whether step 0 (frac 0.0) is inside the active range.
        self.should_record = (
            self._active_range[0] <= 0.0 <= self._active_range[1]
        )

        if self._spatial_per_frame is None:
            logger.warning(
                "TeDiO: caller did not supply spatial_tokens_per_frame — "
                "token/frame alignment is impossible and TeDiO will be "
                "inactive."
            )

        logger.info("TeDiO: setup (%d steps, active %.0f%%–%.0f%%, "
                    "α=%.3f, threshold=%.2f, spatial/frame=%s)",
                    num_inference_steps,
                    self._active_range[0] * 100,
                    self._active_range[1] * 100,
                    self._alpha, self._threshold,
                    self._spatial_per_frame)

    def teardown(self, pipe: Any) -> None:
        self._current_scores = []
        self.should_record = False

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Wrap self-attention processors to record temporal structure."""
        if not is_temporal_self_attention(processor_key):
            return None
        if self._target_layers != "all":
            if isinstance(self._target_layers, list):
                if block_idx not in self._target_layers:
                    return None
        return TeDiOAttnProcessor(original_processor, self, block_idx)

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate diagonal smoothness and apply correction if needed."""
        # Publish the per-frame smoothness rows accumulated this step so
        # the ug_future estimator can fuse them (free coherence channel).
        if self._current_rows and self._shared is not None:
            # An outer plugin may re-invoke attention on sub-sequences
            # (e.g. windowed branches), producing rows of mixed lengths —
            # only full-sequence rows (the longest) can be stacked.
            target_len = max(r.shape[0] for r in self._current_rows)
            full_rows = [
                r for r in self._current_rows if r.shape[0] == target_len
            ]
            rows = torch.stack(full_rows).mean(dim=0)
            self._shared["tedio/frame_smoothness"] = rows.detach()
        self._current_rows = []

        # Compute average smoothness from scores accumulated during the
        # step that just finished.  Like the rows above, only
        # full-sequence scores (the longest n_frames seen) count — window
        # sub-calls measure a different quantity.
        if self._current_scores and "latents" in callback_kwargs:
            target_len = max(n for _, n in self._current_scores)
            full_scores = [
                s for s, n in self._current_scores if n == target_len
            ]
            avg_smoothness = sum(full_scores) / len(full_scores)
            self._current_scores = []

            if avg_smoothness < self._threshold:
                # Apply temporal Gaussian smoothing correction.
                # Wan latents: (B, C, T_latent, H, W) → temporal dim 2.
                latents = callback_kwargs["latents"]
                if latents.dim() == 5:
                    # Smooth ONLY the generated (tail) latent frames —
                    # context/reference frames must stay untouched.
                    T = latents.shape[2]
                    if self._gen_latent_frames is None:
                        start = 0
                    else:
                        start = max(T - self._gen_latent_frames, 0)
                    target = latents[:, :, start:]
                    if target.shape[2] >= 3:
                        smoothed = temporal_gaussian_smooth(
                            target, sigma_t=1.0, temporal_dim=2,
                        )
                        alpha = self._effective_alpha(latents, start)
                        corrected = latents.clone()
                        corrected[:, :, start:] = (
                            (1.0 - alpha) * target + alpha * smoothed
                        )
                        callback_kwargs["latents"] = corrected

                        logger.debug(
                            "TeDiO step %d: smoothness=%.3f < %.3f → "
                            "applied correction to frames %d–%d "
                            "(α=%.3f%s)",
                            step_index, avg_smoothness, self._threshold,
                            start, T - 1, self._alpha,
                            ", per-frame gated" if torch.is_tensor(alpha)
                            else "",
                        )
                else:
                    self.warn_once(
                        f"TeDiO: unexpected latents rank "
                        f"{latents.dim()} (expected 5) — correction skipped."
                    )
        else:
            self._current_scores = []

        # Decide whether the NEXT step should record.
        next_frac = (step_index + 1) / max(self._num_steps, 1)
        self.should_record = (
            self._active_range[0] <= next_frac <= self._active_range[1]
        )

        return callback_kwargs

    def _effective_alpha(self, latents: torch.Tensor, start: int = 0):
        """Scalar alpha, or a per-frame gated alpha map when the
        ug_future estimator published one on the blackboard.

        The gate (``ug_future/frame_alpha``, values in [0, 1] per latent
        frame) concentrates smoothing on temporally-incoherent frames
        and leaves confident fast motion alone — TeDiO's known
        over-smoothing failure mode.  ``start`` slices the gate to the
        corrected (generated) frame range.
        """
        if self._shared is None:
            return self._alpha
        gate = self._shared.get("ug_future/frame_alpha")
        if not torch.is_tensor(gate) or gate.numel() != latents.shape[2]:
            return self._alpha
        gate = gate.to(device=latents.device, dtype=latents.dtype)[start:]
        return self._alpha * gate.view(1, 1, -1, 1, 1)

    def _accumulate_scores(self, scores: torch.Tensor) -> None:
        """Called by TeDiOAttnProcessor to report temporal similarity.

        Stores ``(smoothness, n_frames)`` so the per-step aggregation can
        keep only full-sequence scores — an outer plugin may re-invoke
        attention on shorter sub-sequences (e.g. windowed branches).
        """
        smoothness = compute_diagonal_smoothness(scores, sigma=self._sigma)
        self._current_scores.append((smoothness, scores.shape[-1]))
        try:
            self._current_rows.append(
                compute_row_smoothness(scores, sigma=self._sigma).detach()
            )
        except Exception:  # noqa: BLE001 — rows are optional telemetry
            pass
