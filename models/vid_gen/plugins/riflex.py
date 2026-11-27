"""
RIFLEx Plugin — RoPE Intrinsic Frequency Adjustment.

A single-frequency modification to RoPE temporal positional embeddings
that prevents motion repetition and deceleration when generating
*beyond* the model's native length.

Reference:
    Zhao et al., "RIFLEx: A Free Lunch for Length Extrapolation in
    Video Diffusion Transformers" (ICML 2025).
    Code: https://github.com/thu-ml/RIFLEx

The core idea: identify the temporal RoPE frequency index *k* (the
"intrinsic" frequency) whose period first exceeds the inference length
``L_test``, then lower it so the extrapolated positions stay within one
period:

    theta'_{k-1} = safety_factor * 2*pi / L_test

Implementation notes (Wan / diffusers specifics)
------------------------------------------------
* ``L_test`` must be measured in **latent frames** (the DiT's temporal
  axis), not pixel frames.  Wan's VAE compresses time 4x, so 81 pixel
  frames = 21 latent frames.
* Diffusers' ``WanRotaryPosEmbed`` precomputes ``self.freqs``: a complex
  table of shape ``(max_seq_len, head_dim//2)`` whose columns are the
  concatenated temporal / height / width frequency blocks:

      [ t_dim//2 | h_dim//2 | w_dim//2 ]   where h = w = 2*(head_dim//6)
                                                 t = head_dim - h - w

  Entry ``freqs[n, i] = exp(1j * n * theta_i)``.  The correct patch
  replaces **one temporal column** (all positions of frequency k-1) with
  ``exp(1j * n * theta')`` — NOT a scalar write into the table.
* When ``L_test`` does not exceed the native trained length there is
  nothing to extrapolate and the plugin skips (patching at native length
  only degrades quality).

Overhead: zero at inference time (one-time patch before denoising).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from models.vid_gen.plugins.base import InferencePlugin, iter_pipe_transformers

logger = logging.getLogger(__name__)


def find_intrinsic_frequency_index(
    dim: int,
    L_test: int,
    theta: float = 10000.0,
) -> int:
    """Find the RoPE frequency index *k* where the period first exceeds
    the inference length.

    Parameters
    ----------
    dim : int
        RoPE dimension of the **temporal axis** (``t_dim``, not the full
        head dim).
    L_test : int
        Number of latent frames at inference.
    theta : float
        RoPE base frequency (default 10000).

    Returns
    -------
    int
        1-indexed frequency index *k* (use column ``k-1`` to patch).
    """
    half_dim = dim // 2
    for i in range(half_dim):
        freq = 1.0 / (theta ** (2 * i / dim))
        period = 2 * math.pi / freq
        if period > L_test:
            return i + 1  # 1-indexed
    # All frequencies have periods <= L_test — no extrapolation needed
    return half_dim


def compute_patched_frequency(
    L_test: int,
    safety_factor: float = 0.9,
) -> float:
    """Compute the patched angular frequency for the intrinsic index.

    Returns theta' such that ``theta' * L_test = safety_factor * 2*pi``,
    i.e. the extrapolated positions cover at most ``safety_factor`` of
    one full rotation.
    """
    return safety_factor * 2 * math.pi / L_test


def infer_wan_axis_dims(head_dim: int) -> Tuple[int, int, int]:
    """Split a Wan attention head dim into (t_dim, h_dim, w_dim).

    Mirrors diffusers' ``WanRotaryPosEmbed``:
        h_dim = w_dim = 2 * (head_dim // 6)
        t_dim = head_dim - h_dim - w_dim
    """
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    return t_dim, h_dim, w_dim


def patch_complex_freqs_table(
    freqs: torch.Tensor,
    t_dim: int,
    k: int,
    new_freq: float,
) -> torch.Tensor:
    """Patch temporal column ``k-1`` of a complex Wan RoPE table in place.

    Parameters
    ----------
    freqs : torch.Tensor
        Complex tensor of shape ``(max_seq_len, total_half_dim)`` where
        the first ``t_dim // 2`` columns are the temporal block.
    t_dim : int
        Temporal axis dimension (full, not half).
    k : int
        1-indexed intrinsic frequency index within the temporal block.
    new_freq : float
        Replacement angular frequency theta'.

    Returns
    -------
    torch.Tensor
        The original column (clone), for restoration.
    """
    col = k - 1
    if col < 0 or col >= t_dim // 2 or col >= freqs.shape[-1]:
        raise ValueError(
            f"RIFLEx: column {col} out of temporal block range "
            f"(t_dim//2={t_dim // 2}, table width={freqs.shape[-1]})"
        )

    original_col = freqs[:, col].clone()

    positions = torch.arange(
        freqs.shape[0], device=freqs.device, dtype=torch.float64,
    )
    angles = positions * new_freq
    patched = torch.polar(torch.ones_like(angles), angles)
    freqs[:, col] = patched.to(freqs.dtype)

    return original_col


class RIFLExPlugin(InferencePlugin):
    """RoPE intrinsic-frequency adjustment for temporal length extrapolation.

    Only activates when the requested latent length exceeds the model's
    native latent length — at or below native length the model is not
    extrapolating and the patch would only hurt.

    Configuration
    -------------
    enabled : bool
        Whether this plugin is active.
    k : int or "auto"
        Intrinsic frequency index (1-indexed, within the temporal RoPE
        block). ``"auto"`` detects it from the temporal dimension.
    safety_factor : float
        Multiplicative safety margin (default 0.9). Keeps extrapolated
        positions below 90% of a full period.
    native_latent_frames : int, optional
        Override for the model's native latent length. When absent, the
        value supplied by the caller via ``setup(native_num_latent_frames=…)``
        is used (21 for Wan at 81 frames).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._k = config.get("k", "auto")
        self._safety_factor = config.get("safety_factor", 0.9)
        self._native_override = config.get("native_latent_frames")

        # Patch state (for restoration) — one record per patched RoPE
        # module: {"module", "attr", "saved"}.  Two-stage pipelines have
        # a RoPE table per transformer; each is patched and restored.
        self._patches: List[Dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "riflex"

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        """Patch each transformer's temporal RoPE frequencies (if extrapolating)."""
        transformers = list(iter_pipe_transformers(pipe))
        if not transformers:
            logger.warning("RIFLEx: no transformer found on pipeline, "
                           "skipping RoPE patch.")
            return

        # --- Determine latent-frame lengths -----------------------------
        L_test = kwargs.get("num_latent_frames")
        if L_test is None:
            # Wan VAE temporal stride is 4 — best-effort fallback.
            L_test = (num_frames - 1) // 4 + 1
            logger.warning(
                "RIFLEx: num_latent_frames not provided; inferred %d "
                "from %d pixel frames (assuming 4x temporal VAE).",
                L_test, num_frames,
            )

        native = self._native_override
        if native is None:
            native = kwargs.get("native_num_latent_frames")

        if native is not None and L_test <= native:
            logger.info(
                "RIFLEx: L_test=%d latent frames <= native %d — no "
                "extrapolation, skipping patch.",
                L_test, native,
            )
            return

        # Two-stage pipelines have one RoPE table per transformer — patch
        # every one so extrapolation holds after the model switch.
        patched_rope_ids = set()
        for attr, transformer in transformers:
            self._patch_one_transformer(
                attr, transformer, L_test, patched_rope_ids,
            )

    def _patch_one_transformer(
        self,
        label: str,
        transformer: Any,
        L_test: int,
        patched_rope_ids: set,
    ) -> None:
        """Locate and patch one transformer's RoPE table."""
        rope_module = self._find_rope_module(transformer)
        if rope_module is None:
            logger.warning("RIFLEx: could not locate RoPE module in %s, "
                           "skipping.", label)
            return
        if id(rope_module) in patched_rope_ids:
            return  # shared RoPE module — already patched
        patched_rope_ids.add(id(rope_module))

        head_dim = self._find_head_dim(transformer, rope_module)
        if head_dim is None:
            logger.warning("RIFLEx: could not determine attention head "
                           "dim for %s, skipping.", label)
            return

        t_dim, _, _ = infer_wan_axis_dims(head_dim)

        # --- Determine k -------------------------------------------------
        if self._k == "auto":
            theta = float(getattr(rope_module, "theta", 10000.0))
            k = find_intrinsic_frequency_index(t_dim, L_test, theta)
            logger.info("RIFLEx: auto-detected k=%d for %s (t_dim=%d, "
                        "L_test=%d latent frames)", k, label, t_dim, L_test)
        else:
            k = int(self._k)

        if k < 1 or k > t_dim // 2:
            logger.warning("RIFLEx: k=%d outside temporal block "
                           "(t_dim//2=%d) for %s, skipping.",
                           k, t_dim // 2, label)
            return

        new_freq = compute_patched_frequency(L_test, self._safety_factor)

        # --- Apply the patch (layout-dependent) --------------------------
        freqs = getattr(rope_module, "freqs", None)
        if isinstance(freqs, torch.Tensor) and freqs.is_complex() \
                and freqs.dim() == 2:
            saved = patch_complex_freqs_table(freqs.data, t_dim, k, new_freq)
            self._patches.append({
                "module": rope_module,
                "attr": "freqs",
                "saved": {k - 1: saved},
            })
            logger.info(
                "RIFLEx: patched temporal freq column %d of %s's complex "
                "RoPE table (theta'=%.6f, L_test=%d, safety=%.2f)",
                k - 1, label, new_freq, L_test, self._safety_factor,
            )
            return

        # Real cos/sin layout (newer diffusers builds)
        freqs_cos = getattr(rope_module, "freqs_cos", None)
        freqs_sin = getattr(rope_module, "freqs_sin", None)
        if isinstance(freqs_cos, torch.Tensor) \
                and isinstance(freqs_sin, torch.Tensor):
            self._patch_real_tables(
                rope_module, freqs_cos, freqs_sin, head_dim, t_dim, k,
                new_freq, L_test, label,
            )
            return

        logger.warning(
            "RIFLEx: unrecognised RoPE layout on %s of %s (no complex "
            "'freqs' 2D table, no 'freqs_cos'/'freqs_sin') — skipping "
            "patch rather than risking corruption.",
            type(rope_module).__name__, label,
        )

    def _patch_real_tables(
        self,
        rope_module: Any,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        head_dim: int,
        t_dim: int,
        k: int,
        new_freq: float,
        L_test: int,
        label: str = "transformer",
    ) -> None:
        """Patch cos/sin RoPE tables.

        Two known layouts:
        - width == head_dim: each frequency occupies two interleaved
          columns (repeat_interleave layout) → patch columns 2(k-1), 2(k-1)+1.
        - width == head_dim // 2: one column per frequency → patch k-1.
        """
        width = freqs_cos.shape[-1]
        if width == head_dim:
            cols = [2 * (k - 1), 2 * (k - 1) + 1]
        elif width == head_dim // 2:
            cols = [k - 1]
        else:
            logger.warning(
                "RIFLEx: cos/sin table width %d matches neither head_dim=%d "
                "nor head_dim//2 — skipping patch.", width, head_dim,
            )
            return

        t_block_width = t_dim if width == head_dim else t_dim // 2
        if any(c >= t_block_width for c in cols):
            logger.warning("RIFLEx: k=%d falls outside the temporal block "
                           "of the cos/sin table, skipping.", k)
            return

        positions = torch.arange(
            freqs_cos.shape[0], device=freqs_cos.device, dtype=torch.float64,
        )
        angles = positions * new_freq

        saved: Dict[int, torch.Tensor] = {}
        for c in cols:
            # Save (cos, sin) as a stacked tensor for restoration.
            saved[c] = torch.stack(
                [freqs_cos[:, c].clone(), freqs_sin[:, c].clone()],
            )
            freqs_cos.data[:, c] = angles.cos().to(freqs_cos.dtype)
            freqs_sin.data[:, c] = angles.sin().to(freqs_sin.dtype)

        self._patches.append({
            "module": rope_module,
            "attr": "freqs_cos_sin",
            "saved": saved,
        })
        logger.info(
            "RIFLEx: patched temporal freq column(s) %s of %s's cos/sin "
            "RoPE tables (theta'=%.6f, L_test=%d)",
            cols, label, new_freq, L_test,
        )

    def teardown(self, pipe: Any) -> None:
        """Restore original RoPE frequency columns on every patched module."""
        try:
            for patch in reversed(self._patches):
                module = patch["module"]
                if patch["attr"] == "freqs":
                    freqs = getattr(module, "freqs", None)
                    if freqs is not None:
                        for col, saved in patch["saved"].items():
                            freqs.data[:, col] = saved
                elif patch["attr"] == "freqs_cos_sin":
                    freqs_cos = getattr(module, "freqs_cos", None)
                    freqs_sin = getattr(module, "freqs_sin", None)
                    for col, saved in patch["saved"].items():
                        if freqs_cos is not None:
                            freqs_cos.data[:, col] = saved[0]
                        if freqs_sin is not None:
                            freqs_sin.data[:, col] = saved[1]
            if self._patches:
                logger.debug("RIFLEx: restored original RoPE frequencies "
                             "on %d module(s).", len(self._patches))
        finally:
            self._patches = []

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _find_rope_module(transformer: Any) -> Optional[Any]:
        """Locate the RoPE module within the transformer.

        Searches common attribute names used by Wan and other DiTs.
        """
        for attr in ("rope", "rotary_emb", "rope_embed"):
            module = getattr(transformer, attr, None)
            if module is not None:
                return module

        # Walk named_modules for RoPE-like classes
        for name, module in transformer.named_modules():
            cls_name = type(module).__name__.lower()
            if "rope" in cls_name or "rotary" in cls_name:
                return module

        return None

    @staticmethod
    def _find_head_dim(transformer: Any, rope_module: Any) -> Optional[int]:
        """Determine the attention head dimension."""
        # WanRotaryPosEmbed stores it directly.
        for attr in ("attention_head_dim", "head_dim", "dim"):
            val = getattr(rope_module, attr, None)
            if isinstance(val, int) and val > 0:
                return val

        config = getattr(transformer, "config", None)
        if config is not None:
            val = getattr(config, "attention_head_dim", None)
            if isinstance(val, int) and val > 0:
                return val

        return None
