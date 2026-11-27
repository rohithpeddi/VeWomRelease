"""
UGFuture Plugin — model-intrinsic Uncertainty-Guided future generation.

Constructs per-region uncertainty maps from signals the frozen Wan DiT
already produces during denoising (no VLM / text-side confidence, no
extra forwards), and optionally uses them to guide generation.  The goal
is character/scene-consistent futures that still respect legitimate
motion dynamics: consistency pressure is applied where the model is
*unstable*, never merely where the future is *diverse*.

Uncertainty signals (all free — computed from tensors captured by a
transformer pre/post-hook pair around the two sequential CFG forwards):

1. **CFG-delta conflict** ``E_t = ||v_cond - v_uncond||^2`` per latent
   location, mean-normalized per step so the map is comparable across
   sigmas.  Measures text-vs-video-prior *conditioning conflict*
   (cf. SAMG, "Delta Score Matters", 2026; S-CFG, CVPR 2024).
2. **x0-trajectory self-consistency** — the flow-matching clean estimate
   ``x0_hat = x_t - sigma_t * v_hat`` is reconstructed every step and
   its running variance (Welford) is accumulated over the LATE denoising
   window: late churn = the trajectory has not settled (*trajectory
   instability*, the quantity Restart Sampling contracts).
3. **Temporal-coherence deficit** — TeDiO's per-frame band-diagonal
   rows, read from the shared blackboard when TeDiO is enabled
   (``tedio/frame_smoothness``); zero extra compute.

Signals 2+3 are rank-normalized over the generated region and fused
into an accumulated map ``U``; signal 1 is kept separate as a per-step
conflict map ``C`` because its consumer differs.

Published on the PluginStack blackboard every step:

- ``ug_future/U``            — fused (T, H, W) uncertainty map (fp32)
- ``ug_future/C_map``        — EMA CFG-conflict map (T, H, W)
- ``ug_future/frame_U``      — per-latent-frame fused uncertainty (T,)
- ``ug_future/frame_alpha``  — per-frame gate in [0, 1] for consumers
  (guide mode only; TeDiO uses it to scale its correction per frame,
  so confident fast motion is never smoothed)

Guide-mode actuators (each individually togglable):

- **tedio_gating** — publish ``frame_alpha`` (TeDiO consumes it).
  Driven by the temporal components of U: smoothing is the right
  medicine only for temporal incoherence.
- **cfg_rescale** — per-region effective guidance scale.  The pipeline
  computes ``u + g (c - u)`` with fixed g; rewriting the uncond branch
  output as ``u' = [u (1 - O) + (O - g) c] / (1 - g)`` yields an
  elementwise effective scale ``O``.  High-conflict regions get a
  *lower* scale (SAMG's inverted mapping — protects structure), bounded
  by ``omega_min/omega_max`` ratios of g.  Driven by ``C`` only —
  conflict is the one signal whose fix is the text/prior balance.

Diagnose mode captures and dumps everything (npz per chunk) without
touching the generation — run it first and check the three validation
gates (artifact correlation, seed invariance, motion false positives)
before enabling guide mode.  See GENERATION_PLUGINS.md §UGFuture.

Central risk this plugin is designed around: post-PNR futures are
SUPPOSED to be uncertain — motion diversity is signal, not error.
Hence per-frame (not per-token) TeDiO gating, conflict-only CFG
rescaling, and no mechanism that locks high-frequency content.

Requires sequential CFG branches (default diffusers Wan pipelines) and
a flow-matching scheduler exposing ``sigmas``.  Batched CFG or a
missing sigma table deactivate the plugin with one warning.

Overhead: ~1% (elementwise ops on latent-sized tensors; two fp32
Welford buffers ≈ 17 MB).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import torch

from models.vid_gen.plugins.base import (
    InferencePlugin, iter_pipe_transformers,
)

logger = logging.getLogger(__name__)


def _average_quantile_ranks(sel: torch.Tensor) -> torch.Tensor:
    """Quantile ranks in [0, 1] with ties sharing their AVERAGE rank.

    Tie-awareness matters: naive argsort ranking assigns distinct ranks
    to identical values, manufacturing an artificial gradient from a
    constant input.  A constant tensor maps to a neutral all-0.5 map.
    """
    n = sel.numel()
    uniq, inverse, counts = torch.unique(
        sel, return_inverse=True, return_counts=True,
    )
    if uniq.numel() < 2:
        return torch.full_like(sel, 0.5)

    order = sel.argsort()
    positions = torch.empty_like(sel)
    positions[order] = torch.arange(
        n, device=sel.device, dtype=sel.dtype,
    )
    # Average sorted position per unique value → tied entries share it.
    sums = torch.zeros(
        uniq.numel(), device=sel.device, dtype=sel.dtype,
    ).scatter_add_(0, inverse, positions)
    avg_position = sums / counts.to(sel.dtype)
    return avg_position[inverse] / (n - 1)


def rank_normalize(
    values: torch.Tensor, mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map values to tie-aware quantile ranks in [0, 1] (masked -> 0).

    Rank (not z-score) normalization: the raw uncertainty statistics are
    heavy-tailed and on incomparable scales; ranks make them fusable.
    Ties share their average rank, so a constant input yields a flat
    (neutral 0.5) map rather than an artificial gradient.

    Parameters
    ----------
    values : torch.Tensor
        Any shape; ranked over the (masked) flattened entries.
    mask : torch.Tensor, optional
        Boolean tensor broadcastable to ``values`` — entries outside the
        mask get rank 0 and do not influence the ranking.
    """
    flat = values.float().flatten()
    if mask is not None:
        mflat = mask.expand_as(values).flatten()
        idx = torch.nonzero(mflat, as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            return torch.zeros_like(values, dtype=torch.float32)
        out = torch.zeros_like(flat)
        out[idx] = _average_quantile_ranks(flat[idx])
        return out.view_as(values)
    return _average_quantile_ranks(flat).view_as(values)


class _Welford:
    """Running mean/variance over steps for a fixed-shape tensor."""

    def __init__(self):
        self.n = 0
        self.mean: Optional[torch.Tensor] = None
        self.m2: Optional[torch.Tensor] = None

    def update(self, x: torch.Tensor) -> None:
        x = x.float()
        if self.mean is None:
            self.mean = torch.zeros_like(x)
            self.m2 = torch.zeros_like(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def variance(self) -> Optional[torch.Tensor]:
        if self.mean is None or self.n < 2:
            return None
        return self.m2 / (self.n - 1)


class UGFuturePlugin(InferencePlugin):
    """Model-intrinsic uncertainty estimation + guidance.

    Configuration
    -------------
    enabled : bool
    mode : str
        ``"diagnose"`` (estimate + dump, no influence on generation) or
        ``"guide"`` (also drive the enabled actuators).  Run diagnose
        first.
    cfg_rescale : bool
        Guide-mode actuator: per-region effective CFG scale from the
        conflict map (default false — enable after diagnosis).
    omega_min, omega_max : float
        Bounds on the effective-scale ratio ``O / g`` (defaults
        0.6 / 1.2).
    tedio_gating : bool
        Guide-mode actuator: publish the per-frame ``frame_alpha`` gate
        for TeDiO (default true; a no-op unless TeDiO is enabled).
    conflict_step_range : list of float
        Step-fraction window for conflict accumulation
        (default [0.1, 0.9]).
    xhat_var_step_range : list of float
        LATE window for x0-variance accumulation (default [0.4, 0.95]) —
        early x0 churn is denoising working, not uncertainty.
    conflict_ema : float
        EMA factor for the conflict map (default 0.7).
    w_xhat, w_tedio : float
        Fusion weights for the accumulated map U (defaults 0.6 / 0.4;
        renormalized when TeDiO rows are unavailable).
    cfg_scale_fallback : float
        Guidance scale when the pipeline does not expose it
        (default 5.0).
    cfg_branch : str
        ``"first"`` (Wan: cond branch first) or ``"last"``.
    diagnostic_dir : str
        Diagnose-mode dump directory
        (default ``outputs/ug_future_diagnostics``).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._mode = str(config.get("mode", "diagnose")).lower()
        self._cfg_rescale = bool(config.get("cfg_rescale", False))
        self._omega_min = float(config.get("omega_min", 0.6))
        self._omega_max = float(config.get("omega_max", 1.2))
        self._tedio_gating = bool(config.get("tedio_gating", True))
        self._conflict_range = config.get("conflict_step_range", [0.1, 0.9])
        self._xhat_range = config.get("xhat_var_step_range", [0.4, 0.95])
        self._conflict_ema = float(config.get("conflict_ema", 0.7))
        self._w_xhat = float(config.get("w_xhat", 0.6))
        self._w_tedio = float(config.get("w_tedio", 0.4))
        self._g_fallback = float(config.get("cfg_scale_fallback", 5.0))
        self._cfg_branch = str(config.get("cfg_branch", "first"))
        self._diag_dir = config.get(
            "diagnostic_dir", "outputs/ug_future_diagnostics",
        )

        # Runtime state (reset per chunk in setup)
        self._active = False
        self._shared: Optional[Dict[str, Any]] = None
        self._num_steps: int = 30
        self._chunk_idx: int = 0
        self.num_latent_frames: Optional[int] = None
        self.context_latent_frames: Optional[int] = None
        self._hook_handles: List[Any] = []
        self._calls_this_step: int = 0
        self._x_t: Optional[torch.Tensor] = None
        self._v_cond: Optional[torch.Tensor] = None
        self._v_uncond: Optional[torch.Tensor] = None
        self._conflict_map: Optional[torch.Tensor] = None   # (T, H, W)
        self._omega_map: Optional[torch.Tensor] = None      # (1,1,T,H,W)
        self._xhat_welford = _Welford()
        self._diag_records: List[Dict[str, Any]] = []
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "ug_future"

    def warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)
        else:
            logger.debug(message)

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
        self._chunk_idx = chunk_idx
        self._active = False
        self._shared = kwargs.get("shared")
        self.num_latent_frames = kwargs.get("num_latent_frames")
        self.context_latent_frames = kwargs.get("context_latent_frames")
        self._calls_this_step = 0
        self._x_t = None
        self._v_cond = None
        self._v_uncond = None
        self._conflict_map = None
        self._omega_map = None
        self._xhat_welford = _Welford()
        self._diag_records = []
        self._warned = set()

        if self._mode not in ("diagnose", "guide"):
            self.warn_once(
                f"UGFuture: unknown mode {self._mode!r} — plugin inactive."
            )
            return
        if self.num_latent_frames is None:
            self.warn_once(
                "UGFuture: num_latent_frames unavailable — plugin inactive."
            )
            return
        transformers = list(iter_pipe_transformers(pipe))
        if not transformers:
            self.warn_once("UGFuture: no transformer — plugin inactive.")
            return
        scheduler = getattr(pipe, "scheduler", None)
        if getattr(scheduler, "sigmas", None) is None:
            self.warn_once(
                "UGFuture: scheduler exposes no flow-matching sigmas — "
                "x0-variance signal unavailable; plugin inactive."
            )
            return

        # Hook every active transformer — on a two-stage pipeline each
        # step runs on exactly one of them, so the per-step call
        # counting is unaffected.
        for _, transformer in transformers:
            try:
                self._hook_handles.append(
                    transformer.register_forward_pre_hook(
                        self._pre_hook, with_kwargs=True,
                    )
                )
            except TypeError:
                self.warn_once(
                    "UGFuture: torch build lacks with_kwargs forward "
                    "pre-hooks — plugin inactive."
                )
                self._remove_hooks()
                return
            self._hook_handles.append(
                transformer.register_forward_hook(self._post_hook)
            )

        self._active = True
        logger.info(
            "UGFuture: setup ok (mode=%s, cfg_rescale=%s, tedio_gating=%s, "
            "chunk=%d, gen latent frames %s..%s)",
            self._mode, self._cfg_rescale, self._tedio_gating, chunk_idx,
            self.context_latent_frames, self.num_latent_frames,
        )

    def _remove_hooks(self) -> None:
        for handle in self._hook_handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._hook_handles = []

    def teardown(self, pipe: Any) -> None:
        self._remove_hooks()
        if self._mode == "diagnose" and self._diag_records:
            try:
                self._flush_diagnostics()
            except Exception as e:  # noqa: BLE001
                logger.warning("UGFuture: diagnostic flush failed: %s", e)
        self._x_t = None
        self._v_cond = None
        self._v_uncond = None
        self._diag_records = []
        self._active = False

    # ------------------------------------------------------------------
    # Transformer hooks — raw pre-plugin-edit tensor capture
    # ------------------------------------------------------------------

    def _probe_in_progress(self) -> bool:
        """A TTO plugin (intent_align / memalign) is running a gradient
        probe re-forward — its transformer calls are not main-forward
        CFG branches and must not be counted or captured."""
        return bool(self._shared and self._shared.get("probe_active"))

    def _pre_hook(self, module, args, kwargs):
        if not self._active or self._probe_in_progress():
            return None
        self._calls_this_step += 1
        hidden = kwargs.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        if not torch.is_tensor(hidden) or hidden.dim() != 5:
            return None
        if hidden.shape[0] != 1:
            # Batched CFG (or multi-sample batch): per-branch capture is
            # ambiguous — deactivate rather than mis-attribute.
            self.warn_once(
                "UGFuture: non-unit transformer batch detected — "
                "sequential single-sample CFG required; plugin inactive."
            )
            self._active = False
            return None
        if self._is_cond_call():
            self._x_t = hidden.detach().clone()
        return None

    def _post_hook(self, module, args, kwargs, output=None):
        # torch calls post-hooks as (module, args, output) without
        # with_kwargs; normalize both signatures.
        if output is None:
            output = kwargs
        if not self._active or self._probe_in_progress():
            return None

        v = output[0] if isinstance(output, tuple) else \
            getattr(output, "sample", output)
        if not torch.is_tensor(v) or v.dim() != 5:
            return None

        if self._is_cond_call():
            self._v_cond = v.detach().clone()
            return None

        # Uncond branch: capture, then (optionally) rewrite for the
        # per-region CFG rescale — compute-first, rewrite-second.
        self._v_uncond = v.detach().clone()
        if (
            self._mode == "guide"
            and self._cfg_rescale
            and self._omega_map is not None
            and self._v_cond is not None
            and self._v_cond.shape == v.shape
        ):
            new_u = self._rescaled_uncond(v)
            if new_u is not None:
                if isinstance(output, tuple):
                    return (new_u,) + tuple(output[1:])
                if hasattr(output, "sample"):
                    output.sample = new_u
                    return output
        return None

    def _is_cond_call(self) -> bool:
        if self._cfg_branch == "last":
            return self._calls_this_step >= 2
        return self._calls_this_step == 1

    def _rescaled_uncond(self, u: torch.Tensor) -> Optional[torch.Tensor]:
        """Rewrite the uncond prediction so the pipeline's fixed
        ``u + g (c - u)`` combination realizes a per-region scale O."""
        g = self._guidance_scale()
        if g is None or abs(g - 1.0) < 1e-3:
            return None
        c = self._v_cond
        omega = self._omega_map.to(device=u.device, dtype=torch.float32)
        u32, c32 = u.float(), c.float()
        new_u = (u32 * (1.0 - omega) + (omega - g) * c32) / (1.0 - g)
        return new_u.to(u.dtype)

    def _guidance_scale(self) -> Optional[float]:
        pipe = getattr(self, "_pipe_ref", None)
        for attr in ("guidance_scale", "_guidance_scale"):
            val = getattr(pipe, attr, None) if pipe is not None else None
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        return self._g_fallback

    # ------------------------------------------------------------------
    # Step callback — statistics, fusion, publishing
    # ------------------------------------------------------------------

    def _gen_frame_mask(self, T: int, device) -> torch.Tensor:
        mask = torch.zeros(T, dtype=torch.bool, device=device)
        offset = max(T - int(self.num_latent_frames or T), 0)
        g0 = offset + int(self.context_latent_frames or 0)
        if g0 < T:
            mask[g0:] = True
        return mask

    def _in_range(self, step_index: int, rng: List[float]) -> bool:
        frac = step_index / max(self._num_steps, 1)
        return rng[0] <= frac <= rng[1]

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self._active:
            return callback_kwargs
        self._pipe_ref = pipe
        try:
            self._accumulate(pipe, step_index)
        except Exception as e:  # noqa: BLE001 — estimation must not crash
            self.warn_once(f"UGFuture: estimation failed: {e} — "
                           f"step skipped.")
        finally:
            self._x_t = None
            self._v_cond = None
            self._v_uncond = None
            self._calls_this_step = 0
        return callback_kwargs

    def _accumulate(self, pipe: Any, step_index: int) -> None:
        if self._v_cond is None or self._v_uncond is None:
            if self._calls_this_step == 1:
                self.warn_once(
                    "UGFuture: only one transformer call per step "
                    "(CFG disabled?) — conflict signal unavailable."
                )
            return
        if self._v_cond.shape != self._v_uncond.shape:
            return

        vc, vu = self._v_cond.float(), self._v_uncond.float()
        T = vc.shape[2]
        gen_mask = self._gen_frame_mask(T, vc.device)

        # ---- Signal 1: CFG-delta conflict, per-step mean-normalized ----
        energy = (vc - vu).pow(2).mean(dim=1).squeeze(0)      # (T, H, W)
        if bool(gen_mask.any()):
            norm = energy[gen_mask].mean() + 1e-12
        else:
            norm = energy.mean() + 1e-12
        conflict_t = energy / norm
        if self._in_range(step_index, self._conflict_range):
            if self._conflict_map is None:
                self._conflict_map = conflict_t
            else:
                a = self._conflict_ema
                self._conflict_map = a * self._conflict_map \
                    + (1.0 - a) * conflict_t

        # ---- Signal 2: x0-trajectory variance (late window) ----
        if self._x_t is not None \
                and self._in_range(step_index, self._xhat_range):
            sigmas = getattr(pipe.scheduler, "sigmas", None)
            if sigmas is not None and step_index < len(sigmas):
                sigma_t = float(sigmas[step_index])
                g = self._guidance_scale() or self._g_fallback
                v_hat = vu + g * (vc - vu)
                x0_hat = self._x_t.float() - sigma_t * v_hat
                self._xhat_welford.update(x0_hat.squeeze(0))  # (C,T,H,W)

        # ---- Fusion + publishing ----
        xhat_var = self._xhat_welford.variance()              # (C,T,H,W)
        U = None
        if xhat_var is not None:
            U = rank_normalize(
                xhat_var.mean(dim=0),                          # (T, H, W)
                mask=gen_mask.view(-1, 1, 1),
            )
        frame_U = self._fuse_frame_uncertainty(U, xhat_var, gen_mask, T)

        if self._shared is not None:
            if self._conflict_map is not None:
                self._shared["ug_future/C_map"] = self._conflict_map
            if U is not None:
                self._shared["ug_future/U"] = U
            if frame_U is not None:
                self._shared["ug_future/frame_U"] = frame_U
                if self._mode == "guide" and self._tedio_gating:
                    alpha = rank_normalize(frame_U, mask=gen_mask)
                    alpha = alpha * gen_mask.float()
                    self._shared["ug_future/frame_alpha"] = alpha

        # ---- Omega map for next step's CFG rescale (guide mode) ----
        if self._mode == "guide" and self._cfg_rescale \
                and self._conflict_map is not None:
            g = self._guidance_scale() or self._g_fallback
            rank_c = rank_normalize(
                self._conflict_map, mask=gen_mask.view(-1, 1, 1),
            )
            # Inverted mapping: high conflict -> LOWER effective scale.
            ratio = self._omega_max \
                - (self._omega_max - self._omega_min) * rank_c
            omega = g * ratio
            # Context frames keep the pipeline's scale untouched.
            keep = (~gen_mask).view(-1, 1, 1).float()
            omega = omega * (1.0 - keep) + g * keep
            self._omega_map = omega.view(1, 1, *omega.shape)

        # ---- Diagnostics ----
        if self._mode == "diagnose":
            rec = {
                "step": step_index,
                "conflict_frames": conflict_t.mean(dim=(1, 2))
                .to(torch.float16).cpu(),
            }
            if frame_U is not None:
                rec["frame_U"] = frame_U.to(torch.float16).cpu()
            self._diag_records.append(rec)

    def _fuse_frame_uncertainty(
        self,
        U: Optional[torch.Tensor],
        xhat_var: Optional[torch.Tensor],
        gen_mask: torch.Tensor,
        T: int,
    ) -> Optional[torch.Tensor]:
        """Fuse per-frame x0-variance with TeDiO's coherence deficit."""
        parts, weights = [], []
        if xhat_var is not None:
            per_frame = xhat_var.mean(dim=(0, 2, 3))          # (T,)
            parts.append(rank_normalize(per_frame, mask=gen_mask))
            weights.append(self._w_xhat)
        tedio_rows = None
        if self._shared is not None:
            tedio_rows = self._shared.get("tedio/frame_smoothness")
        if torch.is_tensor(tedio_rows) and tedio_rows.numel() == T:
            deficit = 1.0 - tedio_rows.float().to(gen_mask.device)
            parts.append(rank_normalize(deficit, mask=gen_mask))
            weights.append(self._w_tedio)
        if not parts:
            return None
        total = sum(weights)
        if total <= 0:
            return None
        fused = sum(w / total * p for w, p in zip(weights, parts))
        return fused

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _flush_diagnostics(self) -> None:
        import numpy as np

        os.makedirs(self._diag_dir, exist_ok=True)
        stem = f"ug_future_chunk{self._chunk_idx:03d}"

        steps = np.asarray([r["step"] for r in self._diag_records])
        conflict = np.stack([
            r["conflict_frames"].numpy() for r in self._diag_records
        ])
        arrays: Dict[str, Any] = {"steps": steps, "conflict_frames": conflict}
        frame_u = [r["frame_U"].numpy() for r in self._diag_records
                   if "frame_U" in r]
        if frame_u:
            arrays["frame_U"] = np.stack(frame_u)
        if self._conflict_map is not None:
            arrays["conflict_map"] = (
                self._conflict_map.to(torch.float16).cpu().numpy()
            )
        xhat_var = self._xhat_welford.variance()
        if xhat_var is not None:
            arrays["xhat_var_map"] = (
                xhat_var.mean(dim=0).to(torch.float16).cpu().numpy()
            )

        npz_path = os.path.join(self._diag_dir, f"{stem}.npz")
        np.savez_compressed(npz_path, **arrays)
        meta = {
            "chunk_idx": self._chunk_idx,
            "mode": self._mode,
            "num_latent_frames": self.num_latent_frames,
            "context_latent_frames": self.context_latent_frames,
            "n_records": int(len(self._diag_records)),
            "xhat_welford_n": self._xhat_welford.n,
        }
        with open(
            os.path.join(self._diag_dir, f"{stem}.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(meta, f, indent=2)
        logger.info(
            "UGFuture: wrote %d diagnostic records → %s",
            len(self._diag_records), npz_path,
        )
