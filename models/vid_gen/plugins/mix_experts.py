"""
MixExperts Plugin — diverse multi-future sampling ("mixture of future
experts").

Training-free, inference-time diversification for MULTI-FUTURE
anticipation: when several futures are generated for the same context
(batched samples or separate branch runs), each sample should commit to
a *distinct* plausible future instead of collapsing onto the modal one.
Two independent mechanisms, both restricted to the generated region so
the shared real context is never perturbed:

1. **Particle-guidance repulsion** (batch mode, ``B >= 2``).  When the
   pipeline denoises N latents for the same conditioning
   (``num_videos_per_prompt=N``), an RBF repulsion step is added after
   each scheduler step so the N trajectories spread over distinct modes:

       x_i  <-  x_i + eta_t * sum_{j!=i} k(x_i, x_j) * (x_i - x_j) / h^2

   with ``k(x,y) = exp(-||x-y||^2 / (2 h^2))`` computed over the
   generated latent frames only.  This is the fixed-potential variant of
   Corso et al., "Particle Guidance: non-I.I.D. Diverse Sampling with
   Diffusion Models" (ICLR 2024).  The push is RMS-normalized (so
   ``repulsion_strength`` is in latent units) and annealed to zero over
   the active step range — diversity is decided early, late repulsion
   only adds artifacts.

2. **CADS condition annealing** (any batch size, incl. ``B == 1`` branch
   runs).  Scheduled Gaussian corruption of ``prompt_embeds`` during the
   earliest denoising steps counters CFG-induced mode collapse across
   seeds (Sadat et al., "CADS: Unleashing the Diversity of Diffusion
   Models through Condition-Annealed Sampling", ICLR 2024).  Corruption
   is always re-derived from the *original* embeddings (never
   compounded) and the originals are restored exactly once the anneal
   window ends.  Requires a diffusers build whose Wan pipeline accepts
   ``prompt_embeds`` as a callback tensor input; silently skipped (with
   one warning) otherwise.

Character consistency across the resulting futures is NOT this plugin's
job — it composes with the identity machinery (VACE ``reference_images``
and BachVid's cross-chunk cache): identity anchors pin *who*, MixExperts
spreads *what happens*.

Known limitation (pipeline, not plugin): diffusers' ``WanVACEPipeline``
accepts a single conditioning video per call, replicated across the
batch — batched repulsion therefore only applies while all futures share
identical context (in the chunked driver: chunk 0).  After the branches'
contexts diverge, run them as separate calls and rely on CADS + per-
branch seeds/prompts.

Overhead: ~0% (a few elementwise ops on latent-sized tensors per step).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from models.vid_gen.plugins.base import InferencePlugin

logger = logging.getLogger(__name__)


def rbf_repulsion_push(
    x: torch.Tensor,
    bandwidth: Optional[float] = None,
) -> torch.Tensor:
    """Pairwise RBF repulsion direction for a set of particles.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, N)`` — one flattened particle per row (``B >= 2``).
    bandwidth : float, optional
        RBF bandwidth ``h``.  When None, the median heuristic is used:
        ``h^2 = median(pairwise sq. distances) / log(B)`` (the standard
        SVGD/particle-guidance choice — adapts to the latent scale).

    Returns
    -------
    torch.Tensor
        ``(B, N)`` push directions: the negative gradient of the summed
        RBF potential, i.e. the direction that moves particles apart.
        Zero when all particles coincide.
    """
    B = x.shape[0]
    if B < 2:
        return torch.zeros_like(x)

    x = x.float()
    # Gram-matrix distances — O(B²) memory instead of the O(B²·N) that a
    # materialized (B, B, N) difference tensor would need.
    sq_norms = x.pow(2).sum(dim=1)                  # (B,)
    sq_dist = (
        sq_norms.unsqueeze(1) + sq_norms.unsqueeze(0) - 2.0 * (x @ x.t())
    ).clamp_(min=0.0)                               # (B, B)

    if bandwidth is None:
        off_diag = sq_dist[~torch.eye(B, dtype=torch.bool,
                                      device=x.device)]
        med = off_diag.median()
        h_sq = med / max(torch.log(torch.tensor(float(B))).item(), 1e-8)
        h_sq = torch.clamp(h_sq, min=1e-8)
    else:
        h_sq = torch.tensor(
            float(bandwidth) ** 2, device=x.device, dtype=x.dtype,
        )

    kernel = torch.exp(-sq_dist / (2.0 * h_sq))     # (B, B)
    kernel = kernel * (1.0 - torch.eye(B, device=x.device,
                                       dtype=kernel.dtype))
    # -grad of sum_j k(x_i, x_j) w.r.t. x_i = sum_j k_ij (x_i - x_j)/h^2
    #                                       = (rowsum_i x_i - (K x)_i)/h^2
    push = (kernel.sum(dim=1, keepdim=True) * x - kernel @ x) / h_sq
    return push


def cads_gamma(step_frac: float, anneal_end: float) -> float:
    """CADS corruption schedule mapped to denoising-step fraction.

    Returns ``gamma`` in [0, 1]: 0 = full corruption (start of
    denoising, high noise), 1 = no corruption (``step_frac >=
    anneal_end``).  Linear ramp, matching the CADS piecewise schedule
    with the ramp expressed in step fractions.
    """
    if anneal_end <= 0.0:
        return 1.0
    return min(max(step_frac / anneal_end, 0.0), 1.0)


class MixExpertsPlugin(InferencePlugin):
    """Diverse multi-future sampling via repulsion + condition annealing.

    Configuration
    -------------
    enabled : bool
    repulsion_strength : float
        RMS-normalized repulsion step size in latent units (default
        0.05).  Only applies when the latent batch has ``B >= 2``.
    rbf_bandwidth : "auto" or float
        RBF kernel bandwidth; ``"auto"`` = median heuristic (default).
    active_step_range : list of float
        Step-fraction window for repulsion (default [0.05, 0.6] —
        skip the very first step where latents are pure noise, stop
        after structure is committed).
    every_n_steps : int
        Apply repulsion every Nth denoising step (default 1).
    cads_enabled : bool
        Enable prompt-embedding condition annealing (default true).
    cads_anneal_end : float
        Step fraction at which corruption reaches zero (default 0.4).
    cads_noise_scale : float
        Corruption noise scale (default 0.1).
    cads_rescale : bool
        Rescale corrupted embeddings to the original mean/std
        (default true — the CADS psi-rescale with psi = 1).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._strength = float(config.get("repulsion_strength", 0.05))
        self._bandwidth_cfg = config.get("rbf_bandwidth", "auto")
        self._active_range = config.get("active_step_range", [0.05, 0.6])
        self._every_n = max(1, int(config.get("every_n_steps", 1)))
        self._cads = bool(config.get("cads_enabled", True))
        self._cads_end = float(config.get("cads_anneal_end", 0.4))
        self._cads_noise = float(config.get("cads_noise_scale", 0.1))
        self._cads_rescale = bool(config.get("cads_rescale", True))

        # Runtime state (reset per chunk in setup)
        self._num_steps: int = 30
        self.num_latent_frames: Optional[int] = None
        self.context_latent_frames: Optional[int] = None
        self._orig_embeds: Optional[torch.Tensor] = None
        self._embeds_restored: bool = False
        self._warned: set = set()

    @property
    def name(self) -> str:
        return "mix_experts"

    def warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)
        else:
            logger.debug(message)

    def extra_callback_tensor_inputs(self) -> List[str]:
        return ["prompt_embeds"] if self._cads else []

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
        self.num_latent_frames = kwargs.get("num_latent_frames")
        self.context_latent_frames = kwargs.get("context_latent_frames")
        self._orig_embeds = None
        self._embeds_restored = False
        self._warned = set()

        if self.num_latent_frames is None:
            self.warn_once(
                "MixExperts: caller did not supply num_latent_frames — "
                "repulsion will treat ALL latent frames as generated."
            )
        logger.info(
            "MixExperts: setup (repulsion strength=%.3f over %s, "
            "CADS=%s until %.0f%%, chunk=%d)",
            self._strength, self._active_range,
            "on" if self._cads else "off",
            self._cads_end * 100, chunk_idx,
        )

    def teardown(self, pipe: Any) -> None:
        self._orig_embeds = None
        self._embeds_restored = False

    # ------------------------------------------------------------------
    # Step callback
    # ------------------------------------------------------------------

    def _gen_region_mask(self, latents: torch.Tensor) -> torch.Tensor:
        """Boolean mask over the latent T axis selecting generated frames."""
        T = latents.shape[2]
        mask = torch.ones(T, dtype=torch.bool, device=latents.device)
        if self.num_latent_frames:
            offset = max(T - int(self.num_latent_frames), 0)
            g0 = offset + int(self.context_latent_frames or 0)
            mask[:] = False
            if g0 < T:
                mask[g0:] = True
        return mask

    def _in_active_range(self, step_index: int) -> bool:
        frac = step_index / max(self._num_steps, 1)
        return self._active_range[0] <= frac <= self._active_range[1]

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        try:
            if "latents" in callback_kwargs:
                self._apply_repulsion(step_index, callback_kwargs)
            if self._cads:
                self._apply_cads(step_index, callback_kwargs)
        except Exception as e:  # noqa: BLE001 — never break generation
            self.warn_once(f"MixExperts: step update failed: {e} — "
                           f"step skipped.")
        return callback_kwargs

    # ------------------------------------------------------------------
    # Mechanism 1 — particle-guidance repulsion (batch mode)
    # ------------------------------------------------------------------

    def _apply_repulsion(
        self, step_index: int, callback_kwargs: Dict[str, Any],
    ) -> None:
        latents = callback_kwargs["latents"]
        if latents.dim() != 5 or latents.shape[0] < 2:
            # Single-sample call — CADS is the only lever here.
            if self._strength > 0.0:
                self.warn_once(
                    "MixExperts: repulsion requires a latent batch >= 2, "
                    "but this integration generates one video per call — "
                    "repulsion is INACTIVE (CADS still applies). Set "
                    "repulsion_strength to 0 to silence this warning."
                )
            return
        if self._strength <= 0.0 or not self._in_active_range(step_index):
            return
        if step_index % self._every_n != 0:
            return

        B = latents.shape[0]
        gen_mask = self._gen_region_mask(latents)
        if not bool(gen_mask.any()):
            return

        # Flatten the generated region per sample and push apart.
        gen = latents[:, :, gen_mask]                    # (B, C, Tg, H, W)
        flat = gen.reshape(B, -1)
        bandwidth = (
            None if self._bandwidth_cfg == "auto"
            else float(self._bandwidth_cfg)
        )
        push = rbf_repulsion_push(flat, bandwidth=bandwidth)

        rms = push.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8
        # Anneal repulsion to zero across the active window.
        lo, hi = self._active_range
        frac = step_index / max(self._num_steps, 1)
        anneal = max(0.0, 1.0 - (frac - lo) / max(hi - lo, 1e-6))
        step = (self._strength * anneal) * push / rms

        gen = gen + step.reshape(gen.shape).to(gen.dtype)
        latents = latents.clone()
        latents[:, :, gen_mask] = gen
        callback_kwargs["latents"] = latents
        logger.debug(
            "MixExperts step %d: repulsion applied to %d samples "
            "(anneal=%.2f).", step_index, B, anneal,
        )

    # ------------------------------------------------------------------
    # Mechanism 2 — CADS condition annealing
    # ------------------------------------------------------------------

    def _apply_cads(
        self, step_index: int, callback_kwargs: Dict[str, Any],
    ) -> None:
        embeds = callback_kwargs.get("prompt_embeds")
        if embeds is None or not torch.is_tensor(embeds):
            self.warn_once(
                "MixExperts: pipeline does not expose prompt_embeds as a "
                "callback tensor — CADS annealing inactive."
            )
            return

        # Corruption is always derived from the ORIGINAL embeddings so it
        # never compounds across steps.
        if self._orig_embeds is None:
            self._orig_embeds = embeds.detach().clone()

        frac = (step_index + 1) / max(self._num_steps, 1)
        gamma = cads_gamma(frac, self._cads_end)

        if gamma >= 1.0:
            # Anneal window over — restore the exact originals once.
            if not self._embeds_restored:
                callback_kwargs["prompt_embeds"] = self._orig_embeds.to(
                    embeds.dtype,
                )
                self._embeds_restored = True
            return

        orig = self._orig_embeds.float()
        noise = torch.randn_like(orig)
        g = torch.tensor(gamma, device=orig.device)
        corrupted = torch.sqrt(g) * orig + \
            self._cads_noise * torch.sqrt(1.0 - g) * noise

        if self._cads_rescale:
            mean_o, std_o = orig.mean(), orig.std()
            mean_c, std_c = corrupted.mean(), corrupted.std()
            corrupted = (corrupted - mean_c) / (std_c + 1e-8) \
                * std_o + mean_o

        callback_kwargs["prompt_embeds"] = corrupted.to(embeds.dtype)
        logger.debug(
            "MixExperts step %d: CADS corruption applied (gamma=%.2f).",
            step_index, gamma,
        )
