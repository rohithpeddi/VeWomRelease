"""
MixExperts — Cosmos3 port.

MixExperts is a pure step-callback plugin (latent repulsion + CADS
prompt-embedding annealing): it never touches attention processors or
RoPE, so the Wan implementation carries over as-is. The subclass exists
so (a) the Cosmos3 registry has an explicit, auditable entry and (b)
the generated-region mask respects the arch profile's temporal latent
dim if introspection reveals a non-(B, C, T, H, W) layout.
"""

from __future__ import annotations

import torch

from models.vid_gen.plugins.mix_experts import MixExpertsPlugin
from models.vid_gen.plugins.cosmos_plugins.arch import get_profile


class CosmosMixExpertsPlugin(MixExpertsPlugin):
    """Diverse multi-future sampling on the Cosmos3 diffusion DiT."""

    def _gen_region_mask(self, latents: torch.Tensor) -> torch.Tensor:
        """Boolean mask over the latent temporal axis (profile-driven)."""
        t_dim = get_profile().temporal_latent_dim
        T = latents.shape[t_dim]
        mask = torch.ones(T, dtype=torch.bool, device=latents.device)
        if self.num_latent_frames:
            offset = max(T - int(self.num_latent_frames), 0)
            g0 = offset + int(self.context_latent_frames or 0)
            mask[:] = False
            if g0 < T:
                mask[g0:] = True
        return mask

    def _apply_repulsion(self, step_index, callback_kwargs) -> None:
        # The parent indexes latents[:, :, gen_mask] (temporal dim 2).
        # Guard: if the profile says temporal is NOT dim 2, repulsion
        # would slice the wrong axis — deactivate loudly instead.
        if get_profile().temporal_latent_dim != 2:
            self.warn_once(
                "MixExperts[cosmos3]: arch profile places the temporal "
                "latent dim at %d (expected 2) — repulsion disabled "
                "until the port handles this layout (CADS still applies)."
                % get_profile().temporal_latent_dim,
            )
            return
        super()._apply_repulsion(step_index, callback_kwargs)
