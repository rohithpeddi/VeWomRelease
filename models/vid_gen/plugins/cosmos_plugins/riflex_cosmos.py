"""
RIFLEx — Cosmos3 port.

The Wan implementation is already discovery-based (it locates the RoPE
module and handles both complex-table and cos/sin layouts). The only
Wan-specific fact is the 3-axis head-dim split (``infer_wan_axis_dims``)
baked into ``_patch_one_transformer``; this port re-derives the split
from the Cosmos3 :class:`~.arch.Cosmos3ArchProfile` instead. Everything
else (k detection, patching, restoration) is inherited unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from models.vid_gen.plugins.riflex import (
    RIFLExPlugin,
    compute_patched_frequency,
    find_intrinsic_frequency_index,
    patch_complex_freqs_table,
)
from models.vid_gen.plugins.cosmos_plugins.arch import get_profile

logger = logging.getLogger(__name__)


class CosmosRIFLExPlugin(RIFLExPlugin):
    """RoPE intrinsic-frequency adjustment on the Cosmos3 DiT."""

    def _patch_one_transformer(
        self,
        label: str,
        transformer: Any,
        L_test: int,
        patched_rope_ids: set,
    ) -> None:
        """Locate and patch one transformer's RoPE table.

        Identical to the Wan implementation except the temporal-axis
        dimension comes from the Cosmos3 arch profile.
        """
        rope_module = self._find_rope_module(transformer)
        if rope_module is None:
            logger.warning("RIFLEx[cosmos3]: could not locate RoPE module "
                           "in %s, skipping.", label)
            return
        if id(rope_module) in patched_rope_ids:
            return  # shared RoPE module — already patched
        patched_rope_ids.add(id(rope_module))

        head_dim = self._find_head_dim(transformer, rope_module)
        if head_dim is None:
            logger.warning("RIFLEx[cosmos3]: could not determine attention "
                           "head dim for %s, skipping.", label)
            return

        t_dim, _, _ = get_profile().axis_dims(head_dim)
        if t_dim <= 0:
            logger.warning(
                "RIFLEx[cosmos3]: arch profile produced t_dim=%d for "
                "head_dim=%d — profile unverified? Skipping patch.",
                t_dim, head_dim,
            )
            return

        if self._k == "auto":
            theta = float(getattr(rope_module, "theta", 10000.0))
            k = find_intrinsic_frequency_index(t_dim, L_test, theta)
            logger.info(
                "RIFLEx[cosmos3]: auto-detected k=%d for %s (t_dim=%d, "
                "L_test=%d latent frames)", k, label, t_dim, L_test,
            )
        else:
            k = int(self._k)

        if k < 1 or k > t_dim // 2:
            logger.warning("RIFLEx[cosmos3]: k=%d outside temporal block "
                           "(t_dim//2=%d) for %s, skipping.",
                           k, t_dim // 2, label)
            return

        new_freq = compute_patched_frequency(L_test, self._safety_factor)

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
                "RIFLEx[cosmos3]: patched temporal freq column %d of %s's "
                "complex RoPE table (theta'=%.6f, L_test=%d, safety=%.2f)",
                k - 1, label, new_freq, L_test, self._safety_factor,
            )
            return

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
            "RIFLEx[cosmos3]: unrecognised RoPE layout on %s of %s (no "
            "complex 'freqs' 2D table, no 'freqs_cos'/'freqs_sin') — "
            "skipping patch rather than risking corruption.",
            type(rope_module).__name__, label,
        )
