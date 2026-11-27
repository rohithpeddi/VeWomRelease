"""
Cosmos3 Architecture Profile — the single place where Cosmos3-specific
transformer facts live.

The Wan plugins hardcode a handful of architecture assumptions (the
self-attention processor-key filter, the RoPE 3-axis head-dim split,
the latent tensor layout). The Cosmos3 ports read those facts from this
profile instead, so the assumptions are (a) written down once and
(b) overridable without code changes.

Overrides: run ``scripts/inspect_cosmos3_arch.py`` on a machine with
the weights + vewom_cosmos env — it introspects the real pipeline and
writes ``cosmos3_arch.json`` next to this file. When that file exists
its values replace the defaults below. Until then the defaults are
conservative best guesses for a diffusers-style MoT video DiT and every
consumer degrades loudly (warn + inactive), never silently.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_OVERRIDES_FILE = Path(__file__).with_name("cosmos3_arch.json")

# Conservative defaults for the Cosmos3 diffusion transformer. The MoT
# design routes multiple modalities through the model — anything that
# smells like a non-video stream is excluded from video self-attention
# wrapping.
_DEFAULTS: Dict[str, Any] = {
    # Substrings that disqualify a processor key from being wrapped as
    # video self-attention (cross-attention + non-video modality
    # streams).
    "exclude_key_substrings": [
        "attn2", "cross", "audio", "sound", "text_", "action",
        "vision_encoder", "caption",
    ],
    # RoPE axis split over the attention head dim. "wan_like" uses
    # h = w = 2*(head_dim//6), t = head_dim - h - w (the diffusers
    # convention shared by several video DiTs). Override with explicit
    # {"t": int, "h": int, "w": int} once introspection confirms.
    "rope_axis_split": "wan_like",
    # Latent tensor layout: which dim of the (B, C, T, H, W)-style
    # latent is temporal.
    "temporal_latent_dim": 2,
    # Extra pipeline attributes (besides transformer/transformer_2)
    # that hold instrumentable video transformers.
    "extra_transformer_attrs": [],
}


class Cosmos3ArchProfile:
    """Queryable facts about the Cosmos3 diffusion transformer."""

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        data = dict(_DEFAULTS)
        if overrides:
            data.update(overrides)
        self._data = data

    # -- attention -----------------------------------------------------

    def is_video_self_attention(self, processor_key: str) -> bool:
        """True if a processor key belongs to a video-stream
        self-attention module of the diffusion transformer."""
        key = processor_key.lower()
        return not any(
            sub in key for sub in self._data["exclude_key_substrings"]
        )

    # -- RoPE ----------------------------------------------------------

    def axis_dims(self, head_dim: int) -> Tuple[int, int, int]:
        """Split an attention head dim into (t_dim, h_dim, w_dim).

        Returns (0, 0, 0) when no contiguous split exists (Cosmos3's
        interleaved mRoPE — profile records ``rope_axis_split: null``);
        consumers must treat t_dim <= 0 as "not applicable".
        """
        split = self._data["rope_axis_split"]
        if split is None:
            return 0, 0, 0
        if isinstance(split, dict):
            return int(split["t"]), int(split["h"]), int(split["w"])
        # "wan_like" fallback (unverified default)
        h_dim = w_dim = 2 * (head_dim // 6)
        t_dim = head_dim - h_dim - w_dim
        return t_dim, h_dim, w_dim

    # -- latents -------------------------------------------------------

    @property
    def temporal_latent_dim(self) -> int:
        return int(self._data["temporal_latent_dim"])

    @property
    def extra_transformer_attrs(self) -> list:
        return list(self._data["extra_transformer_attrs"])

    @property
    def has_overrides(self) -> bool:
        return bool(self._data.get("_from_overrides"))


_profile: Optional[Cosmos3ArchProfile] = None


def get_profile() -> Cosmos3ArchProfile:
    """Return the process-wide Cosmos3 profile (overrides file wins)."""
    global _profile
    if _profile is None:
        overrides = None
        if _OVERRIDES_FILE.exists():
            try:
                overrides = json.loads(_OVERRIDES_FILE.read_text())
                overrides["_from_overrides"] = True
                logger.info(
                    "Cosmos3 arch profile: loaded overrides from %s.",
                    _OVERRIDES_FILE,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Cosmos3 arch profile: failed to read %s (%s) — "
                    "using built-in defaults.", _OVERRIDES_FILE, e,
                )
        else:
            logger.warning(
                "Cosmos3 arch profile: no cosmos3_arch.json found — using "
                "UNVERIFIED defaults. Run scripts/inspect_cosmos3_arch.py "
                "against the real weights to generate it.",
            )
        _profile = Cosmos3ArchProfile(overrides)
    return _profile
