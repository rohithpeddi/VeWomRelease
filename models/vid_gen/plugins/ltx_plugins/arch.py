"""
LTX-2.5 Architecture Profile — attention-module discovery facts.

The ltx_core transformer is NOT a diffusers model: there is no
``attn_processors`` registry, so plugin hooks attach to attention
modules found by NAME through ``named_modules()``. This profile holds
the (initially UNVERIFIED) name patterns; running the first
plugin-enabled GPU segment logs what the stack actually found, and
``ltx25_arch.json`` next to this file overrides the defaults once the
real module tree is known. Every consumer degrades loudly — the
effectiveness gate turns a wrong pattern into a hard failure, never a
silently-baseline output.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_OVERRIDES_FILE = Path(__file__).with_name("ltx25_arch.json")

_DEFAULTS: Dict[str, Any] = {
    # VERIFIED against upstream commit fd4ded7f (2026-08-14):
    # BasicAVTransformerBlock exposes attn1 (video self-attention),
    # attn2 (video cross), audio_attn1/audio_attn2, and the
    # cross-modal audio_to_video_attn / video_to_audio_attn. Only
    # attn1 is hookable video self-attention; every other name is
    # excluded ("audio" catches the audio_* AND both cross-modal
    # modules).
    "attn_include_regex": r"(^|\.)attn1$",
    "attn_exclude_substrings": ["attn2", "cross", "audio", "text",
                                "caption", "encoder"],
    # Block index from the dotted name (transformer_blocks.N.attn1).
    "block_idx_regex": r"(?:blocks?|layers)\.(\d+)\.",
    # Pipeline attributes holding the DiffusionStage whose
    # _transformer_ctx the stack wraps (the transformer itself is
    # built per-call inside that context and is never resident).
    "stage_attrs": ["stage", "diffusion_stage", "video_stage"],
}


class LtxArchProfile:
    """Queryable discovery facts for the LTX-2.5 transformer."""

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        data = dict(_DEFAULTS)
        if overrides:
            data.update(overrides)
        self._data = data
        self._include = re.compile(data["attn_include_regex"])
        self._block_re = re.compile(data["block_idx_regex"])

    def is_video_attention(self, module_name: str) -> bool:
        name = module_name.lower()
        if not self._include.search(name):
            return False
        return not any(s in name
                       for s in self._data["attn_exclude_substrings"])

    def block_idx(self, module_name: str) -> int:
        m = self._block_re.search(module_name)
        return int(m.group(1)) if m else -1

    @property
    def stage_attrs(self):
        return list(self._data["stage_attrs"])


_profile: Optional[LtxArchProfile] = None


def get_profile() -> LtxArchProfile:
    """Process-wide LTX profile (ltx25_arch.json overrides win)."""
    global _profile
    if _profile is None:
        overrides = None
        if _OVERRIDES_FILE.exists():
            try:
                overrides = json.loads(_OVERRIDES_FILE.read_text())
                logger.info("LTX-2.5 arch profile: overrides loaded "
                            "from %s.", _OVERRIDES_FILE)
            except Exception as e:  # noqa: BLE001
                logger.warning("LTX-2.5 arch profile: failed to read "
                               "%s (%s) — using defaults.",
                               _OVERRIDES_FILE, e)
        else:
            logger.warning(
                "LTX-2.5 arch profile: no ltx25_arch.json — using "
                "UNVERIFIED default patterns; the first GPU run's "
                "stack log + effectiveness gate adjudicate.",
            )
        _profile = LtxArchProfile(overrides)
    return _profile
