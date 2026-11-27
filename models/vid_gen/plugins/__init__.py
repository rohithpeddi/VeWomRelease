"""
Inference-Time Plugin Registry and Factory.

Provides :func:`create_plugin_stack` to build a :class:`PluginStack` from
the ``generation.plugins`` config section.

Usage::

    from models.vid_gen.plugins import create_plugin_stack

    stack = create_plugin_stack(config["generation"].get("plugins", {}))
    stack.setup(pipe, num_frames=81, chunk_idx=0)
    # ... run generation with stack.step_callback ...
    stack.teardown(pipe)
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Dict, Optional

from models.vid_gen.plugins.base import InferencePlugin, PluginStack

logger = logging.getLogger(__name__)

# Lazy registry: maps plugin name → (module_path, class_name).
# Plugins are imported on demand to avoid loading heavy dependencies
# (torch, numpy) at module import time.
PLUGIN_REGISTRY: Dict[str, tuple] = {
    "tedio":        ("models.vid_gen.plugins.tedio",        "TeDiOPlugin"),
    "freelong":     ("models.vid_gen.plugins.deprecated.freelong",
                     "FreeLongPlugin"),
    "bachvid":      ("models.vid_gen.plugins.bachvid",      "BachVidPlugin"),
    "riflex":       ("models.vid_gen.plugins.riflex",       "RIFLExPlugin"),
    "freeloc":      ("models.vid_gen.plugins.freeloc",      "FreeLOCPlugin"),
    "lvsa":         ("models.vid_gen.plugins.lvsa",         "LVSAPlugin"),
    "intent_align": ("models.vid_gen.plugins.intent_align",
                     "IntentAlignPlugin"),
    "ug_future":    ("models.vid_gen.plugins.ug_future",
                     "UGFuturePlugin"),
    "memalign":     ("models.vid_gen.plugins.memalign",
                     "MemAlignPlugin"),
    "mix_experts":  ("models.vid_gen.plugins.mix_experts",
                     "MixExpertsPlugin"),
}


def _load_plugin_class(name: str) -> type:
    """Dynamically import and return the plugin class for *name*."""
    if name not in PLUGIN_REGISTRY:
        raise ValueError(
            f"Unknown plugin {name!r}. "
            f"Available: {sorted(PLUGIN_REGISTRY.keys())}"
        )
    module_path, class_name = PLUGIN_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def _load_arch_plugin_class(name: str, arch: str) -> Optional[type]:
    """Resolve *name* against a non-Wan architecture's port registry.

    Returns None when the plugin has no port for *arch* yet — the
    caller skips it loudly rather than running the Wan implementation
    against a foreign transformer (which would silently no-op or
    corrupt the generation).
    """
    if arch == "cosmos3":
        from models.vid_gen.plugins.cosmos_plugins import (
            COSMOS_PLUGIN_REGISTRY as registry,
        )
    elif arch == "ltx25":
        from models.vid_gen.plugins.ltx_plugins import (
            LTX_PLUGIN_REGISTRY as registry,
        )
    else:
        raise ValueError(
            f"Unknown plugin architecture {arch!r}. "
            f"Supported: 'wan', 'cosmos3', 'ltx25'."
        )
    entry = registry.get(name)
    if entry is None:
        return None
    module_path, class_name = entry
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def create_plugin_stack(
    plugins_config: Optional[Dict[str, Any]] = None,
    arch: str = "wan",
) -> PluginStack:
    """Create a :class:`PluginStack` from a config dict.

    Parameters
    ----------
    plugins_config : dict, optional
        The ``generation.plugins`` section of the config YAML.
        Each key is a plugin name, each value is a dict containing at
        least ``enabled: true/false`` plus plugin-specific settings.
    arch : str
        Target model architecture. ``"wan"`` (default) uses the
        original plugin implementations; ``"cosmos3"`` resolves each
        name against ``cosmos_plugins.COSMOS_PLUGIN_REGISTRY`` and
        loudly skips plugins that have no Cosmos3 port yet (skipped
        names are recorded on ``stack.skipped_names``).

        Example::

            {
                "tedio": {"enabled": True, "correction_alpha": 0.1},
                "riflex": {"enabled": True, "k": "auto"},
                "freelong": {"enabled": False},
            }

    Returns
    -------
    PluginStack
        A composed stack of the enabled plugins, in the canonical order:
        riflex → ug_future → intent_align → memalign → tedio → freelong
        → bachvid → freeloc → lvsa → mix_experts.
        (RIFLEx first because it patches RoPE before any attention runs;
        the ug_future estimator next so its uncertainty maps are
        published before any consumer's on_step_end fires; the TTO
        plugins (IntentAlign, MemAlign) before the latent-smoothing
        plugins; LVSA last of the attention plugins because it modifies
        the attention pattern itself; MixExperts last overall so its
        diversity repulsion acts on the final per-step latents.)
    """
    def _make_stack(plugins: list) -> PluginStack:
        """Build the arch-appropriate stack (Cosmos3 keys differ;
        LTX uses torch forward hooks instead of processor swaps)."""
        if arch == "cosmos3":
            from models.vid_gen.plugins.cosmos_plugins import (
                CosmosPluginStack,
            )
            return CosmosPluginStack(plugins)
        if arch == "ltx25":
            from models.vid_gen.plugins.ltx_plugins import (
                LtxPluginStack,
            )
            return LtxPluginStack(plugins)
        return PluginStack(plugins)

    if not plugins_config:
        stack = _make_stack([])
        stack.skipped_names = []
        return stack

    # Canonical ordering — determines the order plugins are applied.
    # RIFLEx patched first (RoPE is computed before attention);
    # estimator before consumers; attention-modifying plugins next;
    # latent-modifying plugins last.
    CANONICAL_ORDER = [
        "riflex",       # RoPE patch (setup only, no per-step cost)
        "ug_future",    # Uncertainty estimator (publishes before consumers)
        "intent_align", # Cross-attn intention guidance (edits latents first)
        "memalign",     # Cross-chunk memory retrieval TTO
        "tedio",        # Temporal diagonal regularisation
        "freelong",     # Multi-band spectral fusion
        "bachvid",      # Identity KV caching/injection
        "freeloc",      # Position re-encoding + tiered attention
        "lvsa",         # Sparse attention patterns
        "mix_experts",  # Multi-future diversity (repulsion + CADS)
    ]

    active: list[InferencePlugin] = []
    skipped: list[str] = []

    for name in CANONICAL_ORDER:
        cfg = plugins_config.get(name, {})
        if not cfg.get("enabled", False):
            continue

        try:
            if arch == "wan":
                cls = _load_plugin_class(name)
            else:
                if name not in PLUGIN_REGISTRY:
                    raise ValueError(
                        f"Unknown plugin {name!r}. "
                        f"Available: {sorted(PLUGIN_REGISTRY.keys())}"
                    )
                cls = _load_arch_plugin_class(name, arch)
                if cls is None:
                    skipped.append(name)
                    logger.warning(
                        "Plugin '%s' is enabled but has NO port for arch "
                        "'%s' — SKIPPED (recorded in skipped_names, not "
                        "silently run as a no-op).", name, arch,
                    )
                    continue
            plugin = cls(cfg)
            active.append(plugin)
            logger.info("Plugin '%s' enabled (arch=%s).", name, arch)
        except Exception as e:
            logger.error("Failed to load plugin '%s': %s", name, e)
            raise

    if active:
        names = ", ".join(p.name for p in active)
        logger.info("PluginStack created with %d plugins: [%s]",
                     len(active), names)
    else:
        logger.debug("No plugins enabled.")

    if arch == "cosmos3":
        # Cosmos3 processor keys are "layers.N.self_attn.processor" —
        # the base stack's block-index regex needs the extended parser.
        from models.vid_gen.plugins.cosmos_plugins import CosmosPluginStack
        stack = CosmosPluginStack(active)
    else:
        stack = _make_stack(active)
    # Recorded dynamically so base.py stays untouched; consumers read it
    # with getattr(stack, "skipped_names", []).
    stack.skipped_names = skipped
    return stack


__all__ = [
    "InferencePlugin",
    "PluginStack",
    "create_plugin_stack",
    "PLUGIN_REGISTRY",
]
