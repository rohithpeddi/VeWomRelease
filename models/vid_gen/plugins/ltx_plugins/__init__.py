"""
LTX-2.5 Plugin Ports — hook-based plugin support for ltx_pipelines.

Why this package is smaller than cosmos_plugins, stated honestly: the
ltx_pipelines stack exposes NEITHER diffusers hook point — no
``attn_processors``/``set_attn_processor`` and no
``callback_on_step_end``. Worse (verified vs upstream commit
fd4ded7f): the transformer is not even RESIDENT — the DiffusionStage
builds it inside a context manager per call and frees it afterwards.
Consequently:

- **Attachment happens via transformer-context wrapping**
  (``LtxPluginStack`` wraps ``pipe.stage._transformer_ctx`` and
  installs torch forward hooks on the freshly built transformer's
  ``transformer_blocks.N.attn1`` video self-attention modules —
  names verified against the upstream BasicAVTransformerBlock;
  attn2/audio_*/cross-modal excluded).
- ``bachvid`` — cache/inject on attention OUTPUTS — is the one
  registered port. NOTE: single-call generations are rejected by the
  drivers for inject-only variants (bachvid only acts from chunk 1).
- **Latent-mutation plugins remain unregistered**: tedio correction,
  memalign TTO, and mix_experts mutate latents between scheduler
  steps. The stage DOES accept an injectable denoising ``loop``,
  which is a plausible future surface for them — a redesign, not a
  port; until then requesting them hard-fails the variant.
- riflex: unresolved — depends on ltx_core's RoPE internals; not
  registered until introspected on the real checkout.

Registry keys match PLUGIN_REGISTRY so ``--variants bachvid`` works
unchanged across models. Attention-module discovery patterns live in
``arch.py`` (overridable via ltx25_arch.json after the first GPU
run's stack log confirms the real module names).
"""

from typing import Dict

from models.vid_gen.plugins.ltx_plugins.stack import LtxPluginStack

# Lazy registry: plugin name → (module_path, class_name).
LTX_PLUGIN_REGISTRY: Dict[str, tuple] = {
    "bachvid": ("models.vid_gen.plugins.ltx_plugins.bachvid_ltx",
                "LtxBachVidPlugin"),
}

__all__ = ["LTX_PLUGIN_REGISTRY", "LtxPluginStack"]
