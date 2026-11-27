"""
Cosmos3 Plugin Ports — architecture-specific plugin implementations.

The Wan plugin files are the reference implementations and are NEVER
modified for Cosmos3 support; each port lives in its own file here and
subclasses the Wan original where mechanics carry over, implementing
the Cosmos3 dual-stream attention contract
(``__call__(attn, und_seq, gen_seq, rotary_emb) -> (und_out,
gen_out)``, rank-2 packed streams — see ``dual_stream.py``) directly
where they do not.

``create_plugin_stack(cfg, arch="cosmos3")`` resolves plugin names
against :data:`COSMOS_PLUGIN_REGISTRY` — the SAME config keys as the
Wan registry, so YAML plugin sections and ``--variants`` specs (e.g.
``tedio+bachvid``) work unchanged for both models. An enabled plugin
with no entry here is loudly skipped by the factory (recorded in
``stack.skipped_names``), never silently run against the wrong
architecture. Every registered port feeds effectiveness telemetry
(``CosmosPluginStack.effectiveness_report``) and the Cosmos wrapper
HARD-FAILS a generation whose requested plugins had no effect and no
legitimate skip reason — a plugin-labeled output can never silently be
baseline.

Port status
-----------
- tedio / bachvid: true dual-stream processors operating on the
  generation stream (gen_seq / gen_out); pending 1-segment GPU
  effectiveness validation.
- memalign (TTO): dual-stream key capture + packed-forward probe
  replay (latents swapped into ``vision_tokens``); diagnose mode is
  the safe default — guide mode's gradient probes on the sharded 64B
  model are a known VRAM risk (built-in OOM self-disable applies).
- riflex: DE-REGISTERED permanently — Cosmos3 never extrapolates
  beyond its 400-frame native length in this pipeline and computes
  mRoPE on the fly (no tables to patch); the plugin can never do
  anything here. File kept for reference.
- mix_experts: DE-REGISTERED — both mechanisms are structurally
  inactive in this integration (repulsion needs a latent batch >= 2,
  we generate one sample per call; CADS needs prompt_embeds, the
  pipeline exposes only latents). Re-register only if a multi-future
  batched integration lands. File kept for reference.
- intent_align / ug_future (remaining TTO/probe plugins): NOT ported.
- freelong / freeloc / lvsa: deprecated/retired upstream — not ported.

``CosmosPluginStack`` (stack.py) replaces the base stack for
arch="cosmos3": it parses block indices from ``layers.N.…`` keys and
carries the per-plugin effectiveness telemetry.
"""

from typing import Dict

from models.vid_gen.plugins.cosmos_plugins.stack import CosmosPluginStack

# Lazy registry: plugin name → (module_path, class_name).
# Names MUST match PLUGIN_REGISTRY keys in models/vid_gen/plugins.
COSMOS_PLUGIN_REGISTRY: Dict[str, tuple] = {
    "tedio":    ("models.vid_gen.plugins.cosmos_plugins.tedio_cosmos",
                 "CosmosTeDiOPlugin"),
    "bachvid":  ("models.vid_gen.plugins.cosmos_plugins.bachvid_cosmos",
                 "CosmosBachVidPlugin"),
    "memalign": ("models.vid_gen.plugins.cosmos_plugins.memalign_cosmos",
                 "CosmosMemAlignPlugin"),
}

__all__ = ["COSMOS_PLUGIN_REGISTRY", "CosmosPluginStack"]
