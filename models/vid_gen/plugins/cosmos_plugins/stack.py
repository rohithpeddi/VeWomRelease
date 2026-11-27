"""
Cosmos3 PluginStack — key parsing + effectiveness telemetry.

Two Cosmos3-specific responsibilities on top of the base stack:

1. **Key parsing** — attention-processor keys are
   ``layers.N.self_attn.processor`` (64-layer Qwen3-VL-style MoT
   decoder); the base ``blocks?\\.(\\d+)`` regex never matches and every
   plugin would see block_idx = -1.

2. **Effectiveness telemetry** — after the silent-no-op incident
   (Wan-contract processors on the dual-stream call), every Cosmos
   plugin run must PROVE it did something. The stack tracks per-plugin
   latent mutations in ``step_callback`` (object-identity comparison —
   plugins that modify latents replace the tensor) and merges each
   plugin's own ``effectiveness()`` counters. The Cosmos wrapper calls
   :meth:`assert_effective` after generation and raises for any
   requested plugin with zero installed processors, zero mutations,
   zero plugin-reported activity, and no legitimate skip reason.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from models.vid_gen.plugins.base import PluginStack

logger = logging.getLogger(__name__)


class CosmosPluginStack(PluginStack):
    """PluginStack that understands ``layers.N.…`` keys and carries
    per-plugin effectiveness telemetry."""

    def __init__(self, plugins):
        super().__init__(plugins)
        # name -> count of steps in which the plugin replaced latents.
        self._mutated_steps: Dict[str, int] = {}
        # name -> processors actually installed for this plugin.
        self._installed: Dict[str, int] = {}

    @staticmethod
    def _parse_block_idx(processor_key: str) -> int:
        match = re.search(r"(?:blocks?|layers)\.(\d+)\.", processor_key)
        if match:
            return int(match.group(1))
        return -1

    def setup(self, pipe: Any, **kwargs) -> None:
        """Per-chunk telemetry reset — the stack persists across chunks
        (stateful plugins need it), so counters must reset here or a
        chunk-1 no-op would pass on chunk-0's numbers."""
        self._mutated_steps = {}
        self._installed = {}
        super().setup(pipe, **kwargs)

    # -- install accounting ---------------------------------------------

    def _install_attn_processors(self, pipe: Any) -> None:
        """Base install + per-plugin processor attribution.

        The base method composes all plugins' wrappers key by key; to
        attribute installs per plugin, each plugin's wrap call is
        counted by temporarily wrapping its ``wrap_attn_processor``.
        """
        counts = {p.name: 0 for p in self.plugins}
        originals = {}
        for plugin in self.plugins:
            orig = plugin.wrap_attn_processor

            def counted(orig_fn=orig, name=plugin.name):
                def _wrap(processor, block_idx, processor_key=""):
                    result = orig_fn(processor, block_idx,
                                     processor_key=processor_key)
                    if result is not None:
                        counts[name] += 1
                    return result
                return _wrap
            originals[plugin.name] = orig
            plugin.wrap_attn_processor = counted()
        try:
            super()._install_attn_processors(pipe)
        finally:
            for plugin in self.plugins:
                plugin.wrap_attn_processor = originals[plugin.name]
        self._installed = counts

    # -- mutation accounting ----------------------------------------------

    def step_callback(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Chain plugins, tracking which ones replaced the latents."""
        for plugin in self.plugins:
            before = callback_kwargs.get("latents")
            callback_kwargs = plugin.on_step_end(
                pipe, step_index, timestep, callback_kwargs,
            )
            after = callback_kwargs.get("latents")
            if before is not None and after is not None \
                    and after is not before:
                self._mutated_steps[plugin.name] = (
                    self._mutated_steps.get(plugin.name, 0) + 1
                )
        return callback_kwargs

    # -- reporting ---------------------------------------------------------

    def effectiveness_report(self) -> Dict[str, Dict[str, Any]]:
        """Per-plugin telemetry: installs, mutations, plugin counters."""
        report: Dict[str, Dict[str, Any]] = {}
        for plugin in self.plugins:
            entry: Dict[str, Any] = {
                "installed_processors": self._installed.get(plugin.name, 0),
                "mutated_steps": self._mutated_steps.get(plugin.name, 0),
            }
            fn = getattr(plugin, "effectiveness", None)
            if callable(fn):
                try:
                    entry.update(fn())
                except Exception as e:  # noqa: BLE001
                    entry["telemetry_error"] = str(e)
            report[plugin.name] = entry
        for name in getattr(self, "skipped_names", []):
            report[name] = {"skip_reason": "no cosmos3 port registered"}
        return report

    def assert_effective(self) -> Dict[str, Dict[str, Any]]:
        """Raise if any ACTIVE plugin provably did nothing.

        A plugin's own ``effectiveness()`` verdict (the explicit
        ``effective`` bool with per-mode semantics) is authoritative;
        the counter heuristic is only a fallback for plugins without
        one. Latent mutations count in either case. Returns the report
        for logging either way.
        """
        report = self.effectiveness_report()
        dead: List[str] = []
        for plugin in self.plugins:
            entry = report[plugin.name]
            if entry.get("mutated_steps", 0) > 0:
                continue
            if "effective" in entry:
                if not entry["effective"]:
                    dead.append(plugin.name)
                continue
            if entry.get("legit_skip"):
                continue
            counters = [
                v for k, v in entry.items()
                if isinstance(v, (int, float)) and k != "installed_processors"
            ]
            if not any(v > 0 for v in counters):
                dead.append(plugin.name)
        if dead:
            raise RuntimeError(
                f"Cosmos3 plugin effectiveness check FAILED: "
                f"{dead} were requested but provably had no effect "
                f"(report: { {n: report[n] for n in dead} }). Refusing "
                f"to write output that would be mislabeled as a plugin "
                f"variant. Check the warn-once log lines for the root "
                f"cause (geometry, projection lookup, call contract)."
            )
        return report
