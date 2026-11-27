"""
LTX PluginStack — transformer-context wrapping + telemetry.

VERIFIED against upstream LTX-2 commit fd4ded7f (2026-08-14): the
pipeline stores a ``DiffusionStage`` (``pipe.stage``), and the stage
builds its transformer INSIDE a context manager per call —
``with self._transformer_ctx(...) as transformer:`` — freeing it
afterwards. Nothing transformer-shaped is resident on the pipeline, so
setup-time module discovery can never work. Instead, this stack wraps
``stage._transformer_ctx``: when the stage enters the context during
generation, the wrapper installs each plugin's torch forward hooks on
the FRESHLY BUILT transformer (module names like
``transformer_blocks.N.attn1`` — video self-attention; attn2/audio_*/
cross-modal excluded via the arch profile), yields it to the denoising
loop, and removes the hooks when the context exits. Teardown restores
the original ``_transformer_ctx``.

Same fail-closed effectiveness contract as the Cosmos stack:
``assert_effective`` raises for any requested plugin that provably did
nothing — hook counts are recorded at context-entry time, so a wrong
name pattern or a changed stage API surfaces as a hard failure, never
a silently-baseline output.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, List

from models.vid_gen.plugins.base import PluginStack
from models.vid_gen.plugins.ltx_plugins.arch import get_profile

logger = logging.getLogger(__name__)


class LtxPluginStack(PluginStack):
    """Hook installation via DiffusionStage transformer-ctx wrapping."""

    def __init__(self, plugins):
        super().__init__(plugins)
        self._installed: Dict[str, int] = {}
        # (stage, original _transformer_ctx) for restoration.
        self._patched_stage: Any = None
        self._orig_ctx: Any = None

    # -- stage discovery -------------------------------------------------

    @staticmethod
    def _find_stage(pipe: Any):
        profile = get_profile()
        for attr in profile.stage_attrs:
            stage = getattr(pipe, attr, None)
            if stage is not None and hasattr(stage, "_transformer_ctx"):
                return attr, stage
        return None, None

    # -- ctx wrapping (replaces processor swapping) ------------------------

    def _install_attn_processors(self, pipe: Any) -> None:
        wants_hooks = [
            p for p in self.plugins
            if callable(getattr(p, "make_forward_hook", None))
        ]
        self._installed = {p.name: 0 for p in self.plugins}
        if not wants_hooks:
            return

        attr, stage = self._find_stage(pipe)
        if stage is None:
            logger.error(
                "LtxPluginStack: no DiffusionStage with a "
                "_transformer_ctx found on the pipeline (probed %s) — "
                "hook plugins [%s] cannot attach. The effectiveness "
                "gate will fail this run. Upstream stage API changed? "
                "Update ltx_plugins/arch.py / stack.py.",
                get_profile().stage_attrs,
                ", ".join(p.name for p in wants_hooks),
            )
            return

        profile = get_profile()
        stack = self
        orig_ctx = stage._transformer_ctx

        @contextmanager
        def hooked_ctx(*args, **kwargs):
            with orig_ctx(*args, **kwargs) as transformer:
                handles = []
                try:
                    # Pass 1: collect matched attention modules so
                    # plugins can do informed layer selection (e.g.
                    # BachVid's first/last-25% identity layers need
                    # the total block count).
                    matched_mods = [
                        (name, profile.block_idx(name), module)
                        for name, module in transformer.named_modules()
                        if name and profile.is_video_attention(name)
                    ]
                    matched = len(matched_mods)
                    n_blocks = 1 + max(
                        (b for _, b, _ in matched_mods if b >= 0),
                        default=-1,
                    )
                    for plugin in wants_hooks:
                        setter = getattr(plugin, "set_block_count",
                                         None)
                        if callable(setter) and n_blocks > 0:
                            setter(n_blocks)
                    # Pass 2: install hooks.
                    for name, block_idx, module in matched_mods:
                        for plugin in wants_hooks:
                            hook = plugin.make_forward_hook(
                                name, block_idx)
                            if hook is None:
                                continue
                            handles.append(
                                module.register_forward_hook(hook))
                            stack._installed[plugin.name] = \
                                stack._installed.get(plugin.name, 0) + 1
                    logger.info(
                        "LtxPluginStack: transformer built — %d video "
                        "self-attention modules matched, hooks "
                        "installed: %s", matched, stack._installed,
                    )
                    if matched == 0:
                        logger.error(
                            "LtxPluginStack: ZERO attention modules "
                            "matched the arch profile on the built "
                            "transformer — module names: %s ... "
                            "Update ltx25_arch.json.",
                            [n for n, _ in list(
                                transformer.named_modules())[:12]],
                        )
                    yield transformer
                finally:
                    for h in handles:
                        try:
                            h.remove()
                        except Exception:  # noqa: BLE001
                            pass

        stage._transformer_ctx = hooked_ctx
        self._patched_stage = stage
        self._orig_ctx = orig_ctx
        logger.info("LtxPluginStack: wrapped pipe.%s._transformer_ctx "
                    "for hook installation.", attr)

    def _restore_attn_processors(self, pipe: Any) -> None:
        if self._patched_stage is not None and self._orig_ctx is not None:
            try:
                self._patched_stage._transformer_ctx = self._orig_ctx
            except Exception:  # noqa: BLE001
                pass
        self._patched_stage = None
        self._orig_ctx = None

    def setup(self, pipe: Any, **kwargs) -> None:
        """Per-chunk telemetry reset + base lifecycle."""
        self._installed = {}
        super().setup(pipe, **kwargs)

    # -- effectiveness (cosmos contract) -----------------------------------

    def effectiveness_report(self) -> Dict[str, Dict[str, Any]]:
        report: Dict[str, Dict[str, Any]] = {}
        for plugin in self.plugins:
            entry: Dict[str, Any] = {
                "installed_hooks": self._installed.get(plugin.name, 0),
            }
            fn = getattr(plugin, "effectiveness", None)
            if callable(fn):
                try:
                    entry.update(fn())
                except Exception as e:  # noqa: BLE001
                    entry["telemetry_error"] = str(e)
            report[plugin.name] = entry
        for name in getattr(self, "skipped_names", []):
            report[name] = {"skip_reason": "no ltx25 port registered"}
        return report

    def assert_effective(self) -> Dict[str, Dict[str, Any]]:
        """Raise if any active plugin provably did nothing."""
        report = self.effectiveness_report()
        dead: List[str] = []
        for plugin in self.plugins:
            entry = report[plugin.name]
            if "effective" in entry:
                if not entry["effective"]:
                    dead.append(plugin.name)
                continue
            counters = [
                v for k, v in entry.items()
                if isinstance(v, (int, float)) and k != "installed_hooks"
            ]
            if not entry.get("legit_skip") and not any(
                    v > 0 for v in counters):
                dead.append(plugin.name)
        if dead:
            raise RuntimeError(
                f"LTX-2.5 plugin effectiveness check FAILED: {dead} "
                f"were requested but provably had no effect "
                f"(report: { {n: report[n] for n in dead} }). The "
                f"output was NOT finalized. Check the stack log for "
                f"stage/name-pattern mismatches (ltx25_arch.json)."
            )
        return report
