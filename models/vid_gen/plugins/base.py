"""
Inference-Time Plugin Base — Abstract Interface.

All training-free inference-time DiT modifications inherit from
:class:`InferencePlugin` and compose via :class:`PluginStack`.

Two integration mechanisms with HuggingFace Diffusers pipelines:

1. **Attention processor swap** — ``set_attn_processor()`` injects
   custom attention logic (TeDiO, FreeLong++, BachVid, FreeLOC, LVSA).
2. **Step callback** — ``callback_on_step_end`` modifies latents between
   denoising steps (TeDiO correction, BachVid caching).

Usage::

    from models.vid_gen.plugins.base import PluginStack

    stack = PluginStack([TeDiOPlugin(cfg), RIFLExPlugin(cfg)])
    stack.setup(pipe, num_frames=81, chunk_idx=0)
    output = pipe(..., callback_on_step_end=stack.step_callback,
                  callback_on_step_end_tensor_inputs=["latents"])
    stack.teardown(pipe)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class InferencePlugin(ABC):
    """Base class for training-free inference-time DiT modifications.

    Subclasses implement one or more of:

    - :meth:`setup` / :meth:`teardown` — lifecycle hooks around generation
    - :meth:`on_step_end` — per-denoising-step latent modification
    - :meth:`wrap_attn_processor` — custom attention processor wrapper

    Parameters
    ----------
    config : dict
        Plugin-specific configuration (from ``generation.plugins.<name>``).
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this plugin (e.g. ``'tedio'``)."""
        ...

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
        """Called once *before* generation starts.

        Install hooks, monkey-patch modules, swap attention processors.

        Parameters
        ----------
        pipe : DiffusionPipeline
            The loaded diffusers pipeline (e.g. ``WanVACEPipeline``).
        num_frames : int
            Total *pixel* frames for this generation call.
        chunk_idx : int
            Chunk index in chunked generation (0-based).
        num_inference_steps : int
            Total denoising steps.
        **kwargs
            Extra geometry hints supplied by the caller when available:

            - ``num_latent_frames`` (int): frames after temporal VAE
              compression — this, *not* ``num_frames``, is the temporal
              extent seen by the DiT.
            - ``spatial_tokens_per_frame`` (int): transformer tokens per
              latent frame (after spatial VAE + patchify).
            - ``native_num_latent_frames`` (int): the model's trained
              latent length (e.g. 21 for Wan at 81 pixel frames).
        """

    def teardown(self, pipe: Any) -> None:
        """Called once *after* generation finishes.

        Remove hooks, restore original attention processors.
        """

    def stats(self) -> Dict[str, Any]:
        """Activity record for the run sidecar.

        Plugins whose effect is invisible in the output (guidance
        that may silently no-op) override this so a run can be
        audited without re-reading DEBUG logs.  ``teardown``
        cannot carry it: PluginStack discards its return value.
        """
        return {}

    # ------------------------------------------------------------------
    # Per-step callback
    # ------------------------------------------------------------------

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Called at the end of each denoising step.

        Modify and return ``callback_kwargs`` (which contains ``latents``
        and any other tensors requested via
        ``callback_on_step_end_tensor_inputs``).

        Default implementation is a no-op passthrough.
        """
        return callback_kwargs

    # ------------------------------------------------------------------
    # Callback tensor inputs
    # ------------------------------------------------------------------

    def extra_callback_tensor_inputs(self) -> List[str]:
        """Extra tensor names to request via
        ``callback_on_step_end_tensor_inputs`` (beyond ``latents``).

        Override when :meth:`on_step_end` needs to read or modify other
        pipeline tensors (e.g. ``prompt_embeds``).  The caller filters
        the request against the pipeline's supported tensor inputs.
        """
        return []

    # ------------------------------------------------------------------
    # Attention processor
    # ------------------------------------------------------------------

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        """Return a wrapped attention processor for the given block, or None.

        When non-None, the returned processor replaces
        ``original_processor`` for transformer block ``block_idx``.
        The wrapper should delegate to ``original_processor`` for the
        core QKV computation and add its own logic around it.

        Parameters
        ----------
        original_processor : Any
            The processor currently installed for this attention module.
        block_idx : int
            Transformer block index parsed from the processor key
            (-1 if it could not be determined).
        processor_key : str
            Full processor key, e.g. ``"blocks.5.attn1.processor"``.
            Use :func:`is_temporal_self_attention` to filter.

        Default returns None (keep original processor).
        """
        return None


def iter_pipe_transformers(pipe: Any):
    """Yield ``(attr_name, transformer)`` for every active transformer.

    Wan 2.2 two-stage pipelines run a second transformer
    (``transformer_2``) for part of the noise schedule.  Plugins that
    hook or patch a transformer must instrument every one of them or
    they silently stop working after the pipeline's model switch.
    """
    seen_ids = set()
    for attr in ("transformer", "transformer_2"):
        transformer = getattr(pipe, attr, None)
        if transformer is not None and id(transformer) not in seen_ids:
            seen_ids.add(id(transformer))
            yield attr, transformer


def is_temporal_self_attention(processor_key: str) -> bool:
    """True if a processor key belongs to a main-branch self-attention module.

    Temporal plugins should only wrap the DiT's *self*-attention over
    video tokens.  This excludes:

    - Cross-attention (``attn2`` in Wan blocks) — attends to text tokens,
      sequence length differs from the video token count.
    - VACE conditioning blocks (``vace_blocks.*``) — process the control
      stream, not the generated video stream.
    """
    key = processor_key.lower()
    if "vace" in key:
        return False
    if "attn2" in key or "cross" in key:
        return False
    return True


class PluginStack:
    """Composes multiple :class:`InferencePlugin` instances into a single
    lifecycle manager.

    Plugins are applied in order: ``setup`` is called first-to-last,
    ``teardown`` is called last-to-first (stack unwinding), and
    ``on_step_end`` is chained first-to-last (each plugin sees the
    output of the previous).

    Parameters
    ----------
    plugins : list of InferencePlugin
        Ordered list of active plugins.
    """

    def __init__(self, plugins: List[InferencePlugin]):
        self.plugins = plugins
        # Per-transformer saved processors: {attr_name: {proc_key: proc}}.
        self._original_processors: Optional[Dict[str, Dict[str, Any]]] = None
        # Cross-plugin blackboard.  Persists across chunks (like the stack
        # itself) so estimator plugins can publish per-step maps that
        # consumer plugins read (e.g. ug_future → tedio).  Plugins receive
        # it as the ``shared`` setup kwarg and must namespace their keys
        # ("<plugin>/<key>").  The reserved key ``probe_active`` is set by
        # TTO plugins around their gradient probe re-forwards so capture
        # hooks can ignore probe transformer calls.
        self.shared: Dict[str, Any] = {}

    @property
    def is_empty(self) -> bool:
        """True if no plugins are active."""
        return len(self.plugins) == 0

    @property
    def names(self) -> List[str]:
        """Names of active plugins."""
        return [p.name for p in self.plugins]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(self, pipe: Any, **kwargs) -> None:
        """Setup all plugins and install composed attention processors.

        Transactional: if any plugin's setup (or processor installation)
        fails, already-initialized plugins are torn down in reverse order
        and any installed processors are restored before re-raising, so a
        partial failure never leaves hooks or patches on the pipeline.
        """
        if self.is_empty:
            return

        names = ", ".join(self.names)
        logger.info("PluginStack.setup: activating [%s]", names)

        # 1. Call setup on each plugin (all plugins get the shared
        #    blackboard; those that ignore it are unaffected).
        kwargs.setdefault("shared", self.shared)
        self.shared["probe_active"] = False
        completed: List[InferencePlugin] = []
        try:
            for plugin in self.plugins:
                plugin.setup(pipe, **kwargs)
                completed.append(plugin)

            # 2. Compose attention processors if any plugin provides
            #    wrappers.
            self._install_attn_processors(pipe)
        except Exception:
            logger.error(
                "PluginStack.setup failed — rolling back %d already-"
                "initialized plugin(s).", len(completed),
            )
            self._restore_attn_processors(pipe)
            for plugin in reversed(completed):
                try:
                    plugin.teardown(pipe)
                except Exception as e:
                    logger.warning(
                        "PluginStack: rollback teardown of %s failed: %s",
                        plugin.name, e,
                    )
            raise

    def teardown(self, pipe: Any) -> None:
        """Teardown all plugins in reverse order and restore processors."""
        if self.is_empty:
            return

        # Restore original attention processors first
        self._restore_attn_processors(pipe)

        # Teardown in reverse order (stack unwinding)
        for plugin in reversed(self.plugins):
            try:
                plugin.teardown(pipe)
            except Exception as e:
                logger.warning(
                    "PluginStack: %s.teardown() failed: %s",
                    plugin.name, e,
                )

    def stats(self) -> Dict[str, Any]:
        """Collect every plugin's activity record, keyed by name."""
        out: Dict[str, Any] = {}
        for plugin in self.plugins:
            try:
                rec = plugin.stats()
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "PluginStack: %s.stats() failed: %s",
                    plugin.name, e,
                )
                continue
            if rec:
                out[plugin.name] = rec
        return out

    # ------------------------------------------------------------------
    # Step callback
    # ------------------------------------------------------------------

    def extra_callback_tensor_inputs(self) -> List[str]:
        """Union of all plugins' extra callback tensor requests."""
        names: List[str] = []
        for plugin in self.plugins:
            for name in plugin.extra_callback_tensor_inputs():
                if name not in names:
                    names.append(name)
        return names

    def step_callback(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Chain all plugins' on_step_end in order."""
        for plugin in self.plugins:
            callback_kwargs = plugin.on_step_end(
                pipe, step_index, timestep, callback_kwargs,
            )
        return callback_kwargs

    # ------------------------------------------------------------------
    # Attention processor management
    # ------------------------------------------------------------------

    def _install_attn_processors(self, pipe: Any) -> None:
        """Compose and install custom attention processors from all plugins.

        Instruments every active transformer (``transformer`` and, on
        two-stage pipelines, ``transformer_2``).
        """
        transformers = list(iter_pipe_transformers(pipe))
        if not transformers:
            logger.debug("PluginStack: no transformer found, skipping "
                         "attention processor installation.")
            return

        # Check whether any plugin actually wants to wrap processors.
        wants_processors = any(
            type(p).wrap_attn_processor is not InferencePlugin.wrap_attn_processor
            for p in self.plugins
        )

        saved: Dict[str, Dict[str, Any]] = {}
        total_modified = 0
        total_blocks = 0
        for attr, transformer in transformers:
            # Save original processors for restoration
            try:
                originals = dict(transformer.attn_processors)
            except Exception as e:
                if wants_processors:
                    # This is fatal for attention-based plugins — say so
                    # loudly instead of silently degrading to a no-op.
                    logger.error(
                        "PluginStack: %s does not expose attn_processors "
                        "(%s). Attention-based plugins [%s] will have NO "
                        "effect on it. Your diffusers version may use a "
                        "refactored Wan attention implementation "
                        "incompatible with processor swapping.",
                        attr, e,
                        ", ".join(p.name for p in self.plugins),
                    )
                continue

            # Build wrapped processors
            new_processors = {}
            for key, original in originals.items():
                # Determine block index from the key
                # (e.g. "blocks.5.attn.processor")
                block_idx = self._parse_block_idx(key)

                # Apply each plugin's wrapper in order (outer wraps inner)
                current = original
                for plugin in self.plugins:
                    wrapper = plugin.wrap_attn_processor(
                        current, block_idx, processor_key=key,
                    )
                    if wrapper is not None:
                        current = wrapper

                new_processors[key] = current

            # Only install if at least one processor was modified
            n_modified = sum(
                1 for k in new_processors
                if new_processors[k] is not originals[k]
            )
            if n_modified:
                # Publish restoration state BEFORE mutating the
                # transformer: if this set_attn_processor (or a later
                # transformer's) fails mid-way, the rollback in setup()
                # can still restore everything modified so far.
                saved[attr] = originals
                self._original_processors = saved
                transformer.set_attn_processor(new_processors)
                total_modified += n_modified
                total_blocks += len(new_processors)

        if not saved:
            self._original_processors = None
        if total_modified:
            logger.info(
                "PluginStack: installed %d custom attention processors "
                "(%d total blocks across %d transformer(s)).",
                total_modified, total_blocks, len(saved),
            )

    def _restore_attn_processors(self, pipe: Any) -> None:
        """Restore original attention processors on every transformer."""
        if self._original_processors is None:
            return

        try:
            for attr, originals in self._original_processors.items():
                transformer = getattr(pipe, attr, None)
                if transformer is None:
                    continue
                try:
                    transformer.set_attn_processor(originals)
                    logger.debug(
                        "PluginStack: restored original attention "
                        "processors on %s.", attr,
                    )
                except Exception as e:
                    logger.warning(
                        "PluginStack: failed to restore attention "
                        "processors on %s: %s", attr, e,
                    )
        finally:
            self._original_processors = None

    @staticmethod
    def _parse_block_idx(processor_key: str) -> int:
        """Extract the transformer block index from an attn processor key.

        Keys typically look like ``"blocks.5.attn.processor"`` or
        ``"transformer_blocks.12.attn1.processor"``.

        Returns -1 if the block index cannot be determined.
        """
        import re
        match = re.search(r"blocks?\.(\d+)\.", processor_key)
        if match:
            return int(match.group(1))
        return -1
