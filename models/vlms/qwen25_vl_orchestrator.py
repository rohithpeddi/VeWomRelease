"""
Qwen25VLOrchestrator — Adapter wrapping VLMBackend for text-only orchestration.

Exposes the same ``generate_text()`` interface as ``Qwen36Model`` and
``KimiK26Model`` so it can be used as a drop-in orchestrator LLM.
Useful for testing on smaller devices (7B vs 35B+).

Usage::

    from models.qwen25_vl_orchestrator import Qwen25VLOrchestrator

    model = Qwen25VLOrchestrator()
    model.load()
    plan_json = model.generate_text("Classify this question...", system_prompt=...)
    model.unload()
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class Qwen25VLOrchestrator:
    """Adapter that wraps :class:`VLMBackend` for text-only orchestration.

    The orchestrator only needs ``generate_text()`` — image/video
    understanding is NOT used during plan synthesis.  This adapter
    translates the ``generate_text()`` call into a ``query_batch()``
    call on the underlying vLLM-based ``VLMBackend``.

    Parameters
    ----------
    model_name : str or None
        Override the VLM model key in ``perception.yaml``.
        Defaults to ``"qwen25_vl_7b"``.
    """

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or "qwen25_vl_7b"
        self._backend = None

    def load(self) -> None:
        """Create and load the underlying VLMBackend."""
        if self._backend is not None:
            logger.info("Qwen25VLOrchestrator already loaded.")
            return

        # Lazy import to avoid circular deps and heavy imports at module level
        from evaluation.tools.backends.vlm_backend import VLMBackend

        self._backend = VLMBackend.from_config(self._model_name)
        self._backend.load()
        logger.info(
            "Qwen25VLOrchestrator loaded (model=%s)", self._model_name
        )

    def unload(self) -> None:
        """Unload the underlying VLMBackend and free GPU memory."""
        if self._backend is not None:
            self._backend.unload()
            self._backend = None
            logger.info("Qwen25VLOrchestrator unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None and self._backend.is_loaded

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = True,
        max_new_tokens: int = 2048,
        preset: Optional[str] = None,
        **sampling_kwargs,
    ) -> str:
        """Generate text from a text-only prompt.

        Translates to a single-item ``query_batch()`` call on the
        underlying ``VLMBackend``.  The ``system_prompt`` is prepended
        to the user prompt since vLLM's offline API does not natively
        support system messages in the same way.

        Parameters
        ----------
        prompt : str
            The user's text prompt.
        system_prompt : str, optional
            System instruction prepended to the prompt.
        enable_thinking : bool
            Ignored — Qwen 2.5 VL 7B does not support thinking mode.
        max_new_tokens : int
            Ignored — controlled by VLMBackend's SamplingParams.
        preset : str, optional
            Ignored — controlled by VLMBackend's SamplingParams.
        **sampling_kwargs
            Ignored.

        Returns
        -------
        str
            Generated text response.
        """
        if self._backend is None:
            raise RuntimeError(
                "Qwen25VLOrchestrator not loaded. Call load() first."
            )

        # Build combined prompt with system instructions
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt

        # Use a tiny transparent 1x1 pixel image as placeholder since
        # VLMBackend.query_batch requires at least one image per prompt.
        # We create it inline to avoid file I/O.
        from PIL import Image

        placeholder = Image.new("RGB", (16, 16), (255, 255, 255))

        results = self._backend.query_batch(
            prompts=[full_prompt],
            images_per_prompt=[[placeholder]],
        )

        return results[0] if results else ""
