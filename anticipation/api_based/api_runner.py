"""
API-backed MLLM runner for the anticipation pipelines.

:class:`APIVLMRunner` duck-types the query surface of
:class:`anticipation.common.vlm_runner.VLMRunner` over an OpenAI-compatible
chat-completions API, so the existing pipelines
(``zeroshot_pipeline``, ``detection_pipeline``, ``anticipation_pipeline``)
run **unchanged** against cloud models (DashScope, Moonshot, OpenRouter).

Interface parity and graceful degradations:

===================  =====================================================
``query``            chat completion; frames sent as base64 data URIs
``query_text``       same, no images
``query_json``       same + tolerant JSON extraction (``strict`` supported)
``query_with_logprobs``  returns ``(text, None)`` — chat APIs expose no
                     usable multimodal logprobs, so the logit-grounded
                     confidence signal is skipped (pipelines handle
                     ``token_info=None`` already)
``sample``           ``k`` sequential completions at the given temperature
``yes_no``           returns ``None`` — the P(True) probe needs token
                     logprobs; callers fall back to other signals
``enable_concurrency``  returns ``True`` — HTTP calls are naturally
                     concurrent; a per-model semaphore bounds in-flight
                     requests instead of a vLLM batching gateway
===================  =====================================================

Reuses (never modifies) :mod:`anticipation.groundtruth.openrouter_client`
for transport/retries and :mod:`anticipation.common.vlm_runner` for JSON
parsing.

Frames are encoded to data URIs **once per PIL image** (memoized on the
image object): the autoregressive rollouts re-send the same context frames
on every one of their K steps, so per-call re-encoding would dominate.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from anticipation.api_based.api_config import APIModelSpec
from anticipation.common.vlm_runner import VLMParseError, parse_json_from_response
from anticipation.groundtruth.openrouter_client import (
    OpenRouterClient,
    OpenRouterConfig,
    encode_image,
)

logger = logging.getLogger(__name__)

#: Attribute used to memoize the base64 data URI on a PIL image object.
_URI_ATTR = "_api_data_uri"


class APIVLMRunner:
    """Uniform query interface over one OpenAI-compatible cloud MLLM.

    Parameters
    ----------
    spec : APIModelSpec
        Provider + sampling settings (from ``scripts.anticipation.api_models``).
    max_new_tokens : int
        Generation budget; used when ``spec.max_tokens`` is unset (mirrors
        how the local ``VLMRunner`` receives ``cfg.max_new_tokens``).
    """

    def __init__(self, spec: APIModelSpec, max_new_tokens: int = 2048):
        self.spec = spec
        #: Registry key — used for output dirs, ThinkingCache namespaces and
        #: ``GlobalPrediction.vlm_model`` (same role as VLMRunner.vlm_model).
        self.vlm_model = spec.key
        self.max_new_tokens = int(spec.max_tokens or max_new_tokens)
        self._or_cfg = OpenRouterConfig(
            base_url=spec.base_url,
            api_key_env=spec.api_key_env,
            max_tokens=self.max_new_tokens,
            temperature=spec.temperature,
            top_p=spec.top_p,
            timeout_sec=spec.timeout_sec,
            max_retries=spec.max_retries,
            retry_base_delay_sec=spec.retry_base_delay_sec,
            referer=spec.referer,
            app_title=spec.app_title,
            response_format_json=spec.response_format_json,
            extra_body=dict(spec.extra_body),
        )
        # One client (requests.Session) per thread; a shared semaphore caps
        # total in-flight requests per model across all segment workers.
        self._tls = threading.local()
        self._sem = threading.BoundedSemaphore(spec.max_concurrent_requests)

    # ── Lifecycle ────────────────────────────────────────────────────
    def load(self) -> "APIVLMRunner":
        """Fail fast when the API key is missing; no weights to load."""
        self._client()._api_key()   # raises OpenRouterError with instructions
        logger.info(
            "APIVLMRunner ready: %s -> %s @ %s (max_tokens=%d, "
            "max_concurrent=%d)",
            self.vlm_model, self.spec.model, self.spec.base_url,
            self.max_new_tokens, self.spec.max_concurrent_requests,
        )
        return self

    def unload(self) -> None:
        """Nothing persistent to release (sessions die with their threads)."""

    def enable_concurrency(self, window_ms: int = 30, max_batch: int = 16) -> bool:
        """Concurrent segment workers are always supported over HTTP.

        The vLLM micro-batching gateway does not apply here; the per-model
        semaphore (``max_concurrent_requests``) is the throttle instead.
        """
        return True

    # ── Internals ────────────────────────────────────────────────────
    def _client(self) -> OpenRouterClient:
        cli = getattr(self._tls, "client", None)
        if cli is None:
            cli = OpenRouterClient(self._or_cfg)
            self._tls.client = cli
        return cli

    def _encode_frames(self, frames: Optional[List[Any]]) -> List[str]:
        """PIL images → base64 data URIs, memoized per image object."""
        uris: List[str] = []
        for img in frames or []:
            if isinstance(img, str):        # already a data URI
                uris.append(img)
                continue
            uri = getattr(img, _URI_ATTR, None)
            if uri is None:
                uri = encode_image(img, quality=self.spec.jpeg_quality)
                try:
                    setattr(img, _URI_ATTR, uri)
                except Exception:           # exotic image types: skip memo
                    pass
            uris.append(uri)
        return uris

    def _build_content(self, prompt: str,
                       frames: Optional[List[Any]]) -> List[Dict[str, Any]]:
        """Multimodal ``content`` array — images FIRST by default.

        The frames are identical across a segment's K rollout calls while
        the text tail (prev_step, target timestamp) changes each call, so
        putting the image blocks before the text maximizes the provider
        prompt-cache prefix (DashScope implicit cache / Moonshot automatic
        caching / OpenRouter passthrough).  Set ``images_first: false`` on a
        model spec to restore text-first ordering.
        """
        image_blocks: List[Dict[str, Any]] = [
            {"type": "image_url",
             "image_url": {"url": uri, "detail": self.spec.image_detail}}
            for uri in self._encode_frames(frames)
        ]
        text_block = {"type": "text", "text": prompt}
        if self.spec.images_first:
            return image_blocks + [text_block]
        return [text_block] + image_blocks

    def _chat(
        self,
        prompt: str,
        frames: Optional[List[Any]],
        *,
        temperature: Optional[float] = None,
    ) -> str:
        messages = [{"role": "user", "content": self._build_content(prompt, frames)}]
        with self._sem:
            res = self._client().chat_full(
                self.spec.model, messages,
                max_tokens=self.max_new_tokens, temperature=temperature,
            )
        if res.get("finish_reason") == "length":
            logger.warning(
                "chat[%s]: completion truncated (finish_reason=length, "
                "max_tokens=%d) — response is likely unparseable; consider "
                "raising max_tokens for this model.",
                self.spec.model, self.max_new_tokens,
            )
        return res.get("text", "")

    # ── Queries (VLMRunner-compatible surface) ───────────────────────
    def query(self, prompt: str, frames: Optional[List[Any]] = None) -> str:
        """Query with an optional list of PIL images; returns raw text."""
        frames = frames or []
        logger.debug("APIVLMRunner.query: prompt_len=%d, n_frames=%d",
                     len(prompt), len(frames))
        text = self._chat(prompt, frames)
        logger.debug("APIVLMRunner.query: response_len=%d", len(text))
        return text

    def query_text(self, prompt: str) -> str:
        """Text-only query (no images)."""
        return self.query(prompt, frames=[])

    def query_json(
        self, prompt: str, frames: Optional[List[Any]] = None,
        *, strict: bool = False,
    ) -> Dict[str, Any]:
        """Query and parse the response as JSON (tolerant).

        When *strict* is True, raises :class:`VLMParseError` on parse failure
        instead of returning the error dict.
        """
        parsed = parse_json_from_response(self.query(prompt, frames))
        if strict and parsed.get("parse_error"):
            raise VLMParseError(parsed.get("raw_response", ""))
        return parsed

    # ── Confidence-grounding queries ─────────────────────────────────
    def query_with_logprobs(
        self, prompt: str, frames: Optional[List[Any]] = None
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Query; token logprobs are unavailable over chat APIs → ``None``.

        Callers (confidence estimation) skip the logit signal on ``None``,
        exactly as they do for the local transformers backend.
        """
        return self.query(prompt, frames), None

    def sample(
        self,
        prompt: str,
        frames: Optional[List[Any]] = None,
        k: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> List[str]:
        """Draw ``k`` independent generations (self-consistency confidence).

        ``k`` sequential completions at *temperature*; ``top_p`` follows the
        model spec (per-call top_p override is not part of the shared client).
        """
        if top_p != self.spec.top_p:
            logger.debug(
                "APIVLMRunner.sample: requested top_p=%.2f ignored "
                "(spec top_p=%.2f applies).", top_p, self.spec.top_p,
            )
        return [
            self._chat(prompt, frames, temperature=temperature)
            for _ in range(max(1, int(k)))
        ]

    def yes_no(
        self, prompt: str, frames: Optional[List[Any]] = None
    ) -> Optional[float]:
        """P(Yes) needs token logprobs — unavailable here, so ``None``.

        Callers treat ``None`` as "signal unavailable" and fall back to the
        sampling/verbalized confidence signals.
        """
        return None
