"""
Model-agnostic MLLM runner for the anticipation pipelines.

Wraps :class:`models.vlms.context_compressor.VLMStateMemory` so that **any** VLM
wired in the codebase (``qwen25_vl_7b``, ``qwen36``, ``keyevl``,
``internvl35``, ``internvl``, ``llava_ov``, ``ovis``) can be selected with a
single string and queried uniformly — both for multi-image prompts and
text-only prompts.

This replaces the per-stage, hardcoded ``Qwen2_5_VLForConditionalGeneration``
loading in the original ``s1``/``s2``/``s3`` scripts.

Usage::

    runner = VLMRunner("qwen36", device="cuda:0", max_new_tokens=2048)
    runner.load()
    text = runner.query(prompt, frames)        # frames: list[PIL.Image]
    text = runner.query_text(prompt)           # no images
    obj  = runner.query_json(prompt, frames)   # parsed dict (tolerant)
    runner.unload()
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def parse_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract a JSON object/array from a noisy VLM response.

    Handles direct JSON, fenced ```json blocks, and the first balanced
    ``{...}`` / ``[...]`` span (string-aware brace matching).  Returns
    ``{"raw_response": ..., "parse_error": True}`` on failure.
    """
    if not response_text:
        return {"raw_response": "", "parse_error": True}

    text = response_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        start = text.find(start_ch)
        if start == -1:
            continue
        count = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            c = text[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                in_string = not in_string
                continue
            if not in_string:
                if c == start_ch:
                    count += 1
                elif c == end_ch:
                    count -= 1
                    if count == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break

    logger.warning("Failed to parse JSON from response: %s", text[:200])
    return {"raw_response": response_text, "parse_error": True}


def coerce_json_dict(parsed: Any) -> Dict[str, Any]:
    """Coerce a tolerant-parse result to a dict.

    Callers of :func:`parse_json_from_response` expect a JSON object, but
    models sometimes emit a one-element array wrapper (``[{...}]``) or a bare
    list/scalar — calling ``.get`` on those crashes the segment
    (``'list' object has no attribute 'get'``).  Unwrap the single-dict
    wrapper; flag every other non-dict shape as a parse error so the segment
    is retried on the next run instead of crashing.
    """
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        dict_items = [x for x in parsed if isinstance(x, dict)]
        if len(dict_items) == 1:
            return dict_items[0]
    return {
        "raw_response": json.dumps(parsed, ensure_ascii=False, default=str),
        "parse_error": True,
    }


class VLMParseError(RuntimeError):
    """Raised when a VLM response cannot be parsed as valid JSON."""

    def __init__(self, raw_response: str):
        self.raw_response = raw_response
        super().__init__(f"VLM JSON parse failed (first 200 chars): {raw_response[:200]}")


# ── Capacity errors (context overflow / GPU memory) ──────────────────
# Error-message markers for failures that chunking the frames can fix:
# vLLM rejecting a prompt longer than max_model_len (e.g. InternVL dynamic
# tiling expanding 16 frames past 32768 tokens) and GPU memory exhaustion.
_CAPACITY_ERROR_MARKERS = (
    "longer than the maximum model length",   # vLLM prompt > max_model_len
    "max_model_len",
    "out of memory",                          # CUDA / vLLM OOM
    "no available memory",
    "insufficient memory",
)


def _is_capacity_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _CAPACITY_ERROR_MARKERS)


#: Summarization prompt for frames dropped by the capacity fallback —
#: mirrors frames._BATCH_SUMMARY_PROMPT so the injected context reads the same.
_CHUNK_SUMMARY_PROMPT = (
    "You are viewing {n_frames} earlier frames from the same video "
    "(chunk {chunk_idx}/{total_chunks}; the most recent frames follow in a "
    "separate query). Describe what is happening in these frames in detail: "
    "the scene, objects present, the activity being performed, and any notable "
    "state changes or movements. Be specific and factual. This description "
    "will be used as prior context for analyzing the later frames."
)


class VLMRunner:
    """Uniform interface for querying any wired VLM.

    Parameters
    ----------
    vlm_model : str
        Model key (resolved by ``VLMStateMemory`` / ``perception.yaml``).
    device : str
        GPU device (e.g. ``"cuda:0"``).
    max_new_tokens : int
        Generation budget for text-only queries (image queries use the
        backend default unless the backend honours this).
    """

    def __init__(
        self,
        vlm_model: str,
        device: str = "cuda:0",
        max_new_tokens: int = 2048,
        vlm_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.vlm_model = vlm_model
        self.device = device
        self.max_new_tokens = max_new_tokens
        # Machine-specific engine overrides (deep-merged over the model's
        # perception.yaml entry) — from scripts.anticipation.vlm_overrides.
        self.vlm_overrides = dict(vlm_overrides or {})
        self._state_memory = None
        self._gateway = None  # BatchGateway when concurrent segment workers run
        # Count of queries that succeeded only after the capacity fallback
        # chunked their frames (context overflow / OOM) — for run reporting.
        self.capacity_fallbacks = 0

    # ── Lifecycle ────────────────────────────────────────────────────
    def load(self) -> "VLMRunner":
        from models.vlms.context_compressor import VLMStateMemory

        self._state_memory = VLMStateMemory(
            vlm_model=self.vlm_model, vlm_device=self.device,
            config_overrides=self.vlm_overrides,
        )
        self._state_memory._ensure_loaded()
        logger.info("VLMRunner ready: %s on %s", self.vlm_model, self.device)
        return self

    def unload(self) -> None:
        if self._gateway is not None:
            try:
                self._gateway.shutdown()
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("Gateway shutdown failed: %s", exc)
            self._gateway = None
        if self._state_memory is not None:
            try:
                self._state_memory.unload()
            except Exception as exc:  # pragma: no cover - best effort
                logger.warning("Unload failed for %s: %s", self.vlm_model, exc)
            self._state_memory = None

    # ── Concurrency (micro-batching gateway) ─────────────────────────
    def enable_concurrency(self, window_ms: int = 30, max_batch: int = 16) -> bool:
        """Route this runner's queries through a :class:`BatchGateway`.

        Call once before spawning concurrent segment workers.  Requests made
        from multiple threads then coalesce into single batched vLLM calls
        (real batches instead of batches of 1) and the backend is never
        touched from more than one thread.

        Returns ``True`` when enabled; ``False`` on the transformers backend
        (no batched API — callers must stay sequential).
        """
        if self._state_memory is None:
            self.load()
        if self._state_memory._backend_type != "vllm":
            logger.warning(
                "enable_concurrency: backend for %s is '%s' (not vllm) — "
                "concurrent segment workers are unsupported; staying sequential.",
                self.vlm_model, self._state_memory._backend_type,
            )
            return False
        if self._gateway is None:
            from anticipation.common.batch_gateway import BatchGateway
            self._gateway = BatchGateway(window_ms=window_ms, max_batch=max_batch)
            logger.info("VLMRunner: micro-batching gateway enabled "
                        "(window=%dms, max_batch=%d).", window_ms, max_batch)
        return True

    # ── Capacity fallback (chunk frames on context/memory errors) ────
    def _call_with_capacity_fallback(
        self, fn: Callable[[str, List[Any]], Any], prompt: str,
        frames: List[Any], *, label: str, _retried_same: bool = False,
    ) -> Any:
        """Run ``fn(prompt, frames)``, chunking the frames on capacity errors.

        Capacity errors (vLLM context-window overflow, GPU OOM) are retried:
        first once unchanged — through the BatchGateway a co-batched oversized
        request fails every caller in the batch, so this call may be an
        innocent victim — then by halving the frame count.  The dropped
        earlier frames are VLM-summarized in chunks (mirroring
        ``frames.prepare_batched_frames``) and injected as text context, so
        the retried call sees the most recent frames plus a summary instead
        of failing the whole segment.
        """
        try:
            return fn(prompt, frames)
        except Exception as exc:
            if not _is_capacity_error(exc):
                raise
            if not _retried_same:
                logger.warning(
                    "VLMRunner.%s: capacity error (%s) — retrying once "
                    "unchanged (may be co-batched with an oversized request).",
                    label, str(exc)[:160],
                )
                return self._call_with_capacity_fallback(
                    fn, prompt, frames, label=label, _retried_same=True,
                )
            if len(frames) <= 1:
                raise
            keep = max(1, len(frames) // 2)
            early, recent = frames[:len(frames) - keep], frames[len(frames) - keep:]
            logger.warning(
                "VLMRunner.%s: capacity error persists with %d frames — "
                "chunking to the %d most recent + summarized context. (%s)",
                label, len(frames), keep, str(exc)[:160],
            )
            self.capacity_fallbacks += 1
            context = self._summarize_early_frames(early, keep)
            new_prompt = f"{context}\n\n{prompt}" if context else prompt
            return self._call_with_capacity_fallback(
                fn, new_prompt, recent, label=label, _retried_same=True,
            )

    def _summarize_early_frames(self, early: List[Any], chunk_size: int) -> str:
        """Summarize dropped frames in ≤``chunk_size`` chunks; returns a
        context block (or ``""``). Summary queries run through :meth:`query`,
        so they inherit the same capacity fallback recursively."""
        if not early:
            return ""
        n_chunks = (len(early) + chunk_size - 1) // chunk_size
        summaries: List[str] = []
        for i in range(n_chunks):
            chunk = early[i * chunk_size:(i + 1) * chunk_size]
            prompt = _CHUNK_SUMMARY_PROMPT.format(
                n_frames=len(chunk), chunk_idx=i + 1, total_chunks=n_chunks,
            )
            try:
                text = self.query(prompt, chunk).strip()
            except Exception as exc:
                logger.warning("VLMRunner: chunk %d/%d summarization failed: %s",
                               i + 1, n_chunks, str(exc)[:160])
                text = f"({len(chunk)} earlier frames — summarization failed)"
            summaries.append(f"### Earlier chunk {i + 1}/{n_chunks}\n{text}")
        return (
            "## PRIOR VIDEO CONTEXT (auto-chunked after a context/memory error)\n"
            f"The following summarizes {len(early)} earlier frames that could "
            "not be attached to this query; the frames you see are the most "
            "recent ones (nearest the decision point).\n\n"
            + "\n\n".join(summaries)
        )

    # ── Queries ──────────────────────────────────────────────────────
    def query(self, prompt: str, frames: Optional[List[Any]] = None) -> str:
        """Query with an optional list of PIL images; returns raw text."""
        if self._state_memory is None:
            self.load()
        sm = self._state_memory
        frames = frames or []
        logger.debug("VLMRunner.query: prompt_len=%d, n_frames=%d", len(prompt), len(frames))

        def _do(p: str, imgs: List[Any]) -> str:
            if sm._backend_type == "vllm":
                kwargs = {"max_tokens": self.max_new_tokens}
                if self._gateway is not None:
                    return self._gateway.submit(
                        ("query", self.max_new_tokens),
                        lambda ps, batch_imgs: sm._backend.query_batch(
                            prompts=ps, images_per_prompt=batch_imgs,
                            sampling_kwargs=kwargs,
                        ),
                        p, imgs,
                    )
                results = sm._backend.query_batch(
                    prompts=[p], images_per_prompt=[imgs],
                    sampling_kwargs=kwargs,
                )
                return results[0] if results else ""
            # transformers backend (text-only passes an empty image list)
            return sm._query_transformers(p, imgs,
                                          max_new_tokens=self.max_new_tokens)

        text = self._call_with_capacity_fallback(_do, prompt, frames, label="query")
        logger.debug("VLMRunner.query: response_len=%d", len(text))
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
        parsed = coerce_json_dict(parse_json_from_response(self.query(prompt, frames)))
        if strict and parsed.get("parse_error"):
            raise VLMParseError(parsed.get("raw_response", ""))
        return parsed

    # ── Confidence-grounding queries ─────────────────────────────────
    def query_with_logprobs(
        self, prompt: str, frames: Optional[List[Any]] = None
    ) -> tuple[str, Optional[Dict[str, Any]]]:
        """Query and also return per-token logprobs (for logit-grounded conf.).

        Returns ``(raw_text, token_info)`` where ``token_info`` is
        ``{"text", "pieces", "logprobs"}`` on the vLLM backend, or ``None`` on
        the transformers backend (which does not expose token logprobs here) —
        in which case the caller simply skips the logit signal.
        """
        if self._state_memory is None:
            self.load()
        sm = self._state_memory
        frames = frames or []

        if sm._backend_type == "vllm" and hasattr(
            sm._backend, "query_batch_logprobs"
        ):
            logger.debug("VLMRunner.query_with_logprobs: calling query_batch_logprobs")

            def _do(p: str, imgs: List[Any]):
                if self._gateway is not None:
                    info = self._gateway.submit(
                        ("logprobs", self.max_new_tokens),
                        lambda ps, batch_imgs: sm._backend.query_batch_logprobs(
                            prompts=ps, images_per_prompt=batch_imgs,
                            max_tokens=self.max_new_tokens,
                        ),
                        p, imgs,
                    )
                    return (info.get("text", ""), info) if info else ("", None)
                results = sm._backend.query_batch_logprobs(
                    prompts=[p], images_per_prompt=[imgs],
                    max_tokens=self.max_new_tokens,
                )
                if results:
                    info = results[0]
                    logger.debug("VLMRunner.query_with_logprobs: got %d logprob entries",
                                 len(info.get("logprobs", [])))
                    return info.get("text", ""), info
                return "", None

            return self._call_with_capacity_fallback(
                _do, prompt, frames, label="query_with_logprobs",
            )
        # transformers backend — no logprobs available; fall back to plain text.
        return self.query(prompt, frames), None

    def sample(
        self,
        prompt: str,
        frames: Optional[List[Any]] = None,
        k: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> List[str]:
        """Draw ``k`` independent generations (for distribution-grounded conf.).

        On the transformers backend the requested ``temperature``/``top_p``
        cannot be honored (``_query_transformers`` exposes no sampling
        knobs), so repeated queries would return near-deterministic
        duplicates and report artificially high agreement.  That path now
        returns ``[]`` — the caller treats the sampling signal as
        *unavailable* rather than fabricating consensus.
        """
        if self._state_memory is None:
            self.load()
        sm = self._state_memory
        frames = frames or []

        if sm._backend_type == "vllm" and hasattr(sm._backend, "sample_batch"):
            def _do(p: str, imgs: List[Any]) -> List[str]:
                if self._gateway is not None:
                    return self._gateway.submit(
                        ("sample", k, temperature, top_p, self.max_new_tokens),
                        lambda ps, batch_imgs: sm._backend.sample_batch(
                            prompts=ps, images_per_prompt=batch_imgs,
                            k=k, temperature=temperature, top_p=top_p,
                            max_tokens=self.max_new_tokens,
                        ),
                        p, imgs,
                    )
                batched = sm._backend.sample_batch(
                    prompts=[p], images_per_prompt=[imgs],
                    k=k, temperature=temperature, top_p=top_p,
                    max_tokens=self.max_new_tokens,
                )
                return batched[0] if batched else []

            return self._call_with_capacity_fallback(_do, prompt, frames, label="sample")
        # transformers fallback: no temperature/top_p plumbing — refusing to
        # return k near-identical generations as if they were samples.
        logger.warning(
            "sample(): transformers backend cannot honor temperature/top_p — "
            "returning no samples (sampling confidence unavailable)."
        )
        return []

    def yes_no(
        self, prompt: str, frames: Optional[List[Any]] = None
    ) -> Optional[float]:
        """Ask a Yes/No question and return ``P(Yes)`` (logit-grounded).

        Used for P(True) self-verification ("Is this prediction correct?").
        Returns ``None`` on the transformers backend (no logprob path here),
        so the caller can fall back to other confidence signals.
        """
        if self._state_memory is None:
            self.load()
        sm = self._state_memory
        frames = frames or []

        if sm._backend_type == "vllm" and hasattr(sm._backend, "yes_no_batch"):
            def _do(p: str, imgs: List[Any]) -> Optional[float]:
                if self._gateway is not None:
                    res = self._gateway.submit(
                        ("yes_no",),
                        lambda ps, batch_imgs: sm._backend.yes_no_batch(
                            prompts=ps, images_per_prompt=batch_imgs,
                        ),
                        p, imgs,
                    )
                    return float(res) if res is not None else None
                res = sm._backend.yes_no_batch(
                    prompts=[p], images_per_prompt=[imgs],
                )
                return float(res[0]) if res else None

            return self._call_with_capacity_fallback(_do, prompt, frames, label="yes_no")
        return None
