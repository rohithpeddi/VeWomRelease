"""
Minimal OpenRouter chat-completions client for ground-truth generation.

OpenRouter exposes an OpenAI-compatible ``/chat/completions`` surface, so any
multimodal model listed there (e.g. ``minimax/minimax-m3``,
``qwen/qwen-2.5-vl-72b-instruct``, ``google/gemini-2.5-pro``) can be queried
with the *same* request shape: a list of ``messages`` whose ``content`` is an
array of ``{"type": "text"}`` / ``{"type": "image_url"}`` blocks.

This client is intentionally dependency-light (``requests`` only, already used
by ``runninghub/api.py``) and mirrors that module's retry conventions. Frames
are sent as base64 ``data:`` URIs — no external hosting required.

The API key is read from an environment variable (default ``OPENROUTER_API_KEY``)
so no secret ever lands in the repo or a config file::

    PowerShell:  $env:OPENROUTER_API_KEY = '<your_openrouter_api_key>'
    bash:        export OPENROUTER_API_KEY=<your_openrouter_api_key>
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import requests
from PIL import Image

logger = logging.getLogger(__name__)

# Retry knobs — same shape as runninghub/api.py.
RETRY_STATUSES = (408, 409, 429, 500, 502, 503, 504)
RETRY_EXCEPTIONS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


class OpenRouterError(RuntimeError):
    """Raised on a non-retryable API error or exhausted retries."""


def encode_image(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    """Encode a PIL image as a base64 ``data:`` URI for the chat API."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    mime = "jpeg" if fmt.upper() == "JPEG" else fmt.lower()
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


@dataclass
class OpenRouterConfig:
    """Provider settings for the OpenRouter client (from ``provider:`` block)."""

    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    max_tokens: int = 8192
    temperature: float = 0.2
    top_p: float = 0.95
    timeout_sec: float = 240.0
    max_retries: int = 5
    retry_base_delay_sec: float = 3.0
    # Optional OpenRouter attribution headers (recommended but not required).
    referer: str = "https://github.com/VideoWorldModelsOOD"
    app_title: str = "VideoWorldOOD-GroundTruth"
    # Ask the provider for a JSON object when the model supports it.
    response_format_json: bool = True
    extra_body: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "OpenRouterConfig":
        d = d or {}
        return cls(
            base_url=str(d.get("base_url", "https://openrouter.ai/api/v1")).rstrip("/"),
            api_key_env=str(d.get("api_key_env", "OPENROUTER_API_KEY")),
            max_tokens=int(d.get("max_tokens", 8192)),
            temperature=float(d.get("temperature", 0.2)),
            top_p=float(d.get("top_p", 0.95)),
            timeout_sec=float(d.get("timeout_sec", 240.0)),
            max_retries=int(d.get("max_retries", 5)),
            retry_base_delay_sec=float(d.get("retry_base_delay_sec", 3.0)),
            referer=str(d.get("referer", "https://github.com/VideoWorldModelsOOD")),
            app_title=str(d.get("app_title", "VideoWorldOOD-GroundTruth")),
            response_format_json=bool(d.get("response_format_json", True)),
            extra_body=dict(d.get("extra_body", {}) or {}),
        )


class OpenRouterClient:
    """Thin OpenAI-compatible chat client for OpenRouter."""

    def __init__(self, cfg: OpenRouterConfig):
        self.cfg = cfg
        self._session = requests.Session()

    def _api_key(self) -> str:
        key = os.environ.get(self.cfg.api_key_env)
        if not key:
            raise OpenRouterError(
                f"Environment variable {self.cfg.api_key_env} is not set.\n"
                f"  PowerShell:  $env:{self.cfg.api_key_env} = '<your_openrouter_api_key>'\n"
                f"  bash:        export {self.cfg.api_key_env}=<your_openrouter_api_key>"
            )
        return key

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.cfg.referer,
            "X-Title": self.cfg.app_title,
        }

    def _with_retries(
        self, call: Callable[[], requests.Response], what: str
    ) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries):
            try:
                resp = call()
                if (
                    resp.status_code in RETRY_STATUSES
                    and attempt < self.cfg.max_retries - 1
                ):
                    delay = self.cfg.retry_base_delay_sec * (2 ** attempt)
                    logger.warning(
                        "%s -> HTTP %d (attempt %d/%d); retrying in %.1fs",
                        what, resp.status_code, attempt + 1,
                        self.cfg.max_retries, delay,
                    )
                    time.sleep(delay)
                    continue
                return resp
            except RETRY_EXCEPTIONS as exc:
                last_exc = exc
                if attempt == self.cfg.max_retries - 1:
                    raise OpenRouterError(f"{what} failed: {exc!r}") from exc
                delay = self.cfg.retry_base_delay_sec * (2 ** attempt)
                logger.warning(
                    "%s raised %r (attempt %d/%d); retrying in %.1fs",
                    what, exc, attempt + 1, self.cfg.max_retries, delay,
                )
                time.sleep(delay)
        raise OpenRouterError(f"{what} exhausted retries; last={last_exc!r}")

    #: body keys that extra_body must never override.
    _RESERVED_BODY_KEYS = ("model", "messages")

    def chat_full(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one chat completion.

        Returns ``{"text": str, "finish_reason": Optional[str]}`` — callers
        MUST check ``finish_reason == "length"``: a truncated completion is
        almost always unparseable JSON and should be retried with fewer
        frames, not treated as a model failure.

        An empty ``text`` with a normal finish_reason is retried once (some
        providers intermittently return empty content on a 200).
        """
        url = f"{self.cfg.base_url}/chat/completions"
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": (
                temperature if temperature is not None else self.cfg.temperature
            ),
            "top_p": self.cfg.top_p,
        }
        if self.cfg.response_format_json:
            body["response_format"] = {"type": "json_object"}
        for k, v in self.cfg.extra_body.items():
            if k in self._RESERVED_BODY_KEYS:
                logger.warning("extra_body key '%s' is reserved — ignored.", k)
                continue
            body[k] = v

        text, finish_reason = "", None
        for attempt in range(2):   # one extra attempt on empty content
            resp = self._with_retries(
                lambda: self._session.post(
                    url, headers=self._headers(), json=body,
                    timeout=self.cfg.timeout_sec,
                ),
                what=f"chat[{model}]",
            )
            if resp.status_code >= 400:
                raise OpenRouterError(
                    f"chat[{model}] HTTP {resp.status_code}: {resp.text[:500]}"
                )
            try:
                data = resp.json()
            except ValueError as exc:
                raise OpenRouterError(
                    f"chat[{model}] non-JSON response: {resp.text[:300]}"
                ) from exc

            if data.get("error"):
                raise OpenRouterError(f"chat[{model}] API error: {data['error']}")
            choices = data.get("choices") or []
            if not choices:
                raise OpenRouterError(f"chat[{model}] empty choices: {data}")
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            msg = choice.get("message", {})
            content = msg.get("content", "")
            # Some providers return content as a list of blocks.
            if isinstance(content, list):
                content = "".join(
                    b.get("text", "") for b in content if isinstance(b, dict)
                )
            text = content or ""
            if text:
                break
            if attempt == 0:
                logger.warning(
                    "chat[%s]: empty content (finish_reason=%s) — retrying once.",
                    model, finish_reason,
                )
        return {"text": text, "finish_reason": finish_reason}

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Run one chat completion; return the assistant's text content."""
        return self.chat_full(
            model, messages, max_tokens=max_tokens, temperature=temperature,
        )["text"]

    @staticmethod
    def build_content(
        text: str, images: List[Any], *, image_detail: str = "high",
        fmt: str = "JPEG", quality: int = 90,
    ) -> List[Dict[str, Any]]:
        """Build a multimodal ``content`` array: leading text + image blocks.

        ``images`` entries may be PIL images or **already-encoded** ``data:``
        URI strings — pre-encode frames that are re-sent with every call
        (e.g. context frames) once instead of re-encoding per request.
        """
        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for img in images:
            url = img if isinstance(img, str) else encode_image(
                img, fmt=fmt, quality=quality,
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": url, "detail": image_detail},
                }
            )
        return content
