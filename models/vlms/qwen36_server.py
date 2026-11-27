"""
Qwen3.5/3.6-family VL checkpoints (``qwen38_27b``) behind an OpenAI-compatible vLLM server.

The same contract as :class:`models.vlms.qwen36.Qwen36Model` (``generate_text``,
``generate_from_image``, ``generate_batch``, same keyword arguments), so the frozen-agenda
Planner and Verifier drive it unchanged.  What differs is where the model runs:

* **one engine, many callers.**  ``vllm serve`` batches the requests of every process that talks
  to it (continuous batching).  The frozen-agenda runner is sequential inside one process, so the
  batching comes from running several runner processes (shards) against one server per GPU.  The
  runner's CPU work (cache loading, frame decoding, checks) then overlaps across processes instead
  of queueing behind the GIL, which an in-process thread pool could not do.
* **the same decoding as the transformers path.**  With no ``preset`` the HF loader samples with
  the model card's ``instruct`` preset when thinking is off (``thinking`` when on), and a
  temperature <= 0 means greedy with the sample-only warpers dropped.  This client resolves the
  sampling parameters with the same table (:data:`models.vlms.qwen36.SAMPLING_PRESETS`) and sends
  them explicitly, because a bare vLLM request would otherwise sample at temperature 1.0.
* **per-request seeds.**  vLLM seeds each request, so a ``seed`` reproduces that one row.

Images are sent inline as base64 data URLs, so the server needs no access to the worker's paths.

Usage (inside a PBS job, one server per GPU)::

    vllm serve $MODEL_DIR/qwen38_27b --served-model-name qwen38_27b --port 8100 ...
    python -m models.vlms.qwen36_server --wait http://127.0.0.1:8100 --timeout 1800
    python -m evaluation.run_agentic_scoring --model-key qwen38_27b \\
        --model-backend server --server-url http://127.0.0.1:8100 ...
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import mimetypes
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

SERVER_BACKEND_VERSION = "qwen36_server_v1"

#: the model card presets, copied from models.vlms.qwen36 only when that module cannot be
#: imported (it imports torch); a test asserts the two tables are identical.
_FALLBACK_PRESETS: Dict[str, Dict[str, float]] = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0},
    "thinking_coding": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0},
    "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0},
}
_SAMPLE_ONLY_KEYS = ("temperature", "top_p", "top_k", "min_p", "typical_p")
_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")


def sampling_presets() -> Dict[str, Dict[str, float]]:
    try:
        from models.vlms.qwen36 import SAMPLING_PRESETS
        return SAMPLING_PRESETS
    except Exception:  # noqa: BLE001 — torch-free environments (tests, login nodes)
        return _FALLBACK_PRESETS


def resolve_sampling(enable_thinking: bool, preset: Optional[str] = None,
                     **overrides: Any) -> Dict[str, Any]:
    """The sampling fields of one request, resolved exactly as ``Qwen36Model`` resolves them.

    No preset -> ``thinking`` / ``instruct`` by the thinking flag; explicit values override the
    preset; a temperature <= 0 is greedy, so the sample-only warpers are withheld.
    """
    if preset is None:
        preset = "thinking" if enable_thinking else "instruct"
    params: Dict[str, Any] = dict(sampling_presets().get(preset, {}))
    params.update({k: v for k, v in overrides.items() if v is not None and k in _SAMPLING_KEYS})
    t = params.get("temperature")
    if t is not None and float(t) <= 0.0:
        params = {k: v for k, v in params.items() if k not in _SAMPLE_ONLY_KEYS}
        params["temperature"] = 0.0
    return params


def _image_url(image: Any) -> str:
    """A data URL for a path or a PIL image (PNG)."""
    if isinstance(image, (str, Path)):
        s = str(image)
        if s.startswith(("http://", "https://", "data:")):
            return s
        p = Path(s)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def build_messages(prompt: str, system_prompt: Optional[str] = None,
                   image: Any = None) -> List[Dict[str, Any]]:
    """System turn, then one user turn with the image BEFORE the text (the HF loader's order)."""
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    content: List[Dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": _image_url(image)}})
    content.append({"type": "text", "text": prompt})
    messages.append({"role": "user", "content": content})
    return messages


class ServerError(RuntimeError):
    pass


class Qwen36ServerModel:
    """``qwen38_27b`` through ``vllm serve``.  ``transport`` is injectable for tests."""

    backend = "server"

    def __init__(self, base_url: str, served_model_name: str = "qwen38_27b", *,
                 timeout_s: float = 900.0, max_retries: int = 6, retry_backoff_s: float = 5.0,
                 batch_threads: int = 16, transport: Any = None):
        if not base_url:
            raise ValueError("Qwen36ServerModel needs a server URL (--server-url or VEWOM_LLM_URL)")
        self.base_url = base_url.rstrip("/")
        self.served_model_name = served_model_name
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self.batch_threads = max(1, int(batch_threads))
        self._transport = transport or self._post
        self._lock = threading.Lock()
        self.n_calls = 0
        self.n_failed = 0
        self.n_retries = 0
        self.latency_s = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    # -- transport ------------------------------------------------------------------------------
    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _chat(self, body: Dict[str, Any]) -> str:
        last: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                out = self._transport("/v1/chat/completions", body)
            except urllib.error.HTTPError as e:      # 4xx: the request itself is bad -> no retry
                detail = ""
                try:
                    detail = e.read().decode("utf-8", "replace")[:500]
                except Exception:  # noqa: BLE001
                    pass
                if 400 <= e.code < 500:
                    with self._lock:
                        self.n_failed += 1
                    raise ServerError(f"server rejected the request ({e.code}): {detail}") from e
                last = e
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                last = e
            else:
                choices = out.get("choices") or []
                text = (choices[0].get("message") or {}).get("content") if choices else None
                usage = out.get("usage") or {}
                with self._lock:
                    self.n_calls += 1
                    self.latency_s += time.monotonic() - t0
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                return text or ""
            with self._lock:
                self.n_retries += 1
            wait = self.retry_backoff_s * (2 ** attempt)
            logger.warning("server call failed (%s: %s); retry %d/%d in %.0f s",
                           type(last).__name__, last, attempt + 1, self.max_retries, wait)
            time.sleep(wait)
        with self._lock:
            self.n_failed += 1
        raise ServerError(f"server unreachable after {self.max_retries} retries: {last}")

    def request_body(self, prompt: str, *, image: Any = None, system_prompt: Optional[str] = None,
                     enable_thinking: bool = True, max_new_tokens: int = 2048,
                     preset: Optional[str] = None, seed: Optional[int] = None,
                     **sampling: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.served_model_name,
            "messages": build_messages(prompt, system_prompt, image),
            "max_tokens": int(max_new_tokens),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        body.update(resolve_sampling(enable_thinking, preset, **sampling))
        if seed is not None:
            body["seed"] = int(seed)
        return body

    # -- the Qwen36Model contract ---------------------------------------------------------------
    def generate_batch(self, pairs: Sequence[Tuple[Optional[Union[str, Path, Any]], str]],
                       system_prompt: Optional[str] = None,
                       system_prompts: Optional[Sequence[Optional[str]]] = None,
                       enable_thinking: bool = True, max_new_tokens: int = 2048,
                       preset: Optional[str] = None, seed: Optional[int] = None,
                       **sampling: Any) -> List[str]:
        items = list(pairs)
        if not items:
            return []
        if system_prompts is not None:
            systems = list(system_prompts)
            if len(systems) != len(items):
                raise ValueError(f"generate_batch: {len(systems)} system prompts for {len(items)} pairs")
        else:
            systems = [system_prompt] * len(items)
        bodies = [self.request_body(p, image=img, system_prompt=s, enable_thinking=enable_thinking,
                                    max_new_tokens=max_new_tokens, preset=preset, seed=seed, **sampling)
                  for (img, p), s in zip(items, systems)]
        if len(bodies) == 1:
            return [self._chat(bodies[0])]
        with ThreadPoolExecutor(max_workers=min(self.batch_threads, len(bodies))) as ex:
            return list(ex.map(self._chat, bodies))

    def generate_text(self, prompt: str, system_prompt: Optional[str] = None,
                      enable_thinking: bool = True, max_new_tokens: int = 4096,
                      preset: Optional[str] = None, seed: Optional[int] = None,
                      **sampling: Any) -> str:
        return self.generate_batch([(None, prompt)], system_prompt=system_prompt,
                                   enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
                                   preset=preset, seed=seed, **sampling)[0]

    def generate_from_image(self, image: Union[str, Path, Any], prompt: str,
                            system_prompt: Optional[str] = None, enable_thinking: bool = True,
                            max_new_tokens: int = 2048, preset: Optional[str] = None,
                            seed: Optional[int] = None, **sampling: Any) -> str:
        return self.generate_batch([(image, prompt)], system_prompt=system_prompt,
                                   enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
                                   preset=preset, seed=seed, **sampling)[0]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"backend": SERVER_BACKEND_VERSION, "url": self.base_url,
                    "served_model_name": self.served_model_name, "n_calls": self.n_calls,
                    "n_failed": self.n_failed, "n_retries": self.n_retries,
                    "latency_s": round(self.latency_s, 1),
                    "mean_latency_s": round(self.latency_s / self.n_calls, 3) if self.n_calls else None,
                    "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


def wait_until_ready(base_url: str, timeout_s: float = 1800.0, interval_s: float = 10.0) -> bool:
    """Poll ``GET /v1/models`` until the server answers (model loading takes minutes)."""
    deadline = time.monotonic() + timeout_s
    url = base_url.rstrip("/") + "/v1/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001 — not up yet
            pass
        time.sleep(interval_s)
    return False


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="wait for / smoke-test a qwen38_27b vLLM server")
    p.add_argument("--wait", metavar="URL", required=True)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--smoke", action="store_true", help="also send one short text request")
    p.add_argument("--served-model-name", default="qwen38_27b")
    args = p.parse_args(argv)
    if not wait_until_ready(args.wait, args.timeout):
        print(f"SERVER_NOT_READY {args.wait}", flush=True)
        return 1
    print(f"SERVER_READY {args.wait}", flush=True)
    if args.smoke:
        m = Qwen36ServerModel(args.wait, args.served_model_name)
        t0 = time.monotonic()
        out = m.generate_text('Reply with the JSON object {"ok": true} and nothing else.',
                              enable_thinking=False, max_new_tokens=32)
        print(f"SMOKE {time.monotonic() - t0:.1f}s {out!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
