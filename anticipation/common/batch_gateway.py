"""
BatchGateway — coalesce concurrent VLM requests into batched vLLM calls.

The driver can process several segments concurrently (worker threads), but the
vLLM offline engine exposes only synchronous batched entry points
(``query_batch`` / ``yes_no_batch`` / ``sample_batch`` / ``query_batch_logprobs``)
and must not be called from multiple threads at once.  The gateway solves both
problems: worker threads ``submit()`` single requests, a dedicated dispatcher
thread collects everything that arrives within a small time window and issues
**one** batched backend call per compatible group — so vLLM's continuous
batching finally sees real batches instead of batches of 1.

Requests are grouped by an opaque ``key`` (kind + sampling params); requests
in the same group are answered by the same ``batch_fn``.  ``submit`` blocks the
calling worker thread until its result is available, so pipeline code upstream
stays fully synchronous.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable, Dict, Hashable, List, Tuple

logger = logging.getLogger(__name__)

#: A batched backend call: (prompts, images_per_prompt) -> list of results,
#: one per prompt, in order.
BatchFn = Callable[[List[str], List[List[Any]]], List[Any]]


class _Request:
    __slots__ = ("prompt", "images", "future")

    def __init__(self, prompt: str, images: List[Any]):
        self.prompt = prompt
        self.images = images
        self.future: Future = Future()


class BatchGateway:
    """Micro-batching front-end for a single shared vLLM backend.

    Parameters
    ----------
    window_ms : int
        How long the dispatcher waits after the first pending request for
        more requests to join the batch.
    max_batch : int
        Maximum number of requests dispatched in one backend call.
    """

    def __init__(self, window_ms: int = 30, max_batch: int = 16):
        self._window = max(window_ms, 0) / 1000.0
        self._max_batch = max(max_batch, 1)
        self._lock = threading.Lock()
        # key -> (batch_fn, [pending requests])
        self._groups: Dict[Hashable, Tuple[BatchFn, List[_Request]]] = {}
        self._wake = threading.Event()
        self._stop = False
        self._thread = threading.Thread(
            target=self._dispatch_loop, name="vlm-batch-gateway", daemon=True,
        )
        self._thread.start()

    # ── public API ───────────────────────────────────────────────────
    def submit(
        self, key: Hashable, batch_fn: BatchFn, prompt: str, images: List[Any],
    ) -> Any:
        """Enqueue one request and block until its result is ready.

        Requests sharing ``key`` are dispatched together through the first
        request's ``batch_fn`` (all callers with the same key must pass an
        equivalent function).
        """
        if self._stop:
            raise RuntimeError("BatchGateway is shut down.")
        req = _Request(prompt, images)
        with self._lock:
            group = self._groups.get(key)
            if group is None:
                self._groups[key] = (batch_fn, [req])
            else:
                group[1].append(req)
        self._wake.set()
        return req.future.result()

    def shutdown(self) -> None:
        """Stop the dispatcher after draining pending requests."""
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=30)

    # ── dispatcher ───────────────────────────────────────────────────
    def _has_pending(self) -> bool:
        with self._lock:
            return any(reqs for _, reqs in self._groups.values())

    def _drain(self) -> List[Tuple[BatchFn, List[_Request]]]:
        """Pop up to ``max_batch`` requests from each non-empty group."""
        drained: List[Tuple[BatchFn, List[_Request]]] = []
        with self._lock:
            for key in list(self._groups):
                fn, reqs = self._groups[key]
                if not reqs:
                    del self._groups[key]
                    continue
                take, rest = reqs[: self._max_batch], reqs[self._max_batch:]
                if rest:
                    self._groups[key] = (fn, rest)
                else:
                    del self._groups[key]
                drained.append((fn, take))
        return drained

    def _dispatch_loop(self) -> None:
        while True:
            self._wake.wait(timeout=0.2)
            self._wake.clear()
            if not self._has_pending():
                if self._stop:
                    return
                continue
            # Give concurrent workers a moment to join the batch.
            if self._window > 0 and not self._stop:
                time.sleep(self._window)
            for fn, reqs in self._drain():
                self._run_batch(fn, reqs)

    @staticmethod
    def _run_batch(fn: BatchFn, reqs: List[_Request]) -> None:
        try:
            results = fn([r.prompt for r in reqs], [r.images for r in reqs])
            if results is None or len(results) != len(reqs):
                raise RuntimeError(
                    f"Batched backend call returned {0 if not results else len(results)} "
                    f"results for {len(reqs)} requests."
                )
        except Exception as exc:  # propagate to every waiting caller
            logger.error("BatchGateway: batched call failed for %d request(s): %s",
                         len(reqs), exc, exc_info=True)
            for r in reqs:
                if not r.future.done():
                    r.future.set_exception(exc)
            return
        for r, res in zip(reqs, results):
            r.future.set_result(res)
