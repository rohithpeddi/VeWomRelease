"""
Several videos, one judge: the request coalescer behind ``runner.parallel_videos`` (r0.8).

A segment has four generated videos (two settings x two generators).  Judged one after another,
each video's natural batches are small — a handful of confirmation looks, one window pass — and
the engine idles between them.  Judged on four threads, their requests arrive together, and this
wrapper merges whatever is waiting into ONE engine call.

It exposes the same three entry points as the model it wraps (``generate_batch``,
``generate_text``, ``generate_from_image``), with the same keyword arguments, so
:class:`evaluation.agentic_pro.mllm.ProModel` cannot tell the difference and every
``CallRecord`` it writes stays one-per-request.

Merging is only sound when every row carries its own decoding settings, because the merged call
mixes rows from different callers with different seeds.  The wrapped backend must therefore
expose ``generate_rows(rows)`` with per-row sampling (vLLM does: ``SamplingParams`` per request).
The transformers backend shares one RNG stream per batch and does not qualify; wrapping it raises.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


@dataclass
class _Job:
    rows: List[Any]
    done: threading.Event = field(default_factory=threading.Event)
    result: Optional[List[str]] = None
    error: Optional[BaseException] = None


class CoalescingBackend:
    """Thread-safe front for a per-row-sampling backend; merges concurrent requests.

    ``max_rows`` bounds one engine call.  ``linger_s`` is how long the dispatcher waits after the
    first request for others to arrive; it only matters when the engine is idle, because while an
    engine call runs every new request queues up and the next drain takes them all.
    """

    def __init__(self, backend: Any, *, max_rows: int = 128, linger_s: float = 0.05):
        if not callable(getattr(backend, "generate_rows", None)):
            raise TypeError(
                f"{type(backend).__name__} has no generate_rows(): coalescing needs per-row "
                "sampling, or rows from different callers would share one seed")
        from models.vlms.qwen36_vllm import Row          # the row type the backend consumes
        self._row_cls = Row
        self.backend = backend
        self.backend_name = getattr(backend, "backend", type(backend).__name__)
        self.max_rows = max(1, int(max_rows))
        self.linger_s = max(0.0, float(linger_s))
        self._q: "queue.Queue[_Job]" = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="judge-coalescer", daemon=True)
        self._thread.start()
        #: (engine calls, rows) — how full the merged calls actually were
        self.n_engine_calls = 0
        self.n_rows = 0
        self.max_seen = 0

    # -- the dispatcher -------------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            jobs = [first]
            n = len(first.rows)
            deadline = time.perf_counter() + self.linger_s
            while n < self.max_rows:
                timeout = deadline - time.perf_counter()
                try:
                    job = self._q.get(timeout=max(0.0, timeout)) if timeout > 0 else self._q.get_nowait()
                except queue.Empty:
                    break
                if n + len(job.rows) > self.max_rows and n > 0:
                    # does not fit: run what we have, and this job leads the next call
                    self._run(jobs)
                    jobs, n = [job], len(job.rows)
                    deadline = time.perf_counter() + self.linger_s
                    continue
                jobs.append(job)
                n += len(job.rows)
            self._run(jobs)

    def _run(self, jobs: Sequence[_Job]) -> None:
        rows = [r for j in jobs for r in j.rows]
        try:
            texts = list(self.backend.generate_rows(rows))
            if len(texts) != len(rows):
                raise RuntimeError(f"backend returned {len(texts)} answers for {len(rows)} rows")
        except BaseException as e:                 # noqa: BLE001 — every waiting caller gets it
            for j in jobs:
                j.error = e
                j.done.set()
            return
        self.n_engine_calls += 1
        self.n_rows += len(rows)
        self.max_seen = max(self.max_seen, len(rows))
        off = 0
        for j in jobs:
            j.result = texts[off:off + len(j.rows)]
            off += len(j.rows)
            j.done.set()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def stats(self) -> dict:
        return {"engine_calls": self.n_engine_calls, "rows": self.n_rows,
                "mean_rows_per_call": round(self.n_rows / self.n_engine_calls, 2)
                if self.n_engine_calls else None, "max_rows_per_call": self.max_seen}

    # -- the model contract ---------------------------------------------------------------------
    def _submit(self, rows: List[Any]) -> List[str]:
        if not rows:
            return []
        job = _Job(rows=rows)
        self._q.put(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return list(job.result or [])

    def generate_batch(self, pairs: Sequence[Tuple[Optional[Any], str]],
                       system_prompt: Optional[str] = None,
                       system_prompts: Optional[Sequence[Optional[str]]] = None,
                       enable_thinking: bool = True, max_new_tokens: int = 2048,
                       preset: Optional[str] = None, seed: Optional[int] = None,
                       temperature: Optional[float] = None, top_p: Optional[float] = None,
                       top_k: Optional[int] = None,
                       repetition_penalty: Optional[float] = None) -> List[str]:
        items = list(pairs)
        systems = (list(system_prompts) if system_prompts is not None
                   else [system_prompt] * len(items))
        if len(systems) != len(items):
            raise ValueError(f"generate_batch: {len(systems)} system prompts for {len(items)} pairs")
        rows = [self._row_cls(prompt=p, image=img, system=s, enable_thinking=enable_thinking,
                              max_new_tokens=max_new_tokens, seed=seed, temperature=temperature,
                              top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty)
                for (img, p), s in zip(items, systems)]
        return self._submit(rows)

    def generate_text(self, prompt: str, system_prompt: Optional[str] = None,
                      enable_thinking: bool = True, max_new_tokens: int = 4096,
                      preset: Optional[str] = None, seed: Optional[int] = None,
                      temperature: Optional[float] = None, top_p: Optional[float] = None,
                      top_k: Optional[int] = None,
                      repetition_penalty: Optional[float] = None) -> str:
        return self.generate_batch([(None, prompt)], system_prompt=system_prompt,
                                   enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
                                   seed=seed, temperature=temperature, top_p=top_p, top_k=top_k,
                                   repetition_penalty=repetition_penalty)[0]

    def generate_from_image(self, image: Any, prompt: str, system_prompt: Optional[str] = None,
                            enable_thinking: bool = True, max_new_tokens: int = 2048,
                            preset: Optional[str] = None, seed: Optional[int] = None,
                            temperature: Optional[float] = None, top_p: Optional[float] = None,
                            top_k: Optional[int] = None,
                            repetition_penalty: Optional[float] = None) -> str:
        return self.generate_batch([(image, prompt)], system_prompt=system_prompt,
                                   enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
                                   seed=seed, temperature=temperature, top_p=top_p, top_k=top_k,
                                   repetition_penalty=repetition_penalty)[0]
