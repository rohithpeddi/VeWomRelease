"""
Qwen3.5/3.6-family VL checkpoints (``qwen38_27b``) served through vLLM.

The same contract as :class:`models.vlms.qwen36.Qwen36Model` — ``generate_text``,
``generate_from_image`` and ``generate_batch`` with the same keyword arguments — so
``evaluation.agentic_pro.mllm.ProModel`` drives either one unchanged.  What differs is the engine:

* **paged KV cache and continuous batching.**  The transformers path pads a batch to its longest
  row and holds every row's full attention at once; at batch 4 it ran out of memory in every task
  of the r0.7 campaign (single allocations up to 43 GiB), and at batch 1 it runs ~9 s per call.
  Measured on one A100-80GB with the real confirmation prompt and real evidence grids (job 72127):
  9.34 s/call at batch 1, 0.55 s/call at batch 32.
* **per-request seeds.**  ``SamplingParams(seed=...)`` seeds each ROW, so a row's sample does not
  depend on the rows it travelled with (verified on job 72127: same seed identical, different
  seed different).  A batch therefore keeps every look's recorded seed true, which the
  transformers path could only approximate by grouping rows by seed.
* **thread-safe.**  One engine per process; :meth:`generate_rows` holds a lock, and
  :class:`evaluation.agentic_pro.concurrency.CoalescingBackend` is what lets several videos share
  the engine's batches instead of queueing behind that lock.

A row the engine rejects (for example a prompt longer than ``max_model_len``) must not take the
other rows of its batch with it: the batch is retried row by row and only the offending row
answers with an empty string, which the caller records as an unparseable response.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

VLLM_BACKEND_VERSION = "qwen36_vllm_v1"


@dataclass
class Row:
    """One request with its OWN decoding settings — the unit :meth:`generate_rows` batches."""

    prompt: str
    image: Optional[Union[str, Path, Any]] = None
    system: Optional[str] = None
    enable_thinking: bool = False
    max_new_tokens: int = 1024
    seed: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class Qwen36VLLMModel:
    """``qwen38_27b`` on vLLM.  ``llm`` / ``processor`` / ``sampling_cls`` are injectable for tests."""

    backend = "vllm"

    def __init__(self, model_id: str, *, gpu_memory_utilization: float = 0.90,
                 max_model_len: int = 12288, max_num_seqs: int = 32, dtype: str = "bfloat16",
                 enforce_eager: bool = False, llm: Any = None, processor: Any = None,
                 sampling_cls: Any = None):
        self.model_id = str(model_id)
        if processor is None:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True,
                                                      local_files_only=True)
        self.processor = processor
        if sampling_cls is None:
            from vllm import SamplingParams
            sampling_cls = SamplingParams
        self._sampling_cls = sampling_cls
        if llm is None:
            from vllm import LLM
            print(f"Loading {self.model_id} on vLLM (max_model_len={max_model_len}, "
                  f"max_num_seqs={max_num_seqs}, gpu_memory_utilization={gpu_memory_utilization})",
                  flush=True)
            llm = LLM(model=self.model_id, trust_remote_code=True, dtype=dtype,
                      gpu_memory_utilization=float(gpu_memory_utilization),
                      max_model_len=int(max_model_len), max_num_seqs=int(max_num_seqs),
                      limit_mm_per_prompt={"image": 1}, enforce_eager=bool(enforce_eager))
        self.llm = llm
        self.max_model_len = int(max_model_len)
        self._lock = threading.Lock()
        #: engine calls made and rows sent — throughput accounting independent of the caller
        self.n_engine_calls = 0
        self.n_rows = 0

    # -- prompt construction --------------------------------------------------------------------
    def _text(self, row: Row, has_image: bool) -> str:
        messages: List[Dict[str, Any]] = []
        if row.system:
            messages.append({"role": "system", "content": row.system})
        content: List[Dict[str, Any]] = [{"type": "image"}] if has_image else []
        content.append({"type": "text", "text": row.prompt})
        messages.append({"role": "user", "content": content})
        return self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True,
                                                  enable_thinking=bool(row.enable_thinking))

    @staticmethod
    def _image(image: Any) -> Any:
        if image is None:
            return None
        if isinstance(image, (str, Path)):
            from PIL import Image
            return Image.open(str(image)).convert("RGB")
        return image

    def _params(self, row: Row) -> Any:
        kw: Dict[str, Any] = {"max_tokens": int(row.max_new_tokens)}
        if row.temperature is not None:
            kw["temperature"] = float(row.temperature)
        if row.top_p is not None:
            kw["top_p"] = float(row.top_p)
        if row.top_k is not None:
            kw["top_k"] = int(row.top_k)
        if row.repetition_penalty is not None:
            kw["repetition_penalty"] = float(row.repetition_penalty)
        if row.seed is not None:
            kw["seed"] = int(row.seed)
        return self._sampling_cls(**kw)

    def _request(self, row: Row) -> Dict[str, Any]:
        img = self._image(row.image)
        req: Dict[str, Any] = {"prompt": self._text(row, img is not None)}
        if img is not None:
            req["multi_modal_data"] = {"image": img}
        return req

    # -- the engine call --------------------------------------------------------------------------
    def generate_rows(self, rows: Sequence[Row]) -> List[str]:
        """Every row in ONE engine call, each with its own sampling; outputs in input order."""
        rows = list(rows)
        if not rows:
            return []
        reqs = [self._request(r) for r in rows]
        params = [self._params(r) for r in rows]
        with self._lock:
            try:
                outs = self.llm.generate(reqs, params, use_tqdm=False)
                self.n_engine_calls += 1
                self.n_rows += len(rows)
                return [o.outputs[0].text if o.outputs else "" for o in outs]
            except Exception as e:                 # noqa: BLE001 — isolate the offending row
                if len(rows) == 1:
                    raise
                logger.warning("engine call of %d rows failed (%s: %s); retrying row by row",
                               len(rows), type(e).__name__, e)
        out: List[str] = []
        for req, p in zip(reqs, params):
            with self._lock:
                try:
                    o = self.llm.generate([req], [p], use_tqdm=False)[0]
                    self.n_engine_calls += 1
                    self.n_rows += 1
                    out.append(o.outputs[0].text if o.outputs else "")
                except Exception as e:             # noqa: BLE001
                    logger.error("row rejected by the engine (%s: %s): answered empty",
                                 type(e).__name__, e)
                    out.append("")
        return out

    # -- the Qwen36Model contract ---------------------------------------------------------------
    def generate_batch(self, pairs: Sequence[Tuple[Optional[Union[str, Path, Any]], str]],
                       system_prompt: Optional[str] = None,
                       system_prompts: Optional[Sequence[Optional[str]]] = None,
                       enable_thinking: bool = True, max_new_tokens: int = 2048,
                       preset: Optional[str] = None, seed: Optional[int] = None,
                       temperature: Optional[float] = None, top_p: Optional[float] = None,
                       top_k: Optional[int] = None,
                       repetition_penalty: Optional[float] = None) -> List[str]:
        items = list(pairs)
        if system_prompts is not None and len(list(system_prompts)) != len(items):
            raise ValueError(f"generate_batch: {len(list(system_prompts))} system prompts for "
                             f"{len(items)} pairs")
        systems = list(system_prompts) if system_prompts is not None else [system_prompt] * len(items)
        rows = [Row(prompt=p, image=img, system=s, enable_thinking=enable_thinking,
                    max_new_tokens=max_new_tokens, seed=seed, temperature=temperature,
                    top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty)
                for (img, p), s in zip(items, systems)]
        return self.generate_rows(rows)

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

    def generate_from_image(self, image: Union[str, Path, Any], prompt: str,
                            system_prompt: Optional[str] = None, enable_thinking: bool = True,
                            max_new_tokens: int = 2048, preset: Optional[str] = None,
                            seed: Optional[int] = None, temperature: Optional[float] = None,
                            top_p: Optional[float] = None, top_k: Optional[int] = None,
                            repetition_penalty: Optional[float] = None) -> str:
        return self.generate_batch([(image, prompt)], system_prompt=system_prompt,
                                   enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
                                   seed=seed, temperature=temperature, top_p=top_p, top_k=top_k,
                                   repetition_penalty=repetition_penalty)[0]
