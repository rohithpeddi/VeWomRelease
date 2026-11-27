"""Qwen3.8-27B fine-tuned to detect, localise and explain physical inconsistencies.

Serving side of ``setup/MLLM_FT_PHYSICS.md`` (§3, §8).  The base checkpoint is the repo's
``qwen38_27b`` key; this wrapper adds the physics LoRA, the versioned blind prompt and the
contract parser, and exposes the one interface the agentic evaluator wants.

Two things it does NOT do, on purpose:

* **it does not score.**  It returns parsed ``anomalies[]``; confirmation, precedence, extent,
  impact and every number stay in ``evaluation.agentic_pro`` (§8).  A model that produced its
  own score would be judging its own evidence.
* **it does not see the generator, the caption, the scene id or the split.**  The prompt is
  built by :mod:`training.physics.prompts`, which asserts this on every render (§3).

As PRO **Proposer 2** (§8), :meth:`propose` returns two samples at temperature 0.7 — the two
blind looks PRO's confirmation step expects — and maps the structured ``explanation`` onto the
Layer 4 inputs: ``observed`` is the evidence, ``alternatives`` is the "explained by camera /
occlusion" branch that ``artefact_corroboration.py`` then tests.

``model_revision`` is the digest of the weight manifest, the contract and the prompt, so
``evaluator_version`` changes whenever any of the three does.

Torch is imported lazily: the repo's data build, reward and tests import this module's helpers
on machines that have no GPU and no torch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from training.physics.contracts import Parsed, load_contract, parse
from training.physics.prompts import (assert_blind, build_system, build_user, prompt_version,
                                      sampling_fps)
from training.physics.rows import Row

logger = logging.getLogger(__name__)

DEFAULT_BASE_KEY = "qwen38_27b"
SERVING_KEY = "qwen38_27b_physics"


def _resolve(model_key: str) -> str:
    from configs import resolve_model_path, validate_model_path  # noqa: PLC0415
    return validate_model_path(resolve_model_path(model_key))


def weight_manifest_digest(path: str) -> str:
    """Digest of ``(name, size)`` over the checkpoint's weight files.

    Not of the bytes: a 54 GB re-hash per run is not affordable, and the pair already changes
    whenever the weights do.  It is stamped into ``model_revision`` so a prediction file names
    the checkpoint that produced it.
    """
    h = hashlib.sha256()
    root = Path(path)
    files = sorted(list(root.glob("*.safetensors")) + list(root.glob("*.bin"))
                   + list(root.glob("adapter_model.*")))
    for f in files:
        try:
            h.update(("%s:%d|" % (f.name, f.stat().st_size)).encode("utf-8"))
        except OSError:                                    # pragma: no cover - transient FS
            h.update(("%s:?|" % f.name).encode("utf-8"))
    return h.hexdigest()[:16]


class Qwen38PhysicsModel:
    """The fine-tuned checkpoint, served.

    Args:
        adapter_path: the physics LoRA.  ``None`` serves the BASE model, which is exactly the
            E1 comparator — same prompt, same parser, no training (§4.4).
        base_key: the perception-config key of the base weights.
        device_map, torch_dtype: passed to ``from_pretrained``.
    """

    def __init__(self, adapter_path: Optional[str] = None,
                 base_key: str = DEFAULT_BASE_KEY,
                 device_map: str = "auto",
                 torch_dtype: str = "bfloat16",
                 attn_implementation: str = "flash_attention_2",
                 max_new_tokens: Optional[int] = None) -> None:
        self.contract = load_contract()
        self.base_key = base_key
        self.adapter_path = adapter_path
        self.base_path = _resolve(base_key)
        self.max_new_tokens = int(max_new_tokens or
                                  (self.contract.get("output") or {}).get("max_new_tokens", 1536))
        self._device_map = device_map
        self._dtype = torch_dtype
        self._attn = attn_implementation
        self.model = None
        self.processor = None

    # -- loading ---------------------------------------------------------------------------
    def load(self) -> "Qwen38PhysicsModel":
        import torch                                        # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        dtype = getattr(torch, self._dtype) if isinstance(self._dtype, str) else self._dtype
        logger.info("loading %s from %s", self.base_key, self.base_path)
        self.processor = AutoProcessor.from_pretrained(self.base_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.base_path, torch_dtype=dtype, device_map=self._device_map,
            attn_implementation=self._attn, trust_remote_code=True)
        if self.adapter_path:
            from peft import PeftModel                      # noqa: PLC0415
            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            logger.info("physics adapter: %s", self.adapter_path)
        self.model.eval()
        return self

    @property
    def model_revision(self) -> str:
        """Weights + contract + prompt.  ``evaluator_version`` moves when any of them moves."""
        from training.physics.contracts import contract_version  # noqa: PLC0415
        parts = [weight_manifest_digest(self.base_path)]
        if self.adapter_path:
            parts.append(weight_manifest_digest(self.adapter_path))
        parts += [contract_version(), prompt_version()]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    # -- prompting -------------------------------------------------------------------------
    def build_messages(self, row: Row) -> List[Dict[str, Any]]:
        """Chat messages for one row.  ``assert_blind`` runs on every render, not just in the
        data build: a serving path that leaked the generator would be invisible otherwise."""
        fps = sampling_fps(row.duration_s, self.contract)
        system = build_system(row.duration_s, fps=fps, two_clip=(row.n_clips > 1),
                              window=row.window, contract=self.contract)
        user_text = build_user(row, self.contract)
        assert_blind(system + "\n" + user_text, row)
        content: List[Dict[str, Any]] = []
        for path in (row.video_paths or [""])[: row.n_clips]:
            content.append({"type": "video", "video": path, "fps": fps})
        content.append({"type": "text", "text": user_text})
        return [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]

    # -- generation -------------------------------------------------------------------------
    def generate(self, row: Row, *, temperature: float = 0.0, n: int = 1,
                 seed: Optional[int] = None) -> List[str]:
        if self.model is None:
            self.load()
        import torch                                        # noqa: PLC0415
        from qwen_vl_utils import process_vision_info       # noqa: PLC0415

        messages = self.build_messages(row)
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos,
                                padding=True, return_tensors="pt").to(self.model.device)
        if seed is not None:
            torch.manual_seed(seed)
        kwargs: Dict[str, Any] = {"max_new_tokens": self.max_new_tokens,
                                  "num_return_sequences": n}
        if temperature > 0:
            kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            kwargs["do_sample"] = False
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        trimmed = [o[inputs.input_ids.shape[1]:] for o in out]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)

    def audit(self, row: Row, *, temperature: float = 0.0) -> Parsed:
        """One answer, parsed under the row's schema.  An unparseable answer comes back as an
        invalid :class:`Parsed` with its reason, never as an exception: the caller needs the
        reason distribution (§5.2)."""
        texts = self.generate(row, temperature=temperature, n=1)
        return parse(texts[0], schema_id=row.schema_id, duration_s=row.duration_s,
                     contract=self.contract, explanation=row.supervises_explanation)

    # -- PRO Proposer 2 (§8) -------------------------------------------------------------
    def propose(self, video_path: str, duration_s: float, *,
                window: Optional[Tuple[float, float]] = None,
                temperature: float = 0.7) -> Dict[str, Any]:
        """Two blind looks at one video (or window), in the shape PRO Layer 1 consumes.

        Returns the two parsed proposals plus their explanation-derived Layer 4 inputs.  PRO
        does the confirming, the precedence and the scoring; this returns observations.
        """
        row = Row(row_id="pro_proposal", schema_id="anomaly_list", tier="X",
                  video_ids=[Path(video_path).stem], video_paths=[video_path],
                  duration_s=(window[1] - window[0]) if window else duration_s,
                  clip_duration_s=duration_s, window=window, exhaustive=True)
        looks = []
        for i in range(2):
            text = self.generate(row, temperature=temperature, n=1, seed=1000 + i)[0]
            parsed = parse(text, schema_id=row.schema_id, duration_s=row.duration_s,
                           contract=self.contract)
            looks.append(parsed)
        return {
            "proposer": "mllm_physics",
            "model_revision": self.model_revision,
            "prompt_version": prompt_version(),
            "looks": [_pro_payload(p, window) for p in looks],
        }


def _pro_payload(parsed: Parsed, window: Optional[Tuple[float, float]]) -> Dict[str, Any]:
    """Map one parsed answer onto PRO's Layer 1 / Layer 4 inputs (§8)."""
    if not parsed.valid:
        return {"valid": False, "reason": parsed.reason, "annotations": []}
    offset = window[0] if window else 0.0
    anns = []
    for e in parsed.events:
        ann: Dict[str, Any] = {
            "category": e.category, "mechanism": e.mechanism,
            "witness_s": (e.t + offset) if e.t is not None else None,
            "span_s": ([e.span[0] + offset, e.span[1] + offset] if e.span else None),
            "entity": e.entity.to_dict(), "severity": e.severity,
        }
        if e.explanation is not None:
            ann["evidence"] = e.explanation.observed
            # The "explained by camera / occlusion" branch arrives WITH the proposal, so the
            # corroboration step has candidate alternatives to test rather than to guess.
            ann["alternatives"] = [a.to_dict() for a in e.explanation.alternatives]
            ann["confidence"] = e.explanation.confidence
        anns.append(ann)
    return {"valid": True, "annotations": anns}


__all__ = ["DEFAULT_BASE_KEY", "SERVING_KEY", "Qwen38PhysicsModel", "weight_manifest_digest"]
