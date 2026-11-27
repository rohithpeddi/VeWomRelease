"""
VLMBackend -- Vision-Language Model inference via vLLM for object discovery
and material classification.

Supports multiple VLM models (Qwen2.5-VL-7B, Qwen-3.6, etc.) configured
through ``configs/all_models/perception.yaml``.

Uses vLLM's offline ``LLM`` class for high-throughput batched inference
with PagedAttention and continuous batching.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import decord
except ImportError:
    decord = None  # optional — only needed by _sample_video_frames()
import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

from configs import get_model_dir, load_model_config, validate_model_path

logger = logging.getLogger(__name__)

# Default prompts ---------------------------------------------------------

DISCOVERY_PROMPT = (
    "List all distinct physical objects visible in these frames. "
    "Return ONLY a JSON array of object name strings, e.g. "
    '[\"cup\", \"table\", \"hand\"]. Be exhaustive -- include every '
    "separately identifiable object. Do not include abstract concepts. "
    "DO NOT REPEATEDLY NAME THE SAME OBJECT!!!"
)

MATERIAL_PROMPT_TEMPLATE = (
    "For this {object_name}, classify each property and return ONLY "
    "a JSON object with these keys:\n"
    '  "rigidity": one of "rigid", "soft", "deformable", "elastic"\n'
    '  "transparency": one of "opaque", "translucent", "transparent"\n'
    '  "surface": one of "smooth", "rough", "textured"\n'
    '  "friction": one of "low", "medium", "high"\n'
    '  "material_type": one of "metal", "wood", "plastic", "glass", '
    '"rubber", "fabric", "paper", "ceramic", "stone", "liquid", "other"\n'
    '  "restitution_estimate": a float between 0.0 and 1.0\n'
)


def _clean_hallucinated_repeats(text: str) -> str:
    """Remove trailing repeated words from hallucinated VLM outputs (e.g. 'tray tray tray')."""
    words = text.strip().split()
    if not words:
        return ""
    
    cleaned = [words[0]]
    for w in words[1:]:
        if w != cleaned[-1]:
            cleaned.append(w)
            
    # If the object name is still ridiculously long (e.g. VLM outputted a whole sentence),
    # it's likely a hallucination and we should discard it.
    if len(cleaned) > 8:
        return ""
        
    return " ".join(cleaned)


def _extract_json(text: str) -> Any:
    """Extract a JSON array or object from potentially noisy LLM output.

    Handles multiple failure modes:
    1. Clean JSON
    2. JSON inside ```json fences (complete)
    3. Bare array/object without fences
    4. Truncated array inside fences (max_tokens hit before closing)
    5. Last-resort: regex-extract all quoted strings as an array
    """
    text = text.strip()

    # 1. Clean JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Complete fenced JSON
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Find balanced array/object
    for start_ch, end_ch in [("[", "]"), ("{", "}")]:
        start = text.find(start_ch)
        end = text.rfind(end_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass

    # 4. Truncated array recovery — find "[", close after last complete element
    bracket = text.find("[")
    if bracket != -1:
        fragment = text[bracket:]
        # Find the last complete quoted string: ..."something"
        last_quote = fragment.rfind('"')
        if last_quote > 1:
            truncated = fragment[: last_quote + 1].rstrip().rstrip(",") + "]"
            try:
                result = json.loads(truncated)
                logger.info(
                    "Recovered truncated JSON array with %d elements", len(result)
                )
                return result
            except json.JSONDecodeError:
                pass

    # 5. Last resort — regex-extract all quoted strings from the text
    strings = re.findall(r'"([^"]+)"', text)
    if strings:
        logger.info(
            "Regex fallback: extracted %d string elements from VLM output", len(strings)
        )
        return strings

    logger.warning("Failed to extract JSON from VLM output: %s", text[:200])
    return None


def _load_processor(model_path: str) -> AutoProcessor:
    """Load a VLM processor, working around InternVL tokenizer issues.

    Newer ``transformers`` builds ship an ``InternVLProcessor`` whose
    ``__init__`` reads these attributes from the tokenizer (lines 49-55)::

        tokenizer.start_image_token        # str
        tokenizer.end_image_token          # str
        tokenizer.start_image_token_id     # int
        tokenizer.end_image_token_id       # int
        tokenizer.context_image_token      # str  (NOT image_token!)
        tokenizer.video_token              # str
        tokenizer.context_image_token_id   # int

    InternVL3.5 weights bundle a plain ``Qwen2Tokenizer`` that lacks all of
    these, causing cascading ``AttributeError``.  We catch the first failure,
    load the tokenizer separately with ``trust_remote_code``, patch every
    missing attribute, and retry.
    """
    try:
        return AutoProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True,
        )
    except AttributeError as exc:
        if "image_token" not in str(exc) and "video_token" not in str(exc):
            raise
        logger.warning("Processor init failed (%s) -- patching tokenizer "
                       "with InternVL special tokens and retrying.", exc)

    # Fallback: load tokenizer, patch ALL required attrs, then rebuild.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True,
    )

    # Every attribute InternVLProcessor.__init__ reads from the tokenizer.
    # Source: transformers/models/internvl/processing_internvl.py, lines 49-55.
    _REQUIRED_TOKENS = {
        "start_image_token":     "<img>",
        "end_image_token":       "</img>",
        "context_image_token":   "<IMG_CONTEXT>",
        "video_token":           "<video>",
    }

    for attr, default_str in _REQUIRED_TOKENS.items():
        # Patch the string attribute.
        if not hasattr(tokenizer, attr):
            setattr(tokenizer, attr, default_str)

        # Patch the integer-ID attribute.
        id_attr = f"{attr}_id"
        if not hasattr(tokenizer, id_attr):
            tok_str = getattr(tokenizer, attr)
            tok_id = tokenizer.convert_tokens_to_ids(tok_str)
            if tok_id == tokenizer.unk_token_id:
                tok_id = -1
            setattr(tokenizer, id_attr, tok_id)

    # Log what we patched for traceability.
    all_attrs = {}
    for attr in _REQUIRED_TOKENS:
        all_attrs[attr] = getattr(tokenizer, attr, None)
        all_attrs[f"{attr}_id"] = getattr(tokenizer, f"{attr}_id", None)
    logger.info("Patched tokenizer with InternVL special tokens: %s", all_attrs)

    return AutoProcessor.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True,
        tokenizer=tokenizer,
    )


# Ovis special tokens required by vLLM's Ovis2_5Processor.
# See: https://huggingface.co/AIDC-AI/Ovis2.5-9B/blob/main/tokenizer_config.json
_OVIS_REQUIRED_SPECIAL_TOKENS = [
    "<image>",
    "<video>",
    "<ovis_visual_atom>",
    "<ovis_image_start>",
    "<ovis_image_end>",
    "<ovis_video_start>",
    "<ovis_video_end>",
]


def _patch_ovis_tokenizer_config(model_path: str) -> None:
    """Ensure the Ovis tokenizer vocabulary contains all required special tokens.

    vLLM's ``Ovis2_5Processor.extra_special_tokens`` looks up tokens via
    ``self.tokenizer.get_vocab()``.  The tokens must exist in the actual
    vocabulary, not merely in ``additional_special_tokens``.

    Older Ovis 2.5 checkpoints ship a vanilla Qwen2 tokenizer that lacks
    ``<image>``, ``<video>``, and ``<ovis_*>`` entries, causing a
    ``ValueError`` during model initialization.

    This function loads the tokenizer with ``AutoTokenizer``, adds any
    missing tokens via ``add_special_tokens``, and saves back to disk.
    The operation is idempotent — it is a no-op when all tokens already
    exist in the vocabulary.
    """
    config_path = Path(model_path) / "tokenizer_config.json"
    if not config_path.exists():
        logger.debug("No tokenizer_config.json at %s — skipping Ovis patch.", model_path)
        return

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True,
    )
    vocab = tokenizer.get_vocab()
    missing = [t for t in _OVIS_REQUIRED_SPECIAL_TOKENS if t not in vocab]

    if not missing:
        logger.debug("Ovis tokenizer already has all required special tokens in vocab.")
        return

    logger.warning(
        "Ovis tokenizer is missing %d vocab entries: %s. "
        "Adding via add_special_tokens and saving.",
        len(missing), missing,
    )
    tokenizer.add_special_tokens({"additional_special_tokens": missing})
    tokenizer.save_pretrained(model_path)
    logger.info("Patched Ovis tokenizer with %d tokens: %s", len(missing), missing)


def _sample_video_frames(
    video_path: str, num_frames: int
) -> List[Image.Image]:
    """Sample uniformly-spaced frames from a video file."""
    try:
        if decord is None:
            raise ImportError("decord not installed")
        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(video_path, num_threads=1)
        total = len(vr)
        if total == 0:
            return []
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        frames_np = vr.get_batch(indices).asnumpy()  # (N, H, W, 3)
        return [Image.fromarray(f) for f in frames_np]
    except Exception as e:
        logger.warning("decord failed (%s), falling back to imageio", e)
        frames_raw = list(iio.imiter(video_path))
        if not frames_raw:
            return []
        total = len(frames_raw)
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
        return [Image.fromarray(frames_raw[i]) for i in indices]


class VLMBackend:
    """Vision-Language Model served through vLLM.

    Supports multiple model backends configured via
    ``configs/all_models/perception.yaml``.

    Parameters
    ----------
    model_path : str or None
        Local path to model weights.  When *None* the path is resolved
        from the active config (``model_dir/<local_dir>``).
    gpu_memory_utilization : float
        Fraction of GPU memory for vLLM's KV cache.
    max_model_len : int
        Maximum sequence length.
    vllm_kwargs : dict or None
        Additional keyword arguments forwarded to the ``LLM()`` constructor.
    sampling_kwargs : dict or None
        Keyword arguments forwarded to ``SamplingParams()``.
    """

    # Fallback when no config is used. Matches the static key / on-disk folder
    # created by setup/download_vlms.sh (weights live at <model_dir>/<key>).
    DEFAULT_LOCAL_DIR = "qwen25_vl_7b"

    def __init__(
        self,
        model_path: str | None = None,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 8192,
        vllm_kwargs: Dict[str, Any] | None = None,
        sampling_kwargs: Dict[str, Any] | None = None,
        device: str | None = None,
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.DEFAULT_LOCAL_DIR)
        self.model_path = model_path
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self._vllm_kwargs = vllm_kwargs or {}
        self._sampling_kwargs = sampling_kwargs or {
            "temperature": 0.1,
            "max_tokens": 1024,
            "top_p": 0.95,
        }
        self._device = device
        self._llm = None
        self._processor = None
        self._sampling_params = None
        self._caption_sampling_kwargs: Dict[str, Any] | None = None

    # -- factory ----------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        model_name: str | None = None,
        device_override: str | None = None,
        overrides: Dict[str, Any] | None = None,
    ) -> "VLMBackend":
        """Create a VLMBackend from ``perception.yaml`` configuration.

        Parameters
        ----------
        model_name : str or None
            Override the active model (e.g. ``"qwen36"``).  When *None*
            the ``vlm.active_model`` key from ``perception.yaml`` is used.
        device_override : str or None
            Pin the VLM engine to a specific GPU (e.g. ``"cuda:1"``).
            When *None* vLLM uses the default CUDA device.
        overrides : dict or None
            Machine-specific engine overrides deep-merged over the model's
            ``perception.yaml`` entry — same shape as that entry
            (``{"vllm_kwargs": {...}, "sampling": {...}}``).  This is how the
            per-machine system configs (e.g. ``config_utd`` vs
            ``config_pragya``) tune ``gpu_memory_utilization`` /
            ``max_model_len`` / ``limit_mm_per_prompt`` without editing the
            shared ``perception.yaml``.

        Returns
        -------
        VLMBackend
            Fully-configured instance ready for ``load()``.
        """
        perception_cfg = load_model_config("perception")
        vlm_cfg = perception_cfg.get("vlm", {})
        active = model_name or vlm_cfg.get("active_model", "qwen25_vl_7b")

        model_cfg = vlm_cfg.get(active)
        if model_cfg is None:
            raise ValueError(
                f"VLM model '{active}' not found in perception.yaml. "
                f"Available: {list(vlm_cfg.keys())}"
            )
        if overrides:
            from configs import deep_merge
            model_cfg = deep_merge(model_cfg, overrides)
            logger.info("VLMBackend.from_config: applied machine overrides: %s",
                        overrides)

        # Folder name == model key by convention (setup/download_vlms.sh).
        # Fall back to the active key itself if local_dir is omitted.
        local_dir = model_cfg.get("local_dir", active)
        model_path = str(get_model_dir() / local_dir)

        vllm_kwargs = dict(model_cfg.get("vllm_kwargs", {}))
        gpu_mem = vllm_kwargs.pop("gpu_memory_utilization", 0.90)
        max_len = vllm_kwargs.pop("max_model_len", 8192)

        sampling_kwargs = dict(model_cfg.get("sampling", {
            "temperature": 0.1,
            "max_tokens": 1024,
            "top_p": 0.95,
        }))

        # Load task-specific captioning overrides (steps 11 & 12)
        caption_sampling = vlm_cfg.get("caption_sampling")

        logger.info(
            "VLMBackend.from_config: active=%s, path=%s, device=%s",
            active, model_path, device_override,
        )
        inst = cls(
            model_path=model_path,
            gpu_memory_utilization=gpu_mem,
            max_model_len=max_len,
            vllm_kwargs=vllm_kwargs,
            sampling_kwargs=sampling_kwargs,
            device=device_override,
        )
        if caption_sampling:
            inst._caption_sampling_kwargs = dict(caption_sampling)
            logger.info("  caption_sampling overrides: %s", caption_sampling)
        return inst

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Create the vLLM engine.

        When a ``device`` was specified (e.g. ``"cuda:1"``), this method
        pins the vLLM engine to that GPU by temporarily setting
        ``CUDA_VISIBLE_DEVICES`` before creating the ``LLM`` instance.
        The original value is restored afterwards so other components
        (e.g. the generation model) are not affected.
        """
        if self._llm is not None:
            logger.info("VLMBackend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        # Pin to specific GPU if requested, but only if CUDA_VISIBLE_DEVICES
        # is not already set externally (e.g. by a sharding launcher).
        _prev_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        _did_override_cuda = False
        if self._device is not None and _prev_cuda_visible is None:
            gpu_idx = (
                self._device.split(":")[-1]
                if ":" in self._device
                else self._device
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx
            _did_override_cuda = True
            logger.info("VLM pinned to GPU %s (CUDA_VISIBLE_DEVICES=%s)",
                        self._device, gpu_idx)

        try:
            validated = validate_model_path(self.model_path)
            logger.info("Loading VLM via vLLM: %s", validated)

            # Ovis models need special tokens injected before vLLM reads
            # tokenizer_config.json — patch on disk if necessary.
            if "ovis" in Path(validated).name.lower():
                _patch_ovis_tokenizer_config(validated)

            self._processor = _load_processor(validated)

            # Build LLM kwargs from config.
            # Use .get() instead of .pop() to avoid mutating _vllm_kwargs,
            # which would break a subsequent unload()/load() cycle.
            gpu_mem_util = self.gpu_memory_utilization
            try:
                if torch.cuda.is_available():
                    free_mem, total_mem = torch.cuda.mem_get_info()
                    free_gib = free_mem / (1024 ** 3)
                    total_gib = total_mem / (1024 ** 3)
                    logger.info("Detected GPU memory: %.2f GiB free of %.2f GiB total.", free_gib, total_gib)
                    
                    requested_mem_gib = gpu_mem_util * total_gib
                    if requested_mem_gib > free_gib:
                        # Scale down utilization to fit within available free memory.
                        # Leave a 2% safety buffer (relative to total memory).
                        safety_buffer = 0.02
                        adjusted_util = (free_gib / total_gib) - safety_buffer
                        # Enforce a reasonable minimum so we don't go to 0 or negative
                        adjusted_util = max(0.1, round(adjusted_util, 3))
                        logger.warning(
                            "Free memory (%.2f GiB) is less than desired utilization memory (%.2f GiB). "
                            "Dynamically adjusting gpu_memory_utilization from %.3f to %.3f",
                            free_gib, requested_mem_gib, gpu_mem_util, adjusted_util
                        )
                        gpu_mem_util = adjusted_util
            except Exception as e:
                logger.warning("Could not dynamically adjust gpu_memory_utilization: %s", e)

            llm_kwargs = {
                "model": validated,
                "gpu_memory_utilization": gpu_mem_util,
                "max_model_len": self.max_model_len,
                "trust_remote_code": self._vllm_kwargs.get("trust_remote_code", True),
            }
            # Forward limit_mm_per_prompt if set
            llm_kwargs["limit_mm_per_prompt"] = self._vllm_kwargs.get(
                "limit_mm_per_prompt", {"image": 16}
            )
            # Merge any remaining vllm_kwargs (excluding keys already handled)
            _handled = {"trust_remote_code", "limit_mm_per_prompt"}
            for k, v in self._vllm_kwargs.items():
                if k not in _handled:
                    llm_kwargs[k] = v

            logger.info("Initializing vLLM with kwargs: %s", llm_kwargs)
            self._llm = LLM(**llm_kwargs)
            self._sampling_params = SamplingParams(**self._sampling_kwargs)

        except Exception:
            self._llm = None
            self._processor = None
            self._sampling_params = None
            raise
        finally:
            # Restore CUDA_VISIBLE_DEVICES even if processor or engine loading fails.
            if _did_override_cuda:
                if _prev_cuda_visible is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cuda_visible
                else:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

        logger.info("VLMBackend loaded successfully (device=%s).",
                    self._device or "default")

    def unload(self) -> None:
        """Destroy the vLLM engine and free GPU memory."""
        if self._llm is not None:
            del self._llm
            del self._processor
            self._llm = None
            self._processor = None
            self._sampling_params = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("VLMBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    @property
    def caption_sampling(self) -> Dict[str, Any] | None:
        """Task-specific sampling overrides for captioning (steps 11/12).

        Returns the ``vlm.caption_sampling`` dict from ``perception.yaml``
        when set, or *None* to fall back to the model's default sampling.
        Pass the returned dict to ``query_batch(sampling_kwargs=...)``.
        """
        return self._caption_sampling_kwargs

    # -- prompt formatting ------------------------------------------------

    def _build_vllm_input(
        self,
        text_prompt: str,
        images: List[Image.Image],
    ) -> dict:
        """Build a vLLM generate() input dict for a VLM.

        Constructs the prompt using the model's chat template via the
        processor, with image placeholders for each image.
        The raw PIL images are passed via ``multi_modal_data`` — vLLM
        handles pixel conversion internally.

        Tries two chat-template styles:
        1. **OpenAI-style** — ``content`` is a list of typed dicts (Qwen-VL).
        2. **String-style** — ``content`` is a plain string with inline
           ``<image>`` placeholders (InternVL, ChatML-based models).
        Falls back to manually constructing the ChatML prompt if both fail.
        """
        prompt = self._apply_template_with_images(text_prompt, images)
        logger.debug("VLM prompt (first 300 chars): %s", prompt[:300])
        # Text-only prompts must NOT declare an image modality: vLLM's v1 engine
        # rejects an empty multi_modal_data['image'] list ("is empty but
        # multi_modal_uuids['image'] is missing"). Omit the key entirely when
        # there are no images so heterogeneous (image + text-only) batches work.
        vllm_input: dict = {"prompt": prompt}
        if images:
            vllm_input["multi_modal_data"] = {"image": images}
        return vllm_input

    def _apply_template_with_images(
        self, text_prompt: str, images: List[Image.Image],
    ) -> str:
        """Try multiple chat-template formats; return the rendered prompt."""
        # ── Strategy 1: OpenAI-style list-of-dicts content (Qwen-VL) ─────
        content_list: List[Dict[str, Any]] = []
        for i in range(len(images)):
            content_list.append({"type": "image", "image": f"placeholder_{i}.jpg"})
        content_list.append({"type": "text", "text": text_prompt})
        messages_openai = [{"role": "user", "content": content_list}]
        try:
            return self._processor.apply_chat_template(
                messages_openai, tokenize=False, add_generation_prompt=True,
            )
        except (TypeError, Exception) as exc:
            logger.debug("OpenAI-style template failed (%s), trying string-style", exc)

        # ── Strategy 2: plain-string content with <image> placeholders ───
        image_placeholders = "<image>\n" * len(images)
        content_str = f"{image_placeholders}{text_prompt}"
        messages_str = [{"role": "user", "content": content_str}]
        try:
            return self._processor.apply_chat_template(
                messages_str, tokenize=False, add_generation_prompt=True,
            )
        except (TypeError, Exception) as exc:
            logger.debug("String-style template failed (%s), building ChatML manually", exc)

        # ── Strategy 3: manual ChatML construction (always works) ────────
        logger.warning("apply_chat_template failed for all strategies; "
                       "building ChatML prompt manually.")
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{content_str}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    # -- object discovery -------------------------------------------------

    def discover_objects(
        self, video_path: str, num_frames: int
    ) -> List[str]:
        """Discover objects in a single video."""
        results = self.discover_objects_batch(
            [video_path], num_frames=num_frames
        )
        return results.get(video_path, [])

    def discover_objects_batch(
        self,
        video_paths: List[str],
        num_frames: int,
    ) -> Dict[str, List[str]]:
        """Batch-discover objects across multiple videos.

        Returns ``{video_path: [object_name, ...]}``
        """
        assert self._llm is not None, "Call load() first."

        inputs = []
        valid_paths = []
        for vp in video_paths:
            frames = _sample_video_frames(vp, num_frames)
            if not frames:
                logger.warning("No frames extracted from %s", vp)
                continue

            inputs.append(self._build_vllm_input(DISCOVERY_PROMPT, frames))
            valid_paths.append(vp)

        if not inputs:
            return {}

        logger.info("VLM discovery: processing %d videos", len(inputs))
        outputs = self._llm.generate(inputs, self._sampling_params)

        results: Dict[str, List[str]] = {}
        for vp, output in zip(valid_paths, outputs):
            text = output.outputs[0].text
            logger.info("VLM raw output for %s: %s", Path(vp).name, text[:300])
            parsed = _extract_json(text)
            if isinstance(parsed, list):
                raw_objects = [o.strip().lower() for o in parsed if isinstance(o, str)]
                cleaned_objects = [_clean_hallucinated_repeats(o) for o in raw_objects]
                objects = list(dict.fromkeys(
                    o for o in cleaned_objects if len(o) > 1
                ))
                results[vp] = objects
                logger.info("Discovered %d objects in %s: %s", len(objects), Path(vp).name, objects)
            else:
                logger.warning("Could not parse objects for %s: %s", vp, text[:200])
                results[vp] = []

        return results

    def discover_objects_from_frames(
        self, frames: List[Image.Image],
    ) -> List[str]:
        """Discover objects from a pre-loaded chunk of PIL frames.

        Unlike ``discover_objects()`` which samples frames from a video
        file, this method takes already-loaded frames directly.  This
        enables callers to iterate over ALL frames in configurable
        chunk sizes.

        Parameters
        ----------
        frames : list of PIL.Image
            One or more frames to send to the VLM in a single query.

        Returns
        -------
        list of str
            Unique, lowercase object names discovered in the chunk.
        """
        assert self._llm is not None, "Call load() first."
        if not frames:
            return []

        vllm_input = self._build_vllm_input(DISCOVERY_PROMPT, frames)
        outputs = self._llm.generate([vllm_input], self._sampling_params)
        text = outputs[0].outputs[0].text

        parsed = _extract_json(text)
        if isinstance(parsed, list):
            raw_objects = [o.strip().lower() for o in parsed if isinstance(o, str)]
            cleaned_objects = [_clean_hallucinated_repeats(o) for o in raw_objects]
            objects = list(dict.fromkeys(
                o for o in cleaned_objects if len(o) > 1
            ))
            logger.info(
                "Chunk discovery: %d objects from %d frames: %s",
                len(objects), len(frames), objects,
            )
            return objects

        logger.warning("Could not parse chunk discovery output: %s", text[:200])
        return []

    # -- material classification ------------------------------------------

    def classify_material(
        self, crop_image: Image.Image, object_name: str
    ) -> Dict[str, Any]:
        """Classify material properties for a single object crop."""
        results = self.classify_materials_batch([(crop_image, object_name)])
        return results[0] if results else {}

    def classify_materials_batch(
        self, crops: List[Tuple[Image.Image, str]]
    ) -> List[Dict[str, Any]]:
        """Batch-classify material properties for multiple object crops.

        Parameters
        ----------
        crops : list of (PIL.Image, object_name)

        Returns
        -------
        list of dict
            Each dict has keys: rigidity, transparency, surface, friction,
            material_type, restitution_estimate.
        """
        assert self._llm is not None, "Call load() first."

        inputs = []
        for crop_img, obj_name in crops:
            prompt = MATERIAL_PROMPT_TEMPLATE.format(object_name=obj_name)
            inputs.append(self._build_vllm_input(prompt, [crop_img]))

        if not inputs:
            return []

        logger.info("VLM material classification: %d crops", len(inputs))
        outputs = self._llm.generate(inputs, self._sampling_params)

        results = []
        for (_, obj_name), output in zip(crops, outputs):
            text = output.outputs[0].text
            parsed = _extract_json(text)
            if isinstance(parsed, dict):
                results.append(parsed)
            else:
                logger.warning(
                    "Failed to parse material classification output for '%s'. "
                    "VLM output: %s", obj_name, text[:200]
                )
                results.append({})
        return results

    # -- generic VLM query (used by scene graph builder, etc.) ------------

    @staticmethod
    def _validate_prompt_image_batch_lengths(
        method_name: str,
        prompts: List[str],
        images_per_prompt: List[List[Image.Image]],
    ) -> None:
        """Fail fast when batched prompts and image groups are misaligned."""
        if len(prompts) != len(images_per_prompt):
            raise ValueError(
                f"{method_name} expected the same number of prompts and image lists, "
                f"got {len(prompts)} prompts and {len(images_per_prompt)} image lists."
            )

    def query_batch(
        self,
        prompts: List[str],
        images_per_prompt: List[List[Image.Image]],
        sampling_kwargs: Dict[str, Any] | None = None,
    ) -> List[str]:
        """Run arbitrary batched VLM queries.

        Parameters
        ----------
        prompts : list of str
            One text prompt per query.
        images_per_prompt : list of list of PIL.Image
            Images to attach to each prompt.
        sampling_kwargs : dict or None
            Optional per-task sampling overrides (e.g. temperature,
            max_tokens, repetition_penalty).  When provided, a new
            ``SamplingParams`` is built by merging these over the
            instance defaults.  When *None* the shared params are used.

        Returns
        -------
        list of str
            Raw text output for each query.
        """
        assert self._llm is not None, "Call load() first."
        self._validate_prompt_image_batch_lengths(
            "query_batch", prompts, images_per_prompt,
        )

        inputs = []
        for prompt, images in zip(prompts, images_per_prompt):
            inputs.append(self._build_vllm_input(prompt, images))

        if not inputs:
            return []

        sp = self._sampling_params
        if sampling_kwargs:
            merged = dict(self._sampling_kwargs)
            merged.update(sampling_kwargs)
            sp = SamplingParams(**merged)

        outputs = self._llm.generate(inputs, sp)
        texts: List[str] = []
        for o in outputs:
            comp = o.outputs[0]
            if not comp.text.strip():
                self._log_empty_generation(o, comp)
            texts.append(comp.text)
        return texts

    def _log_empty_generation(self, request_output, completion) -> None:
        """Diagnose an empty generation — almost always a context overflow.

        When the prompt (text + image tokens) fills ``max_model_len``, vLLM
        has zero token budget left and stops at ``finish_reason='length'``
        after 0 tokens.  Log the exact numbers so the fix (fewer frames per
        query / smaller evidence caps) is obvious from the console.
        """
        n_prompt = len(request_output.prompt_token_ids or [])
        n_gen = len(completion.token_ids or [])
        near_limit = n_prompt + max(n_gen, 1) + 8 >= self.max_model_len
        logger.warning(
            "Empty VLM generation: finish_reason=%s, prompt_tokens=%d, "
            "generated_tokens=%d, max_model_len=%d.%s",
            completion.finish_reason, n_prompt, n_gen, self.max_model_len,
            (" PROMPT FILLED THE CONTEXT WINDOW — reduce "
             "frames.max_frames_per_query / frames.max_edge (image tokens) or "
             "the tool-evidence caps, or raise max_model_len via vlm_overrides."
             if near_limit else
             " Model emitted EOS immediately (check the chat template / "
             "stop tokens for this model)."),
        )

    # -- confidence-grounding queries -------------------------------------

    def query_batch_logprobs(
        self,
        prompts: List[str],
        images_per_prompt: List[List[Image.Image]],
        max_tokens: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Like :meth:`query_batch`, but also return per-token logprobs.

        Used for *logit-grounded* confidence: the caller slices the returned
        token sequence to the span of each predicted field and aggregates the
        logprobs into a probability.

        Returns one dict per prompt::

            {
                "text":     str,          # full decoded generation
                "pieces":   List[str],    # decoded text of each chosen token
                "logprobs": List[float],  # natural-log prob of each chosen token
            }

        ``pieces`` concatenates back to ``text``, so character offsets map
        cleanly onto token indices.
        """
        assert self._llm is not None, "Call load() first."
        self._validate_prompt_image_batch_lengths(
            "query_batch_logprobs", prompts, images_per_prompt,
        )

        inputs = []
        for prompt, images in zip(prompts, images_per_prompt):
            inputs.append(self._build_vllm_input(prompt, images))
        if not inputs:
            return []

        # Mirror the canonical sampling params but request top-1 logprobs so the
        # chosen token's logprob is always present in the per-position dict.
        base = dict(self._sampling_kwargs)
        if max_tokens is not None:
            base["max_tokens"] = max_tokens
        base["logprobs"] = 1
        sp = SamplingParams(**base)

        outputs = self._llm.generate(inputs, sp)

        results: List[Dict[str, Any]] = []
        for output in outputs:
            comp = output.outputs[0]
            pieces: List[str] = []
            logprobs: List[float] = []
            tok_logprobs = comp.logprobs or []
            for pos, tok_id in enumerate(comp.token_ids):
                lp_obj = None
                if pos < len(tok_logprobs) and tok_logprobs[pos]:
                    lp_obj = tok_logprobs[pos].get(tok_id)
                if lp_obj is not None:
                    pieces.append(lp_obj.decoded_token or "")
                    logprobs.append(float(lp_obj.logprob))
                else:
                    # Fall back to a neutral piece so offsets stay aligned.
                    pieces.append("")
                    logprobs.append(float("-inf"))
            # ``pieces`` concatenates to (approximately) ``comp.text``; the
            # consumer searches within "".join(pieces), so offsets stay
            # self-consistent even if decoding drifts by a few characters.
            results.append({
                "text": comp.text,
                "pieces": pieces,
                "logprobs": logprobs,
            })
        return results

    @staticmethod
    def _extract_yes_prob(output) -> float:
        """P(Yes) from a vLLM output generated with ``logprobs>=20, max_tokens=1``.

        Normalizes over the Yes/No logits (softmax of the two) so the result is
        a calibrated binary probability rather than a raw token likelihood.
        Mirrors ``models.vlms.base_model.BaseVideoModel._extract_yes_prob``.
        """
        completion = output.outputs[0]
        answer_text = completion.text.strip()
        if completion.logprobs and len(completion.logprobs) > 0:
            token_logprobs = completion.logprobs[0]
            yes_lp = None
            no_lp = None
            for _tok_id, lp_obj in token_logprobs.items():
                decoded = (lp_obj.decoded_token or "").strip().lower()
                if decoded == "yes" and yes_lp is None:
                    yes_lp = lp_obj.logprob
                elif decoded == "no" and no_lp is None:
                    no_lp = lp_obj.logprob
            if yes_lp is not None and no_lp is not None:
                yes_p, no_p = math.exp(yes_lp), math.exp(no_lp)
                total = yes_p + no_p
                return yes_p / total if total > 0 else 0.5
            if yes_lp is not None:
                return math.exp(yes_lp)
            if no_lp is not None:
                return 1.0 - math.exp(no_lp)
        return 1.0 if answer_text.lower().startswith("yes") else 0.0

    def yes_no_batch(
        self,
        prompts: List[str],
        images_per_prompt: List[List[Image.Image]],
    ) -> List[float]:
        """Batched Yes/No queries → ``P(Yes)`` per prompt (logit-grounded).

        Each prompt should ask a question answerable with a single ``Yes``/``No``
        token (e.g. a P(True) self-verification: *"Is this prediction
        correct?"*).  Returns the normalized probability of ``Yes``.
        """
        assert self._llm is not None, "Call load() first."
        self._validate_prompt_image_batch_lengths(
            "yes_no_batch", prompts, images_per_prompt,
        )

        inputs = []
        for prompt, images in zip(prompts, images_per_prompt):
            inputs.append(self._build_vllm_input(prompt, images))
        if not inputs:
            return []

        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        outputs = self._llm.generate(inputs, sp)
        return [self._extract_yes_prob(o) for o in outputs]

    def sample_batch(
        self,
        prompts: List[str],
        images_per_prompt: List[List[Image.Image]],
        k: int,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int | None = None,
    ) -> List[List[str]]:
        """Draw ``k`` independent generations per prompt (for self-consistency).

        Uses vLLM's ``n`` sampling so all ``k`` continuations share one prefill.
        Returns ``[[text_1, ..., text_k], ...]`` aligned with ``prompts``.
        """
        assert self._llm is not None, "Call load() first."
        self._validate_prompt_image_batch_lengths(
            "sample_batch", prompts, images_per_prompt,
        )

        inputs = []
        for prompt, images in zip(prompts, images_per_prompt):
            inputs.append(self._build_vllm_input(prompt, images))
        if not inputs:
            return []

        base = dict(self._sampling_kwargs)
        base.update({"n": k, "temperature": temperature, "top_p": top_p})
        if max_tokens is not None:
            base["max_tokens"] = max_tokens
        base.pop("logprobs", None)
        sp = SamplingParams(**base)

        outputs = self._llm.generate(inputs, sp)
        return [[o.text for o in out.outputs] for out in outputs]
