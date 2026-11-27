"""
Qwen3.6-35B-A3B — Vision-Language MoE (Autoregressive).

Direct GPU inference using HuggingFace Transformers.
Supports text, image, and video understanding with optional thinking mode.

Usage:
    from models.vlms.qwen36 import Qwen36Model

    model = Qwen36Model()
    response = model.generate_text("Explain diffusion models in 3 sentences.")
    response = model.generate_from_image(image, "Describe this image.")
    response = model.generate_from_video("video.mp4", "What happens?")

    # one padded batch, one `generate` call (see `generate_batch`)
    a, b = model.generate_batch([(grid_a, "prompt a"), (grid_b, "prompt b")], seed=7)

Three things about sampling are worth knowing before reading a recorded run:

* **``do_sample`` follows the temperature.**  ``temperature <= 0`` means greedy, and the sampling
  warpers (``temperature``/``top_p``/``top_k``) are then dropped instead of being sent alongside
  ``do_sample=False``.  It used to be ``do_sample=True`` unconditionally, so a caller asking for
  ``temperature=0.0`` got a HuggingFace validation error, and a caller asking for nothing got the
  preset's 0.7/0.8 whatever the run claimed to be using.
* **``seed`` is real.**  ``generate()`` has no ``seed`` parameter, so a seed is applied by seeding
  the torch RNG immediately before the call.  Same seed + same inputs + same batch composition
  reproduces the sample.  Reproducibility is per (hardware, dtype, transformers version, batch
  composition) — it is not a bitwise guarantee across machines, and a batched call draws from ONE
  RNG stream shared by the whole batch, so a row's sample depends on the batch it travelled in.
* **Batching needs LEFT padding.**  ``generate_batch`` flips the tokenizer's padding side for the
  duration of the call so every row's continuation starts at the same offset; the slice that keeps
  only the new tokens is then correct for every row, and the attention mask hides the pad.
"""

import contextlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


# Default sampling parameters from the official Qwen3.6 model card
SAMPLING_PRESETS = {
    "thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
    },
    "thinking_coding": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.0,
    },
    "instruct": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.0,
    },
}

#: warpers that only apply to sample-based decoding and must be withheld when greedy
_SAMPLE_ONLY_KEYS = ("temperature", "top_p", "top_k", "min_p", "typical_p")


class Qwen36Model:
    """Direct GPU inference for Qwen3.6-35B-A3B.

    Loads the full model onto available GPUs using device_map="auto"
    which automatically distributes MoE experts across GPUs.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config + configs/all_models/qwen36.yaml.
        torch_dtype: Data type for model weights. "auto" recommended.
        device_map: Device placement strategy. "auto" for multi-GPU.
        max_memory: Optional dict mapping device -> max memory.
            Example: {0: "40GB", 1: "40GB", "cpu": "60GB"}
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: Union[str, "torch.dtype"] = "auto",
        device_map: str = "auto",
        max_memory: Optional[dict] = None,
    ):
        # transformers is imported here, not at module scope, so the module (and the pure
        # batching/sampling helpers below) can be imported and unit-tested on a box that has
        # torch but no transformers.  Every caller in this repo already constructs lazily.
        from transformers import (AutoConfig, AutoModelForCausalLM,
                                  AutoModelForImageTextToText, AutoProcessor)

        if model_id is None:
            model_id = resolve_model_path("qwen36")
        validate_model_path(model_id)
        self.model_id = model_id
        print(f"Loading Qwen3.6 model: {model_id}")
        print(f"  device_map={device_map}, torch_dtype={torch_dtype}")

        load_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory

        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True, local_files_only=True
        )
        # A Qwen3.5-family VL checkpoint (`Qwen3_5ForConditionalGeneration`) must be loaded through the
        # image-text-to-text auto class. `AutoModelForCausalLM` resolves the same config to the TEXT-ONLY
        # `Qwen3_5ForCausalLM`: the language weights load through key remapping, the vision tower is silently
        # dropped, and every image / video prompt is answered from the text alone (found 2026-09-18: the
        # agentic Verifier "described" frames it never saw).
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
        auto_cls = AutoModelForImageTextToText if getattr(config, "vision_config", None) is not None else AutoModelForCausalLM
        self.model = auto_cls.from_pretrained(
            model_id, **load_kwargs, local_files_only=True
        )
        self.model.eval()
        if getattr(config, "vision_config", None) is not None:
            n_vis = sum(1 for n, _ in self.model.named_parameters() if "visual" in n or "vision" in n)
            if n_vis == 0:
                raise RuntimeError(
                    f"{type(self.model).__name__} loaded from {model_id} has no vision parameters; "
                    "images and videos would be silently ignored"
                )

        # Disable strict generate() kwarg validation.
        # The Qwen3.6 processor outputs keys (pixel_values_videos,
        # video_grid_thw, mm_token_type_ids) that the model's forward()
        # consumes via **kwargs, but generate()'s _validate_model_kwargs
        # rejects them because they aren't in the explicit signature.
        self.model._validate_model_kwargs = lambda model_kwargs: None

        print(f"  Model loaded. Device map: {getattr(self.model, 'hf_device_map', 'single-device')}")

    def _build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[list] = None,
        video_path: Optional[str] = None,
    ) -> list:
        """Build the chat message list for the processor."""
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        content = []

        # Add images
        if images:
            for img in images:
                content.append({"type": "image", "image": img})

        # Add video
        if video_path:
            content.append({"type": "video", "video": video_path})

        # Add text prompt
        content.append({"type": "text", "text": prompt})

        messages.append({"role": "user", "content": content})
        return messages

    @staticmethod
    def _strip_unsupported_keys(inputs: dict) -> dict:
        """Remove processor output keys that model.generate() does not accept.

        The Qwen3.6 processor may return ``mm_token_type_ids`` which is
        not consumed by the model's forward / generate methods.
        """
        for key in ("mm_token_type_ids",):
            inputs.pop(key, None)
        return inputs

    def _get_sampling_params(
        self, preset: Optional[str] = None, **kwargs
    ) -> dict:
        """Get sampling parameters, optionally starting from a preset."""
        params = {}
        if preset and preset in SAMPLING_PRESETS:
            params.update(SAMPLING_PRESETS[preset])
        params.update(kwargs)
        return params

    # -- sampling, seeding, padding ------------------------------------------------------------

    def _resolve_generation(self, preset: Optional[str], max_new_tokens: int,
                            **sampling_kwargs) -> Dict[str, Any]:
        """The exact kwargs handed to ``generate()``.

        ``do_sample`` is DERIVED from the temperature unless the caller states it: a caller that
        asks for ``temperature=0.0`` wants greedy decoding, and HuggingFace rejects a zero
        temperature under ``do_sample=True`` rather than interpreting it.  When greedy, the
        sample-only warpers are removed, because ``generate()`` warns (and in places errors) about
        a ``top_p`` it is not going to use — and because leaving them in is how a run comes to
        record a decoding configuration that did not apply.
        """
        params = dict(self._get_sampling_params(preset, **sampling_kwargs))
        stated = params.pop("do_sample", None)
        temperature = params.get("temperature", None)
        if stated is None:
            do_sample = not (temperature is not None and float(temperature) <= 0.0)
        else:
            do_sample = bool(stated)
        if not do_sample:
            for key in _SAMPLE_ONLY_KEYS:
                params.pop(key, None)
        params["do_sample"] = bool(do_sample)
        params["max_new_tokens"] = int(max_new_tokens)
        return params

    @staticmethod
    def _apply_seed(seed: Optional[int]) -> bool:
        """Seed the RNG ``generate()`` will draw from.  Returns whether a seed was applied.

        ``generate()`` takes no ``seed`` and no generator, so this is the only place a seed can
        act.  It mutates global torch RNG state on purpose: it is set immediately before every
        seeded call, so no call inherits another call's stream position.
        """
        if seed is None:
            return False
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():          # pragma: no cover - no GPU in unit tests
            torch.cuda.manual_seed_all(int(seed))
        return True

    @contextlib.contextmanager
    def _left_padding(self):
        """Left padding for the duration of one processor call.

        A decoder-only model continues from the LAST position, so a right-padded row would be
        asked to continue from its padding.  Left padding also makes every row's prompt end at the
        same offset, which is what lets ``output_ids[:, prompt_len:]`` keep exactly the new tokens
        for every row of the batch.
        """
        holders = [h for h in (self.processor, getattr(self.processor, "tokenizer", None))
                   if h is not None and hasattr(h, "padding_side")]
        previous = [h.padding_side for h in holders]
        for h in holders:
            h.padding_side = "left"
        try:
            yield
        finally:
            for h, old in zip(holders, previous):
                h.padding_side = old

    @staticmethod
    def _load_image(image: Union[str, Path, "Image.Image"]):
        """A path becomes a PIL image; a URL stays a string for the processor to fetch."""
        if isinstance(image, (str, Path)):
            path = str(image)
            if path.startswith(("http://", "https://")):
                return path
            return Image.open(path).convert("RGB")
        return image

    # -- the batched path ----------------------------------------------------------------------

    @torch.inference_mode()
    def generate_batch(
        self,
        pairs: Sequence[Tuple[Optional[Union[str, Path, "Image.Image"]], str]],
        system_prompt: Optional[str] = None,
        system_prompts: Optional[Sequence[Optional[str]]] = None,
        enable_thinking: bool = True,
        max_new_tokens: int = 2048,
        preset: Optional[str] = None,
        seed: Optional[int] = None,
        **sampling_kwargs,
    ) -> List[str]:
        """``(image, prompt)`` pairs in, responses out, in ONE padded ``generate`` call.

        ``image`` may be ``None`` for a text-only row, so a mixed text/image batch is expressible;
        pass ``system_prompts`` for a per-row system prompt, or ``system_prompt`` for one shared by
        the batch.

        A single-element batch is the single-call path: with one row there is nothing to pad, the
        messages, the chat template, the generation kwargs and the seeding are the same objects,
        and ``generate_text`` / ``generate_from_image`` are thin wrappers over this method so the
        two paths cannot drift apart.

        The batch draws from ONE RNG stream.  Per-row seeds are therefore not expressible here —
        one ``seed`` seeds the call — and a row's sample depends on the composition and order of
        the batch it travelled in.  Callers that need seed-per-look (the confirmation protocol)
        must batch across CANDIDATES at a fixed look index, which is what
        ``evaluation.agentic_pro.mllm.ProModel.looks_many`` does.
        """
        items = list(pairs)
        if not items:
            return []
        if preset is None:
            preset = "thinking" if enable_thinking else "instruct"

        if system_prompts is not None:
            systems = list(system_prompts)
            if len(systems) != len(items):
                raise ValueError(
                    f"generate_batch: {len(systems)} system prompts for {len(items)} pairs")
        else:
            systems = [system_prompt] * len(items)

        texts: List[str] = []
        images: List[Any] = []
        n_with_image = 0
        for (image, prompt), sysp in zip(items, systems):
            img = self._load_image(image) if image is not None else None
            if img is not None:
                n_with_image += 1
            if isinstance(img, Image.Image):
                images.append(img)
            messages = self._build_messages(
                prompt, sysp, images=[img] if img is not None else None)
            texts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking))

        if images and len(images) != n_with_image:
            # the processor consumes the flat `images` list against the image placeholders of the
            # whole batch in order; a URL row contributes a placeholder but no tensor, so a mixed
            # URL/local batch would silently hand row N the image of row N-1.
            raise ValueError(
                "generate_batch: a batch mixing URL images with local/PIL images would misalign "
                "image tokens; split them into separate batches")

        proc_kwargs: Dict[str, Any] = {"text": texts, "return_tensors": "pt", "padding": True}
        if images:
            proc_kwargs["images"] = images
        with self._left_padding():
            inputs = self.processor(**proc_kwargs).to(self.model.device)
        self._strip_unsupported_keys(inputs)
        if len(items) > 1 and "attention_mask" not in inputs:
            raise RuntimeError(
                "generate_batch: the processor returned no attention_mask, so the left padding "
                "would be attended to and every padded row's answer would be garbage")

        params = self._resolve_generation(preset, max_new_tokens, **sampling_kwargs)
        self._apply_seed(seed)
        output_ids = self.model.generate(**inputs, **params)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        responses = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        if len(responses) != len(items):
            raise RuntimeError(
                f"generate_batch: decoded {len(responses)} responses for {len(items)} pairs")
        return list(responses)

    # -- the single-call wrappers --------------------------------------------------------------

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = True,
        max_new_tokens: int = 4096,
        preset: Optional[str] = None,
        seed: Optional[int] = None,
        **sampling_kwargs,
    ) -> str:
        """Generate text from a text-only prompt.

        Args:
            prompt: The user's text prompt.
            system_prompt: Optional system instruction.
            enable_thinking: Whether to enable chain-of-thought reasoning.
            max_new_tokens: Maximum tokens to generate.
            preset: Sampling preset name ("thinking", "thinking_coding", "instruct").
            seed: Reproduces this sample (seeds the torch RNG before `generate`).
            **sampling_kwargs: Override individual sampling parameters.

        Returns:
            Generated text response.
        """
        return self.generate_batch(
            [(None, prompt)], system_prompt=system_prompt, enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens, preset=preset, seed=seed, **sampling_kwargs)[0]

    def generate_from_image(
        self,
        image: Union[str, Path, "Image.Image"],
        prompt: str,
        system_prompt: Optional[str] = None,
        enable_thinking: bool = True,
        max_new_tokens: int = 2048,
        preset: Optional[str] = None,
        seed: Optional[int] = None,
        **sampling_kwargs,
    ) -> str:
        """Generate text from an image + prompt.

        Args:
            image: PIL Image, file path, or URL.
            prompt: Text prompt describing the task.
            system_prompt: Optional system instruction.
            enable_thinking: Whether to enable chain-of-thought reasoning.
            max_new_tokens: Maximum tokens to generate.
            preset: Sampling preset name.
            seed: Reproduces this sample (seeds the torch RNG before `generate`).
            **sampling_kwargs: Override individual sampling parameters.

        Returns:
            Generated text response.
        """
        return self.generate_batch(
            [(image, prompt)], system_prompt=system_prompt, enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens, preset=preset, seed=seed, **sampling_kwargs)[0]

    @torch.inference_mode()
    def generate_from_video(
        self,
        video_path: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        fps: float = 2.0,
        enable_thinking: bool = True,
        max_new_tokens: int = 4096,
        preset: Optional[str] = None,
        seed: Optional[int] = None,
        **sampling_kwargs,
    ) -> str:
        """Generate text from a video + prompt.

        Args:
            video_path: Path to video file or URL.
            prompt: Text prompt about the video.
            system_prompt: Optional system instruction.
            fps: Frame sampling rate for the video.
            enable_thinking: Whether to enable chain-of-thought reasoning.
            max_new_tokens: Maximum tokens to generate.
            preset: Sampling preset name.
            seed: Reproduces this sample (seeds the torch RNG before `generate`).
            **sampling_kwargs: Override individual sampling parameters.

        Returns:
            Generated text response.
        """
        if preset is None:
            preset = "thinking" if enable_thinking else "instruct"

        messages = self._build_messages(
            prompt, system_prompt, video_path=video_path
        )

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

        inputs = self.processor(
            text=[text],
            videos=[video_path],
            return_tensors="pt",
            padding=True,
            fps=fps,
        ).to(self.model.device)
        self._strip_unsupported_keys(inputs)

        params = self._resolve_generation(preset, max_new_tokens, **sampling_kwargs)
        self._apply_seed(seed)
        output_ids = self.model.generate(**inputs, **params)

        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        return response
