"""
Qwen-Image-Edit-2511 — Image Editing (DiT).

Direct GPU inference using HuggingFace Diffusers.
Supports single and multi-image editing with text prompts.

Usage:
    from models.qwen_image_edit import QwenImageEditModel

    model = QwenImageEditModel()
    edited = model.edit(
        images="input.jpg",
        prompt="Change the background to a sunset beach",
    )
    edited.save("output.png")
"""

import os
from pathlib import Path
from typing import List, Optional, Union

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


class QwenImageEditModel:
    """Direct GPU inference for Qwen-Image-Edit-2511.

    Loads the QwenImageEditPlusPipeline onto GPU.
    Supports editing with single or multiple input images.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config + configs/all_models/qwen_image_edit.yaml.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
        enable_cpu_offload: If True, uses model_cpu_offload.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        enable_cpu_offload: bool = True,
    ):
        if model_id is None:
            model_id = resolve_model_path("qwen_image_edit")
        validate_model_path(model_id)

        # Monkey-patch transformers 4.51.3 bug: GenerationConfig.from_model_config
        # calls decoder_config.to_dict() but decoder_config is already a plain dict
        # in Qwen2.5-VL configs. Fixed in transformers 4.52+.
        self._patch_generation_config()

        from diffusers import QwenImageEditPlusPipeline

        self.model_id = model_id
        self.device = device
        print(f"Loading Qwen-Image-Edit-2511: {model_id}")
        print(f"  dtype={torch_dtype}, device={device}")

        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )

        self.pipe.enable_model_cpu_offload()
        self.pipe.set_progress_bar_config(disable=None)
        print("  Pipeline loaded.")

    @staticmethod
    def _patch_generation_config():
        """Patch transformers 4.51.3 GenerationConfig.from_model_config bug.

        The bug: ``decoder_config.to_dict()`` is called but some nested
        sub-configs in Qwen2.5-VL are plain dicts (no ``.to_dict()``).
        We catch the error and return a default GenerationConfig.
        """
        import transformers.generation.configuration_utils as gen_cfg

        _original = gen_cfg.GenerationConfig.from_model_config

        @classmethod  # type: ignore[misc]
        def _patched_from_model_config(cls, model_config, **kwargs):
            try:
                return _original.__func__(cls, model_config, **kwargs)
            except AttributeError as e:
                if "to_dict" in str(e):
                    # Fallback: return default GenerationConfig
                    return cls()
                raise

        gen_cfg.GenerationConfig.from_model_config = _patched_from_model_config

    @torch.inference_mode()
    def edit(
        self,
        images: Union[str, Path, Image.Image, List[Union[str, Path, Image.Image]]],
        prompt: str,
        negative_prompt: str = " ",
        true_cfg_scale: float = 4.0,
        num_inference_steps: int = 40,
        guidance_scale: float = 1.0,
        seed: int = 0,
        num_images: int = 1,
    ) -> Image.Image:
        """Edit image(s) according to a text prompt.

        Supports multi-image input for character consistency,
        multi-person editing, and reference-based tasks.

        Args:
            images: Input image(s). Can be a single PIL Image, file path,
                or a list of them for multi-image editing.
            prompt: Text instruction describing the desired edit.
            negative_prompt: Negative prompt (default: single space).
            true_cfg_scale: True classifier-free guidance scale.
            num_inference_steps: Number of denoising steps.
            guidance_scale: Standard guidance scale.
            seed: Random seed for reproducibility.
            num_images: Number of output images to generate.

        Returns:
            Edited PIL Image (first image if num_images > 1).
        """
        # Normalize images to a list of PIL Images
        if not isinstance(images, list):
            images = [images]

        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(str(img)).convert("RGB"))
            elif isinstance(img, Image.Image):
                pil_images.append(img)
            else:
                raise TypeError(f"Unsupported image type: {type(img)}")

        generator = torch.manual_seed(seed)

        print(f"Editing {len(pil_images)} image(s), {num_inference_steps} steps")
        output = self.pipe(
            image=pil_images,
            prompt=prompt,
            negative_prompt=negative_prompt,
            true_cfg_scale=true_cfg_scale,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images,
            generator=generator,
        )

        result = output.images[0]
        print("  Edit complete.")

        return result
