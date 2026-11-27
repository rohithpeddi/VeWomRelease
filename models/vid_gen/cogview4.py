"""
CogView4-6B — Text-to-Image (DiT).

Direct GPU inference using HuggingFace Diffusers.

CRITICAL: CogView4 does NOT support FP16 — it causes numerical overflow
and produces black images. Use bfloat16 or float32 ONLY.

Usage:
    from models.cogview4 import CogView4Model

    model = CogView4Model()
    image = model.generate("A cherry red sports car on a coastal road")
    image.save("output.png")
"""

import os
from typing import Optional

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


class CogView4Model:
    """Direct GPU inference for CogView4-6B.

    Loads the CogView4Pipeline onto GPU with memory optimizations
    (VAE slicing, tiling, CPU offloading).

    IMPORTANT: torch_dtype must be bfloat16 or float32.
    FP16 causes overflow and produces completely black images.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config + configs/all_models/cogview4.yaml.
        torch_dtype: Data type — MUST be bfloat16 or float32.
        device: Target device ("cuda", "cuda:0", etc.).
        enable_cpu_offload: If True, uses model_cpu_offload.
        enable_vae_optimizations: If True, enables VAE slicing + tiling.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        enable_cpu_offload: bool = True,
        enable_vae_optimizations: bool = True,
    ):
        if model_id is None:
            model_id = resolve_model_path("cogview4")
        validate_model_path(model_id)
        from diffusers import CogView4Pipeline

        # Safety check: FP16 is NOT supported
        if torch_dtype == torch.float16:
            raise ValueError(
                "CogView4 does NOT support float16 — it causes overflow and "
                "black images. Use torch.bfloat16 or torch.float32 instead."
            )

        self.model_id = model_id
        self.device = device
        print(f"Loading CogView4-6B: {model_id}")
        print(f"  dtype={torch_dtype}, device={device}")

        self.pipe = CogView4Pipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )

        # Enable memory optimizations
        if enable_vae_optimizations:
            self.pipe.vae.enable_slicing()
            self.pipe.vae.enable_tiling()

        self.pipe.enable_model_cpu_offload()
        print("  Pipeline loaded.")

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.5,
        seed: int = 42,
        num_images: int = 1,
    ) -> Image.Image:
        """Generate image from text prompt.

        Resolution constraints:
            - Width and height: 512px–2048px, divisible by 32
            - Total pixels must not exceed 2^21 (2,097,152)

        Args:
            prompt: Text description of the desired image.
                Supports English and Chinese. For best results,
                use an LLM to expand the prompt before passing it.
            width: Output image width (512–2048, divisible by 32).
            height: Output image height (512–2048, divisible by 32).
            num_inference_steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            seed: Random seed for reproducibility.
            num_images: Number of images to generate.

        Returns:
            Generated PIL Image (first image if num_images > 1).
        """
        # Validate resolution constraints
        assert 512 <= width <= 2048 and width % 32 == 0, \
            f"Width must be 512-2048 and divisible by 32, got {width}"
        assert 512 <= height <= 2048 and height % 32 == 0, \
            f"Height must be 512-2048 and divisible by 32, got {height}"
        assert width * height <= 2097152, \
            f"Total pixels ({width}x{height}={width*height}) exceeds 2^21 limit"

        generator = torch.manual_seed(seed)

        print(f"Generating image: {width}x{height}, {num_inference_steps} steps")
        output = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images,
            generator=generator,
        )

        image = output.images[0]
        print("  Image generated.")

        return image
